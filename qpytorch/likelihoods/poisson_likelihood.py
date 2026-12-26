from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Poisson

from ..distributions import base_distributions
from ..utils.quadrature import (
    _event_trailing,
    _gauss_rule_on_grid,
    _left_pad,
    _mixing_grid,
    _uses_mixing,
    mixing_gauss_rule,
)
from .likelihood import _OneDimensionalLikelihood

# Above these counts the direct form y f - e^f - log y! of the Poisson log density, a difference of terms of size
# about y log y, loses more than about 1e-3 to rounding (in either precision): _stable_log_density
_LARGE_COUNT = {torch.float32: 2.0**10, torch.float64: 2.0**37}
# Gauss-Legendre rule on [-1, 1] for the integrals of the log marginal cut by the cap of the log-rate
_LEGENDRE_NODES = 48
_LEGENDRE_CACHE: dict = {}
# Nodes of the Gauss rule in 1 / (2 xi) for the expected rate of a consistent q-exponential latent, and the grids of
# variances v (log10) on which it is checked and of lambda = (c - m)^2 / (2 v) (log10) on which the effect of the cap
# is bounded (see _mixture_expected_terms); the tables of the shared (untilted) laws, by power and device
_RATE_NODES = 16
_SERIES = 64
_V_GRID = (-12.0, 4.0, 129)
_LAMBDA_GRID = (-8.0, 16.0, 241)
_LAW_CACHE: dict = {}


def _working_log_rate(log_rate: Tensor, max_log_rate: float) -> Tensor:
    r"""
    The log-rate :math:`\min(f,f_{\max})` in at least single precision (half-precision inputs are promoted), with
    :math:`f_{\max}` lowered below the log of the largest finite number of that precision, so that the rate is
    finite.
    """
    if log_rate.dtype in (torch.float16, torch.bfloat16):
        log_rate = log_rate.float()
    return log_rate.clamp_max(min(max_log_rate, math.log(torch.finfo(log_rate.dtype).max) - 1.0))


def _poisson_log_rate_terms(log_rate: Tensor, value: Tensor, max_log_rate: float, zero_rate: bool = True) -> Tensor:
    r"""
    :math:`y f-e^f` with :math:`f=\min(\text{log\_rate},f_{\max})` (:func:`_working_log_rate`): the Poisson log
    density without :math:`-\log y!`, from the log-rate, so that it stays finite where the rate underflows. With
    `zero_rate`, a count of 0 at a zero rate (:math:`f=-\infty`) gives 0 (not :math:`0\cdot(-\infty)`); without it
    (the MCMC samplers, whose states are finite), :math:`f` must be finite. Shared by
    :class:`PoissonLikelihood` (`link='exp'`) and the samplers of :mod:`qpytorch.mcmc`.
    """
    f = _working_log_rate(log_rate, max_log_rate)
    if zero_rate:
        return (value * f).masked_fill(value == 0, 0.0) - f.exp()
    return value * f - f.exp()


def _large_counts(value: Tensor, dtype: Optional[torch.dtype] = None) -> bool:
    """
    True if some count is so large that the direct form of the log density loses precision in the precision `dtype`
    (default: that of `value`; see `_LARGE_COUNT`).
    """
    limit = _LARGE_COUNT.get(value.dtype if dtype is None else dtype, _LARGE_COUNT[torch.float32])
    return value.numel() > 0 and bool((value > limit).any())


def _count_terms(value: Tensor, dtype: Optional[torch.dtype] = None) -> Tuple[Tensor, Tensor, Tensor]:
    r"""
    For counts :math:`y`: :math:`\log y` as a sum of two numbers of the precision `dtype` (default: that of `value`;
    high and low parts, 0 for :math:`y=0`), and :math:`C(y)=\log y!-y\log y+y` (Stirling's series for
    :math:`y\ge10`), computed in double precision from the counts as given, so that :math:`\log p=-y(e^t-1-t)-C(y)`
    with :math:`t=f-\log y` is accurate for large counts.
    """
    dtype = value.dtype if dtype is None else dtype
    y = value.detach().to(torch.float64) if value.device.type != "mps" else value.detach().to(dtype)
    pos = y > 0
    log_y = torch.where(pos, y, torch.ones_like(y)).log()
    big = y >= 10
    z = torch.where(big, y, torch.full_like(y, 10.0))
    z2 = z * z
    series = 0.5 * torch.log(2 * math.pi * z) + (1 / 12 - (1 / 360 - (1 / 1260 - 1 / (1680 * z2)) / z2) / z2) / z
    direct = torch.lgamma(y + 1) - torch.where(pos, y * log_y, torch.zeros_like(y)) + y
    hi = log_y.to(dtype)
    lo = (log_y - hi.to(log_y.dtype)).to(dtype)
    return hi, lo, torch.where(big, series, direct).to(dtype)


def _stable_log_density(
    f: Tensor, value: Tensor, rate: Tensor, terms: Optional[Tuple[Tensor, Tensor, Tensor]] = None
) -> Tensor:
    r"""
    The Poisson log density at the log-rate `f` (rate `rate`) in the form :math:`-y(e^t-1-t)-C(y)`,
    :math:`t=f-\log y` (with the count terms `terms` of :func:`_count_terms`, computed from `value` if not given),
    :math:`-e^f` at :math:`y=0`: a sum of terms of the size of the result (no cancellation of terms of size
    :math:`y\log y`), for large counts.
    """
    hi, lo, c = _count_terms(value) if terms is None else terms
    t = (f - hi) - lo
    return torch.where(value == 0, -rate, -value * (torch.expm1(t) - t) - c)


def _counts(observations: Any, dtype: torch.dtype, device: torch.device) -> Tuple[Tensor, Tensor]:
    r"""
    The counts `observations` in the working precision `dtype`, and as given (in double precision where it is
    available, for :math:`\log y!` and the count terms of large counts, see :func:`_count_terms`). When argument
    validation is on (as for the Poisson distribution, see
    :meth:`torch.distributions.Distribution.set_default_validate_args`), they are checked to be finite non-negative
    integers before they are rounded to `dtype`.
    """
    value = torch.as_tensor(observations, device=device)
    if torch.distributions.Distribution._validate_args:
        ok = value >= 0
        if value.is_floating_point():
            # (in single precision for half: torch 2.0 has no half floor on the CPU)
            wide = value if value.dtype in (torch.float32, torch.float64) else value.float()
            ok = ok & torch.isfinite(wide) & (wide == wide.floor())
        if not bool(ok.all()):
            raise ValueError("The observations of a Poisson likelihood must be non-negative integers (counts).")
    exact = value.to(torch.float64 if device.type != "mps" else dtype)
    return value.to(dtype), exact


class _LogRatePoisson(base_distributions.Poisson):
    r"""
    A Poisson distribution given its log-rate (on the backend of :mod:`qpytorch.distributions`, Pyro's when it is
    installed), whose log density :math:`yf-e^f-\log y!` stays finite where the rate underflows to 0. The rate
    :math:`e^f` is computed once (here) and :math:`\log y!` on the counts alone (not broadcast to the batch shape of
    the rates, e.g. quadrature nodes).
    """

    def __init__(self, log_rate: Tensor, max_log_rate: float = math.inf, validate_args=None):
        self.log_rate = _working_log_rate(log_rate, max_log_rate)
        super().__init__(self.log_rate.exp(), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(_LogRatePoisson, _instance)
        new = super().expand(batch_shape, _instance=new)
        new.log_rate = self.log_rate.expand(torch.Size(batch_shape))
        return new

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        f = self.log_rate  # the working log-rate: capped, at least single precision (see _working_log_rate)
        given = torch.as_tensor(value, device=f.device)
        value = given.to(f.dtype)  # (lgamma has no half-precision CPU kernel)
        if _large_counts(value):  # the count terms from the counts as given (not rounded to the working precision)
            return _stable_log_density(f, value, self.rate, _count_terms(given, f.dtype))
        # a count of 0 gives -e^f, also at a zero rate (f = -inf, where y f would be 0 * (-inf))
        return (value * f).masked_fill(value == 0, 0.0) - self.rate - (value + 1).lgamma()


class _SoftplusPoisson(_LogRatePoisson):
    r"""
    A Poisson distribution with the rate :math:`\operatorname{softplus}(f)` (the default link of
    :class:`PoissonLikelihood`), whose log density and its gradient stay finite where the rate underflows to 0 (far
    in the tails of the latent, e.g. at the quadrature nodes of a heavy-tailed q-exponential in single precision):
    the log-rate is :math:`f` below :math:`f=-40`, where :math:`\log\operatorname{softplus}(f)=f-e^f/2+O(e^{2f})`
    differs from it by less than the double-precision round-off.
    """

    def __init__(self, function_samples: Tensor, validate_args=None):
        f = function_samples
        if f.dtype in (torch.float16, torch.bfloat16):  # at least single precision, as with the log link
            f = f.float()
        self._f = f
        rate = torch.nn.functional.softplus(f)
        self.log_rate = self._log_rate(f, rate)
        base_distributions.Poisson.__init__(self, rate, validate_args=validate_args)

    @staticmethod
    def _log_rate(f: Tensor, rate: Tensor) -> Tensor:
        # the rate is at least 4e-18 where its log is taken; clamped, so that the other branch has a finite gradient;
        # f = -inf (a zero rate) becomes the lowest finite number, so that a count of 0 gives 0 there, not 0 * (-inf)
        low = f.clamp_min(torch.finfo(f.dtype).min)
        return torch.where(f < -40.0, low, rate.clamp_min(torch.finfo(rate.dtype).tiny).log())

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(_SoftplusPoisson, _instance)
        new = super().expand(batch_shape, _instance=new)
        new._f = self._f.expand(torch.Size(batch_shape))
        return new

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        f = self.log_rate  # finite, except at f = -inf
        given = torch.as_tensor(value, device=f.device)
        value = given.to(f.dtype)
        if _large_counts(value):
            if f.dtype != torch.float64 and f.device.type != "mps":  # log y - log rate near 0: in double precision
                f64 = self._f.to(torch.float64)
                rate = torch.nn.functional.softplus(f64)
                terms = _count_terms(given, torch.float64)
                return _stable_log_density(self._log_rate(f64, rate), given.to(torch.float64), rate, terms).to(f.dtype)
            return _stable_log_density(f, value, self.rate, _count_terms(given, f.dtype))
        return value * f - self.rate - (value + 1).lgamma()


def _log_link_values(
    f: Tensor, value: Tensor, log_factorial: Tensor, terms: Optional[Tuple[Tensor, Tensor, Tensor]]
) -> Tensor:
    """
    The Poisson log density at log-rates `f` (already capped), with log y! given, or in the stable form with the count
    terms `terms` (large counts).
    """
    if terms is not None:
        return _stable_log_density(f, value, f.exp(), terms)
    return (value * f).masked_fill(value == 0, 0.0) - f.exp() - log_factorial


def _hard_log_integrals(y: Tensor, m: Tensor, s: Tensor, cap: float, x: Tensor, log_h: Tensor) -> Tensor:
    r"""
    :math:`\log\int\mathrm{Poisson}(y;e^{\min(f,c)})\,\mathcal N(f;m,s^2)\,df` for vectors `y`, `m`, `s` (one
    entry each, in the precision of `m`), split at the cap :math:`c`: the part above it is
    :math:`\mathrm{Poisson}(y;e^c)\,P(f>c)` (exact); below it, with the mode :math:`\mu` of
    :math:`\phi(f)=yf-e^f+\log\mathcal N(f;m,s^2)` (concave; Newton steps from above the mode, which decrease
    monotonically to it) and the Laplace scale :math:`\tau`, the Gauss-Hermite rule (`x`, `log_h`) centred at
    :math:`\mu` with scale :math:`\tau` where its nodes stay below the cap, and otherwise a Gauss-Legendre rule on
    each side of :math:`\min(\mu,c)` up to where :math:`\phi` has dropped by 46. The nodes are placed without
    gradient (the gradient flows through :math:`\phi` at the nodes and through the part above the cap). The log
    density is in the stable form of :func:`_stable_log_density` for large counts. The counts `y` are as given (in
    double precision), the standard deviations `s` positive and finite.
    """
    log_2pi = math.log(2.0 * math.pi)
    # the log density: the stable form for large counts (_stable_log_density), else the direct one
    terms = _count_terms(y) if _large_counts(y) else ((y + 1).lgamma(),)

    def log_lik(f: Tensor, i: Optional[Tensor]) -> Tensor:
        # log Poisson(y; e^f) for f <= cap at nodes f (entries x nodes) of the entries i (all if None)
        yi, *ti = (t if i is None else t[i] for t in (y, *terms))
        yi, ti = yi.unsqueeze(-1), [t.unsqueeze(-1) for t in ti]
        if len(ti) == 1:
            return (yi * f).masked_fill(yi == 0, 0.0) - f.exp() - ti[0]
        t = (f - ti[0]) - ti[1]
        return torch.where(yi == 0, -f.exp(), -yi * (torch.expm1(t) - t) - ti[2])

    def phi(f: Tensor, i: Optional[Tensor], m: Tensor, s: Tensor) -> Tensor:
        # log Poisson(y; e^f) + log N(f; m, s^2) for f <= cap
        m, s = m.unsqueeze(-1), s.unsqueeze(-1)
        return log_lik(f, i) - 0.5 * ((f - m) / s).square() - s.log() - 0.5 * log_2pi

    with torch.no_grad():
        md, sd = m.detach(), s.detach()
        var = sd.square()
        log_y = torch.where(y > 0, y, torch.ones_like(y)).log()
        # a start above the mode (phi' <= 0 there): log y if it is above m; else below m and below
        # log(y + (m - lo) / s^2) for the lower bound lo = m - log(1 + s^2 e^m) of the mode
        above = torch.minimum(md, torch.log(y + torch.nn.functional.softplus(2.0 * sd.log() + md) / var))
        mode = torch.where((y > 0) & (log_y >= md), log_y, above)
        for _ in range(200):
            e = mode.exp()
            step = (y - e - (mode - md) / var) / (e + 1.0 / var)
            mode = mode + step
            if bool((step.abs() <= 1e-10 * (1.0 + mode.abs())).all()):  # then about 1e-20 from the mode
                break
        tau = (mode.exp() + 1.0 / var).rsqrt()
        inside = mode + math.sqrt(2.0) * float(x.abs().max()) * tau <= cap
        i_in, i_out = inside.nonzero().squeeze(-1), (~inside).nonzero().squeeze(-1)
    below = torch.empty_like(m)
    if i_in.numel():  # the Gauss-Hermite rule centred at the mode (all its nodes below the cap)
        with torch.no_grad():
            nodes = mode[i_in].unsqueeze(-1) + math.sqrt(2.0) * tau[i_in].unsqueeze(-1) * x
            log_proposal = -x.square() - tau[i_in].log().unsqueeze(-1) - 0.5 * log_2pi
        below = below.index_put((i_in,), (phi(nodes, i_in, m[i_in], s[i_in]) - log_proposal + log_h).logsumexp(-1))
    if i_out.numel():  # Gauss-Legendre rules from the peak p = min(mode, cap) down to a drop of phi by 46, and to c
        with torch.no_grad():
            mo, so = md[i_out], sd[i_out]
            peak = mode[i_out].clamp_max(cap).unsqueeze(-1)
            top = phi(peak, i_out, mo, so)
            # from the scale of the peak: the Laplace scale, or 1 / slope where the peak is at the cap
            slope = y[i_out].unsqueeze(-1) - peak.exp() - (peak - mo.unsqueeze(-1)) / so.square().unsqueeze(-1)
            width = torch.minimum((peak.exp() + 1.0 / so.square().unsqueeze(-1)).rsqrt(), 1.0 / slope.clamp_min(0.0))
            for _ in range(80):
                short = phi(peak - width, i_out, mo, so) > top - 46.0
                if not bool(short.any()):
                    break
                width = torch.where(short, 2.0 * width, width)
            u, w = (torch.as_tensor(a, dtype=m.dtype, device=m.device) for a in _legendre_rule())
            nodes, log_ds = [], []
            for a, b in ((peak - width, peak), (peak, torch.full_like(peak, cap))):
                half = 0.5 * (b - a).clamp_min(1e-300)
                nodes.append(0.5 * (a + b) + half * u)
                log_ds.append((half * w).log())
            nodes, log_ds = torch.cat(nodes, -1), torch.cat(log_ds, -1)
        below = below.index_put((i_out,), (phi(nodes, i_out, m[i_out], s[i_out]) + log_ds).logsumexp(-1))
    tail = log_lik(torch.full_like(y, cap).unsqueeze(-1), None).squeeze(-1)
    return torch.logaddexp(below, tail + torch.special.log_ndtr((m - cap) / s))


def _legendre_rule() -> Tuple[np.ndarray, np.ndarray]:
    """The Gauss-Legendre nodes and weights on [-1, 1] (`_LEGENDRE_NODES`)."""
    if _LEGENDRE_NODES not in _LEGENDRE_CACHE:
        _LEGENDRE_CACHE[_LEGENDRE_NODES] = np.polynomial.legendre.leggauss(_LEGENDRE_NODES)
    return _LEGENDRE_CACHE[_LEGENDRE_NODES]


def _log_link_marginal(observations: Tensor, function_dist: Any, max_log_rate: float, quadrature) -> Tensor:
    r"""
    :math:`\log\mathbb E_f[\mathrm{Poisson}(y;e^{\min(f,f_{\max})})]` for each observation: the rule of
    :meth:`~qpytorch.utils.quadrature.QExponentialQuadrature1D.log_forward` (a Gauss rule over the mixing variable
    of a consistent q-exponential :math:`f`, Gauss-Hermite given it), where the entries (observations and mixing nodes)
    it does not resolve and those whose mass reaches the cap :math:`f_{\max}` are computed by
    :func:`_hard_log_integrals` (in double precision), gathered; large counts use the stable form of the log density
    (:func:`_stable_log_density`). Derivatives are analytic (no autograd: usable in inference mode), and the counts are
    checked and :math:`\log y!` computed once.
    """
    means, variances = function_dist.mean, function_dist.variance
    dtype = means.dtype if means.dtype in (torch.float32, torch.float64) else torch.float32
    means, variances = means.to(dtype), variances.to(dtype)
    y, exact = _counts(observations, dtype, means.device)
    cap = min(max_log_rate, math.log(torch.finfo(dtype).max) - 1.0)
    rule = mixing_gauss_rule(function_dist, quadrature.num_mixing_nodes, dtype=dtype)  # (half: in single precision)
    if rule is None:
        xi, log_w = torch.ones(1, dtype=dtype, device=means.device), torch.zeros(1, dtype=dtype, device=means.device)
    else:
        xi, w = rule
        log_w = w.clamp_min(1e-300).log()  # -inf where the weight is 0 in the working precision
    # the dimensions of the result (counts with leading batch dimensions too), behind those of the rules
    num_dims = max(len(torch.broadcast_shapes(y.shape, means.shape)), xi.dim() - 1)
    xi, log_w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(log_w, num_dims).unsqueeze(0)  # 1 x J x ...
    x = quadrature.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
    log_h = quadrature.weights.to(means).log().reshape(x.shape) - 0.5 * math.log(math.pi)
    sd = torch.sqrt(variances / xi)  # 1 x J x ...
    count_terms = _count_terms(exact, dtype) if _large_counts(y) else None
    log_factorial = (y + 1).lgamma() if count_terms is None else count_terms[2]  # (ordinary counts: exact in dtype)
    values = _log_link_values((sd * math.sqrt(2.0) * x + means).clamp_max(cap), y, log_factorial, count_terms)
    terms = values + log_h + log_w
    entries = terms.logsumexp(0)  # J x ... x n
    with torch.no_grad():  # the entries the rule does not resolve (see log_forward), or whose mass reaches the cap
        top = terms.amax(0)  # the largest term: its share of the entry, and whether it is at an outermost node
        limit = 1.35 * float(quadrature.weights.max()) / math.sqrt(math.pi)
        hard = (top - entries > math.log(limit)) | (terms[0] == top) | (terms[-1] == top)
        s0, m0 = sd.squeeze(0).expand(entries.shape), means.expand(entries.shape)
        tail = _log_link_values(torch.full_like(s0, cap), y.expand(entries.shape), log_factorial, count_terms)
        hard |= tail + torch.special.log_ndtr((m0 - cap) / s0) > entries - log_w.squeeze(0) - 40.0
        # the rule is exact for a point mass (zero variance) and gives the limit for an infinite variance (a node of
        # the mixing rule beyond the range of the precision); nodes of weight 0 do not count
        hard &= (s0 > 0) & torch.isfinite(s0) & torch.isfinite(log_w.squeeze(0))
        index = hard.reshape(-1).nonzero().squeeze(-1)
    if index.numel():
        work = torch.float64 if means.device.type != "mps" else dtype

        def gather(t: Tensor) -> Tensor:
            return t.expand(entries.shape).reshape(-1)[index].to(work)

        out = _hard_log_integrals(
            gather(exact),
            gather(means),
            gather(sd.squeeze(0)),
            cap,
            quadrature.locations.to(device=means.device, dtype=work),
            quadrature.weights.to(device=means.device, dtype=work).log() - 0.5 * math.log(math.pi),
        )
        out = out + gather(log_w.squeeze(0))
        entries = entries.reshape(-1).index_put((index,), out.to(dtype)).reshape(entries.shape)
    return entries.logsumexp(0)


def _expected_terms(
    y: Tensor, means: Tensor, var: Tensor, cap: float, counts: Optional[Tuple[Tensor, ...]], near: Optional[bool] = None
) -> Tensor:
    r"""
    :math:`y\,\mathbb E[\min(f,c)]-\mathbb E[e^{\min(f,c)}]` for :math:`f\sim\mathcal N(m,s^2)` (`means`, variances
    `var`), or :math:`-y\,\mathbb E[e^t-1-t]` with :math:`t=\min(f,c)-\log y` given the count terms `counts` of
    :func:`_count_terms` (large counts); see :func:`_log_link_expected_log_prob`. `near`: whether the cap can matter
    (`None`: decide here; `False`: it does not, for none of the entries).
    """
    # zero variance (f = m, rare): min(m, c), and s = 1 for the formulas (no division by 0 in their derivatives)
    point = var <= 0
    point = point if bool(point.any()) else None
    s = (var if point is None else torch.where(point, torch.ones_like(var), var)).sqrt()
    alpha = (cap - means) / s
    # the cap is too far to matter (P(f > c) and the other corrections below e^-40) unless alpha - s < 9
    near = bool(((alpha - s) < 9.0).any()) if near is None else near
    if near:
        upper = torch.special.ndtr(-alpha)  # P(f > c)
        pdf = torch.exp(-0.5 * alpha.square()) / math.sqrt(2.0 * math.pi)
        # log E[e^{f - m}; f < c] = s^2 / 2 + log Phi(alpha - s); for alpha < s, with Phi(-z) = erfcx(z / sqrt 2)
        # e^{-z^2 / 2} / 2: alpha (s - alpha / 2) + log(erfcx((s - alpha) / sqrt 2) / 2), without the cancellation
        # of s^2 / 2 (wide f); the arguments of log_ndtr are kept above -1e3, where its derivative in torch is finite
        # (and the terms are 0 or unused)
        z = (s - alpha).clamp_min(0.0)
        log_mass = torch.where(
            alpha < s,
            alpha * (s - 0.5 * alpha) + torch.log(0.5 * torch.special.erfcx(z / math.sqrt(2.0))),
            0.5 * s.square() + torch.special.log_ndtr((alpha - s).clamp_min(-1e3)),
        )
        capped = torch.exp(cap + torch.special.log_ndtr((-alpha).clamp_min(-1e3)))  # e^c P(f > c)
    else:  # E[min(f, c)] = m and E[e^min(f, c)] = e^{m + s^2 / 2}
        log_mass = 0.5 * var
    e_rate = torch.exp(means + log_mass) + capped if near else torch.exp(means + log_mass)
    if point is not None:
        e_rate = torch.where(point, means.clamp_max(cap).exp(), e_rate)
    if counts is not None:
        hi, lo = counts[:2]
        delta = (means - hi) - lo  # m - log y
        # E[e^t] - 1 - E[t]: e^{delta + log_mass} - 1 - delta below the cap, of order (delta + log_mass)^2 for small
        # delta + log_mass
        excess = torch.expm1(delta + log_mass) - delta
        if near:
            excess = excess + (means - cap) * upper + s * pdf + capped * torch.exp(-hi - lo)
        if point is not None:
            t = (means.clamp_max(cap) - hi) - lo
            excess = torch.where(point, torch.expm1(t) - t, excess)
        return torch.where(y == 0, -e_rate, -y * excess)
    e_min = means * torch.special.ndtr(alpha) - s * pdf + cap * upper if near else means
    if point is not None:
        e_min = torch.where(point, means.clamp_max(cap), e_min)
    return (y * e_min).masked_fill(y == 0, 0.0) - e_rate


def _far_rate_terms(y: Tensor, means: Tensor, log_mass: Tensor, counts: Optional[Tuple[Tensor, ...]]) -> Tensor:
    r"""
    :math:`y\,\mathbb E[\min(f,c)]-\mathbb E[e^{\min(f,c)}]` where the cap does not matter, given
    :math:`\log\mathbb E[e^{f-m}]` (`log_mass`): :math:`ym-e^{m+\text{log\_mass}}`, or for large counts
    (`counts` of :func:`_count_terms`) :math:`-y(e^{\delta+\text{log\_mass}}-1-\delta)`, :math:`\delta=m-\log y`.
    """
    if counts is None:
        return (y * means).masked_fill(y == 0, 0.0) - torch.exp(means + log_mass)
    delta = (means - counts[0]) - counts[1]
    return torch.where(y == 0, -torch.exp(means + log_mass), -y * (torch.expm1(delta + log_mass) - delta))


class _RateLaw:
    r"""
    For the mixing laws of a consistent q-exponential latent (`laws x J`, flattened; see :func:`_mixing_grid`): the
    nodes :math:`s_j=\log\xi_j` and log weights of their quadrature, :math:`X_j=1/(2\xi_j)`, the Gauss rule in
    :math:`X` (`laws x K`, `None` for :math:`q<1`), and tables (without gradient) on the grids `_V_GRID` and
    `_LAMBDA_GRID`: the largest variance up to which the rule gives :math:`\log M(v)` as the quadrature does, and the
    bounds :math:`G_1(\lambda)=\max_j(\log w_j-\lambda\xi_j)`, :math:`G_2(\lambda)=\max_j(\log w_j-s_j/2-\lambda\xi_j)`
    (convex and decreasing in :math:`\lambda`, so that the chord between two grid points bounds them from above).
    """

    def __init__(self, function_dist: Any, work: torch.dtype, v_range=None, lam_range=None):
        s, log_w = _mixing_grid(function_dist)
        self.shape = s.shape[:-1]
        self.s = s.reshape(-1, s.shape[-1]).to(work)
        self.log_w = log_w.reshape(self.s.shape).to(work)
        self.x = 0.5 * torch.exp(-self.s)
        self.xn = self.xlw = None
        # for q < 1, M(v) is infinite for all v > 0 (the cap always matters), and the moments of X grow too fast
        if float(function_dist.mixing.power) >= 1.0:
            xn, xlw = _gauss_rule_on_grid(self.x, self.log_w, _RATE_NODES)
            if bool(torch.isfinite(xn).all() & torch.isfinite(xlw).all()):
                self.xn, self.xlw = xn, xlw
        device = self.s.device
        self.tail = self.log_w.flip(-1).logcumsumexp(-1).flip(-1)  # log of the weight of the nodes j, j + 1, ...
        self._moments = None
        with torch.no_grad():
            s, log_w, x, eps = self.s, self.log_w.detach(), self.x, torch.finfo(work).eps
            # the rule in X against the quadrature on the grid of v (from the smallest v given): the largest v up to
            # which they agree (the error of the rule grows with v)
            self.v_ok = torch.full(s.shape[:1], -1.0, dtype=work, device=device)
            if self.xn is not None:
                v_grid = _grid(_V_GRID, work, device, v_range)
                if v_grid.numel():
                    xn, xlw = self.xn.detach(), self.xlw.detach()
                    rule = (xlw.unsqueeze(1) + v_grid.view(1, -1, 1) * xn.unsqueeze(1)).logsumexp(-1)
                    grid = (log_w.unsqueeze(1) + v_grid.view(1, -1, 1) * x.unsqueeze(1)).logsumexp(-1)
                    agree = ((rule - grid).abs() <= max(64.0 * eps, 1e-13)).cumprod(-1).bool()  # laws x points
                    self.v_ok = torch.where(agree, v_grid, torch.full_like(v_grid, -1.0)).amax(-1)
            self.lam = _grid(_LAMBDA_GRID, work, device, lam_range)
            xi = s.exp()
            base = log_w.unsqueeze(1) - self.lam.view(1, -1, 1) * xi.unsqueeze(1)  # laws x points x J
            self.g1, self.g2 = base.amax(-1), (base - 0.5 * s.unsqueeze(1)).amax(-1)
            self.g1_0, self.g2_0 = log_w.amax(-1), (log_w - 0.5 * s).amax(-1)  # at lambda = 0

    def moments(self) -> Tensor:
        r"""
        :math:`\log\sum_{j'\ge j}w_{j'}X_{j'}^n` for the nodes :math:`j` and :math:`n<` `_SERIES` (`laws x J x N`).
        """
        if self._moments is None:
            order = torch.arange(_SERIES, dtype=self.s.dtype, device=self.s.device)
            log_x = math.log(0.5) - self.s  # log X
            terms = self.log_w.unsqueeze(-2) + order.view(-1, 1) * log_x.unsqueeze(-2)  # laws x N x J
            self._moments = terms.flip(-1).logcumsumexp(-1).flip(-1).transpose(-1, -2)
        return self._moments

    @classmethod
    def of(cls, function_dist: Any, work: torch.dtype, v: Tensor, lam: Tensor) -> "_RateLaw":
        """The tables for `function_dist` (shared by power and device for untilted laws without gradient)."""
        mixing = function_dist.mixing
        if not mixing._shared_untilted:  # on the part of the grids the variances `v` and the values `lam` need
            return cls(function_dist, work, _span(v), _span(lam))
        key = (float(mixing.power), str(function_dist.mean.device), work)
        if key not in _LAW_CACHE:
            if len(_LAW_CACHE) > 32:
                _LAW_CACHE.clear()
            with torch.inference_mode(False), torch.no_grad():  # cached: normal tensors, also under inference mode
                law = cls(function_dist, work)
                law.moments()
                _LAW_CACHE[key] = law
        return _LAW_CACHE[key]

    def bound(self, table: Tensor, at_zero: Tensor, law: Optional[Tensor], lam: Tensor) -> Tensor:
        """An upper bound of the table function at `lam` (per entry, of the law `law`): the chord of the grid."""
        grid = self.lam
        if grid.numel() == 0:
            return at_zero[0] if law is None else at_zero[law]
        rows = table if law is None else table[law]
        rows = rows.expand(lam.shape[0], -1)
        i = (torch.searchsorted(grid, lam, right=True) - 1).clamp(0, grid.numel() - 1)
        j = (i + 1).clamp_max(grid.numel() - 1)
        lo, hi = rows.gather(-1, i.unsqueeze(-1)).squeeze(-1), rows.gather(-1, j.unsqueeze(-1)).squeeze(-1)
        t = ((lam - grid[i]) / (grid[j] - grid[i]).clamp_min(1e-300)).clamp(0.0, 1.0)
        out = torch.where(lo == hi, lo, lo + t * (hi - lo))
        zero = at_zero.expand(table.shape[0]) if law is None else at_zero[law]
        return torch.where(lam < grid[0], zero.expand(lam.shape), out)


def _grid(spec: Tuple[float, float, int], dtype: torch.dtype, device: torch.device, span=None) -> Tensor:
    """The points of the log10 grid `spec` (all, or from the point at or below span[0] to that at or above span[1])."""
    lo, hi, num = spec
    grid = torch.logspace(lo, hi, num, dtype=dtype, device=device)
    if span is None:
        return grid
    if not span[0] <= span[1]:
        return grid[:0]
    i = max(0, int(torch.searchsorted(grid, torch.tensor(span[0], dtype=dtype, device=device), right=True)) - 1)
    j = min(num, int(torch.searchsorted(grid, torch.tensor(span[1], dtype=dtype, device=device))) + 1)
    return grid[i:j]


def _span(values: Tensor) -> Tuple[float, float]:
    """The smallest and the largest of the positive finite `values` (an empty span if there are none)."""
    values = values[(values > 0) & torch.isfinite(values)]
    if values.numel() == 0:
        return (1.0, 0.0)
    return (float(values.min()), float(values.max()))


def _mixture_expected_terms(
    y: Tensor, means: Tensor, variances: Tensor, cap: float, exact: Tensor, function_dist: Any
) -> Tensor:
    r"""
    :math:`\mathbb E_\xi\big[y\,\mathbb E[\min(f,c)\mid\xi]-\mathbb E[e^{\min(f,c)}\mid\xi]\big]` for a consistent
    q-exponential :math:`f` (:math:`f\mid\xi\sim\mathcal N(m,v/\xi)`), or its large-count form (see
    :func:`_expected_terms`), for each entry (the counts broadcast against the marginals).

    Where the cap does not matter, the conditional expectation is :math:`ym-e^{m+vX}` with :math:`X=1/(2\xi)`, so
    that only :math:`M(v)=\mathbb E[e^{vX}]` is needed: it is computed by a Gauss rule in :math:`X` (`_RATE_NODES`
    nodes, exact for the first terms of its power series), not in :math:`\log\xi` (a Gauss rule in :math:`\log\xi`
    misses the growth of :math:`e^{v/(2\xi)}` at small :math:`\xi`, by up to 100% where :math:`M(v)` approaches its
    divergence). The rule is checked against the quadrature of the mixing law itself (:func:`_mixing_grid`), and the
    cap located by bounds of its effect on that quadrature (the node errors of the plain formula, at most
    :math:`w_je^{c-\alpha_j^2/2}` for the rate and :math:`w_jys_je^{-\alpha_j^2/2}` for the count term, with
    :math:`a=c-m`, :math:`s_j^2=v/\xi_j`, :math:`\alpha_j=a/s_j`, :math:`\alpha_j^2/2=\lambda\xi_j`,
    :math:`\lambda=a^2/(2v)`, and :math:`w_je^{m+s_j^2/2}` where :math:`s_j^2>a`), compared with the size of the result.
    The other entries (where the cap matters, e.g. :math:`M(v)=\infty` for :math:`q<1`, or the rule is not accurate)
    are integrated on the quadrature of the mixing law: with the closed form of :func:`_expected_terms` given
    :math:`\xi_j` at the nodes where the cap can matter (:math:`\alpha_j-s_j<9`, the nodes of small :math:`\xi_j`),
    and the plain formula at the others. Computed in double precision; `exact`: the counts as given.
    """
    dtype, device = means.dtype, means.device
    work = torch.float64 if device.type != "mps" else dtype
    eps = torch.finfo(dtype).eps
    log_tol = math.log(eps) - 4.0  # negligible: below e^-40 (double) or e^-20 (single) of the size of the result
    law_shape = _mixing_grid_shape(function_dist)
    shape = torch.broadcast_shapes(y.shape, means.shape, law_shape)
    yy, mm, vv, ee = (t.expand(shape).reshape(-1) for t in (y, means, variances, exact))
    m, v = mm.to(work), vv.to(work)
    counts = _count_terms(ee, work) if _large_counts(y) else None
    with torch.no_grad():
        md, vd, yd = m.detach(), v.detach(), yy.detach().to(work)
        a = cap - md
        lam = (a.square() / (2.0 * vd)).clamp(1e-300, 1e300)
        valid = (a > 0) & (vd >= 0) & torch.isfinite(vd)
    rate = _RateLaw.of(function_dist, work, vd[valid], lam[valid & (vd > 0)])
    num_laws, num_nodes = rate.s.shape
    law = None
    if num_laws > 1:
        law = torch.arange(num_laws, device=device).reshape(law_shape).expand(shape).reshape(-1)

    def rows(t: Tensor, idx: Optional[Tensor] = None) -> Tensor:  # the rows of a law table for the entries idx
        if law is None:
            return t
        return t[law] if idx is None else t[law[idx]]

    log_mass = None  # log M(v) by the rule in X
    if rate.xn is not None:
        log_mass = (rows(rate.xlw) + v.unsqueeze(-1) * rows(rate.xn)).logsumexp(-1)
    with torch.no_grad():
        if log_mass is None:  # all entries on the quadrature of the mixing law
            log_m = torch.zeros_like(md)
            relevant = torch.ones_like(md, dtype=torch.bool)
        else:
            log_m = log_mass.detach()
            relevant = ~valid | (vd > rows(rate.v_ok))
        positive = (vd > 0) & ~relevant
        # the size of the result (at least 1), to which the errors are compared: the largest of its terms (y m,
        # e^m M(v), log y!), or for large counts the result itself (a sum of terms of one sign)
        if counts is None:
            size = (
                torch.stack([torch.zeros_like(md), (yd * md).abs().log(), md + log_m, (yd + 1).lgamma().log()])
                .nan_to_num(nan=0.0, neginf=0.0)
                .amax(0)
            )
        else:
            far0 = _far_rate_terms(yd, md, log_m, tuple(t.detach() for t in counts))
            size = (far0.abs() + counts[2].detach().abs()).clamp_min(1.0).log()
        everywhere = bool(positive.all())
        if everywhere or bool(positive.any()):
            idx = None if everywhere else positive.nonzero().squeeze(-1)

            def sel(t: Tensor) -> Tensor:
                return t if idx is None else t[idx]

            law_p = None if law is None else sel(law)
            lam_p, v_p, y_p, size_p, a_p = sel(lam), sel(vd), sel(yd), sel(size) + log_tol, sel(a)
            log_j = math.log(num_nodes)
            flag = rate.bound(rate.g1, rate.g1_0, law_p, lam_p) + cap + log_j > size_p
            log_y = torch.where(y_p > 0, y_p, torch.ones_like(y_p)).log()
            reach = rate.bound(rate.g2, rate.g2_0, law_p, lam_p) + log_y + 0.5 * v_p.log() + log_j
            flag |= (y_p > 0) & (reach > size_p)
            # beyond the peak of e^f N(f; m, s_j^2) (s_j^2 > a: xi_j < v / a) the plain formula counts mass above
            # the cap: the nodes there (the first of each law) must carry no weight w_j e^{v X_j}
            limit = v_p / a_p
            xi = rate.s.exp()
            first = int((xi < float(limit.max())).sum(-1).max())
            if first:
                xi_p = xi[:, :first] if law_p is None else xi[law_p, :first]
                lw_p = rate.log_w.detach()[:, :first] if law_p is None else rate.log_w.detach()[law_p, :first]
                x_p = rate.x[:, :first] if law_p is None else rate.x[law_p, :first]
                tilted = torch.where(xi_p < limit.unsqueeze(-1), lw_p + v_p.unsqueeze(-1) * x_p, -math.inf)
                flag |= sel(md) + tilted.amax(-1) + log_j > size_p
            if idx is None:
                relevant = flag
            else:
                relevant[idx] = flag
        far, near = (~relevant).nonzero().squeeze(-1), relevant.nonzero().squeeze(-1)

    if near.numel() == 0:  # the rule in X for all entries
        return _far_rate_terms(yy.to(work), m, log_mass, counts).to(dtype).reshape(shape)
    out = torch.zeros(yy.shape, dtype=work, device=device)
    if far.numel():
        terms = None if counts is None else tuple(t[far] for t in counts)
        out = out.index_put((far,), _far_rate_terms(yy[far].to(work), m[far], log_mass[far], terms))
    # the quadrature of the mixing law: the closed form given xi_j at the first nodes (small xi_j, where the cap can
    # matter: alpha_j - s_j < z, z = 9 in double precision (the corrections below e^-40) and 6.5 in single, i.e. s_j
    # above (sqrt(z^2 + 4 a) - z) / 2, or all nodes for a <= 0), the plain formula at the others
    y_n, m_n, v_n = yy[near].to(work), m[near], v[near]
    c_n = None if counts is None else tuple(t[near] for t in counts)
    law_n = None if law is None else law[near]
    with torch.no_grad():
        a_n, vd_n = a[near], vd[near]
        z = 9.0 if dtype == torch.float64 else 6.5
        sd_star = 0.5 * (torch.sqrt(z * z + 4.0 * a_n.clamp_min(0.0)) - z)
        threshold = torch.where(a_n > 0, vd_n.log() - 2.0 * sd_star.log(), torch.full_like(a_n, math.inf))
        if law_n is None:
            k = torch.searchsorted(rate.s[0].contiguous(), threshold)
        else:
            k = torch.searchsorted(rate.s[law_n].contiguous(), threshold.unsqueeze(-1)).squeeze(-1)
        # the close nodes: (entry r, node j) for j < k_r
        r = torch.repeat_interleave(torch.arange(k.numel(), device=device), k)
        j = torch.arange(r.numel(), device=device) - torch.repeat_interleave(k.cumsum(0) - k, k)
    # the other nodes: W (y m - e^{m + L}), with W their weight (from the cumulated weights of the law) and L = log of
    # their mean of e^{v X} (none if all nodes are close, or of weight 0: then the means are replaced, so that no
    # infinity enters the gradient)
    kk = k.clamp_max(num_nodes - 1)
    weight = rate.tail[0, kk] if law_n is None else rate.tail[law_n, kk]
    with torch.no_grad():
        has_far = (k < num_nodes) & (weight.detach() > -math.inf)
        # log sum_{j >= k} w_j e^{v X_j} by the series sum_n v^n / n! sum_{j >= k} w_j X_j^n where its terms decrease
        # fast enough (v X_k at most 10, or 14 in single precision: the terms beyond _SERIES below 1e-20 or 1e-9 of
        # the sum), else on the nodes
        reach = vd_n * (rate.x[0, kk] if law_n is None else rate.x[law_n, kk])
        series = has_far & (vd_n > 0) & (reach <= (10.0 if dtype == torch.float64 else 14.0))
        # (the table of the moments is kept for the shared laws; for the others it is worth it for enough entries)
        if rate._moments is None and 4 * num_laws * _SERIES > int(series.sum()):
            series = torch.zeros_like(series)
        i_s, i_d = series.nonzero().squeeze(-1), (has_far & ~series).nonzero().squeeze(-1)
    tilted = torch.zeros_like(weight)
    if i_s.numel():
        moments = rate.moments()  # laws x J x N
        rows_s = moments[0, kk[i_s]] if law_n is None else moments[law_n[i_s], kk[i_s]]
        order = torch.arange(moments.shape[-1], dtype=work, device=device)
        terms = rows_s + order * v_n[i_s].log().unsqueeze(-1) - torch.lgamma(order + 1.0)
        tilted = tilted.index_put((i_s,), terms.logsumexp(-1))
    if i_d.numel():
        lw_d, x_d = (rate.log_w, rate.x) if law_n is None else (rate.log_w[law_n[i_d]], rate.x[law_n[i_d]])
        close_d = torch.arange(num_nodes, device=device) < k[i_d].unsqueeze(-1)
        dense = torch.where(close_d, -math.inf, lw_d + v_n[i_d].unsqueeze(-1) * x_d).logsumexp(-1)
        tilted = tilted.index_put((i_d,), dense)
    mean_mass = torch.where(has_far, tilted - weight, torch.zeros_like(tilted))
    m_far = torch.where(has_far, m_n, torch.zeros_like(m_n))
    values = torch.where(has_far, weight.exp() * _far_rate_terms(y_n, m_far, mean_mass, c_n), 0.0)
    if r.numel():
        var = v_n[r] * torch.exp(-(rate.s[0, j] if law_n is None else rate.s[law_n[r], j]))
        c_r = None if c_n is None else tuple(t[r] for t in c_n)
        node = _expected_terms(y_n[r], m_n[r], var, cap, c_r, near=True)
        w = torch.exp(rate.log_w[0, j] if law_n is None else rate.log_w[law_n[r], j])
        values = values.index_add(0, r, w * node)
    out = out.index_put((near,), values)
    return out.to(dtype).reshape(shape)


def _mixing_grid_shape(function_dist: Any) -> torch.Size:
    """The shape of the batch of mixing laws of `function_dist`, as :func:`_mixing_grid` gives it (no node axis)."""
    quad = function_dist.mixing.quadrature
    nodes = quad.nodes
    shape = list(nodes.shape[:-1])
    for d in range(nodes.dim() - 1):
        if nodes.shape[d] > 1 and nodes.stride(d) == 0 and quad.log_integrand.stride(d) == 0:
            shape[d] = 1
    return torch.Size(shape) + torch.Size(_event_trailing(function_dist))


def _log_link_expected_log_prob(observations: Tensor, function_dist: Any, max_log_rate: float) -> Tensor:
    r"""
    :math:`\mathbb E_f[\log\mathrm{Poisson}(y;e^{\min(f,c)})]=y\,\mathbb E[\min(f,c)]-\mathbb E[e^{\min(f,c)}]-\log y!`
    for each observation, in closed form: for :math:`f\sim\mathcal N(m,s^2)` and :math:`\alpha=(c-m)/s`,

    .. math::
        \mathbb E[\min(f,c)]=m\Phi(\alpha)-s\varphi(\alpha)+c\,\Phi(-\alpha),\qquad
        \mathbb E[e^{\min(f,c)}]=e^{m+s^2/2}\Phi(\alpha-s)+e^c\Phi(-\alpha),

    and for a consistent q-exponential :math:`f` its expectation over the mixing variable
    (:func:`_mixture_expected_terms`). For large counts (see `_LARGE_COUNT`) the same in the form
    :math:`-y\,\mathbb E[e^t-1-t]-C(y)`, :math:`t=\min(f,c)-\log y` (:func:`_count_terms`), without cancellation. The
    counts broadcast against the marginals (also with leading batch dimensions).
    """
    means, variances = function_dist.mean, function_dist.variance
    dtype = means.dtype if means.dtype in (torch.float32, torch.float64) else torch.float32
    means, variances = means.to(dtype), variances.to(dtype)
    y, exact = _counts(observations, dtype, means.device)
    cap = min(max_log_rate, math.log(torch.finfo(dtype).max) - 1.0)
    counts = _count_terms(exact, dtype) if _large_counts(y) else None
    log_factorial = (y + 1).lgamma() if counts is None else counts[2]
    if not _uses_mixing(function_dist):
        return _expected_terms(y, means, variances, cap, counts) - log_factorial
    return _mixture_expected_terms(y, means, variances, cap, exact, function_dist) - log_factorial


class PoissonLikelihood(_OneDimensionalLikelihood):
    r"""
    A Poisson likelihood for regressing over count data.

    The Poisson distribution is parameterized by :math:`\lambda > 0` (rate parameter),
    which represents the expected number of events occurring in a fixed interval.

    The rate parameter is derived from the GP function samples through a softplus transformation (default) or the
    exponential (the log link):

    .. math::
        \begin{equation*}
            \lambda = \text{softplus}(f) \quad\text{or}\quad \lambda = e^{\min(f, f_{\max})}
        \end{equation*}

    where :math:`f` is the GP function sample and :math:`f_{\max}` (`max_log_rate`) keeps the rate finite at
    quadrature nodes far in a heavy tail of a q-exponential :math:`f` (with the log link, the log density
    :math:`y\min(f,f_{\max})-e^{\min(f,f_{\max})}-\log y!` is computed from the log-rate, so it stays finite where the
    rate underflows; half-precision samples are computed in single precision, and :math:`f_{\max}` is lowered to the
    log of the largest finite number of the working precision, less 1).

    The likelihood is then:

    .. math::
        p(y \mid f) = \text{Poisson}(\lambda)

    The expectations over a consistent q-exponential :math:`f` use a Gauss rule over its mixing variable and the
    Gauss-Hermite rule given it (:class:`~qpytorch.utils.quadrature.QExponentialQuadrature1D`). With the log link the
    expected log likelihood given the mixing variable is in closed form, and its expectation over the mixing variable is
    exact where the cap :math:`f_{\max}` does not matter (a Gauss rule in :math:`1/\xi`, in which the expected rate is
    a power series) and computed on the fine quadrature of the mixing law where it does (heavy tails: for
    :math:`q\le1` the expected rate without the cap can be infinite). A subclass that changes the conditional
    distribution (:meth:`forward`, e.g. an exposure offset) is integrated by the generic quadrature.
    This likelihood does not have learnable parameters.

    :param link: `'softplus'` (default) or `'exp'` (the log link).
    :param max_log_rate: The largest log-rate :math:`f_{\max}` with the log link (default: 60).

    :ivar torch.Tensor rate: :math:`\lambda` parameter (rate)
    """

    def __init__(self, link: str = "softplus", max_log_rate: float = 60.0):
        super().__init__()
        if link not in ("softplus", "exp"):
            raise ValueError(f"Unknown link {link!r}: use 'softplus' or 'exp'.")
        if not max_log_rate > 0:
            raise ValueError(f"max_log_rate must be positive, got {max_log_rate}.")
        self.link = link
        self.max_log_rate = float(max_log_rate)

    def forward(self, function_samples: Tensor, *args: Any, **kwargs: Any) -> Poisson:
        if self.link == "exp":
            return _LogRatePoisson(function_samples, self.max_log_rate)
        return _SoftplusPoisson(function_samples)

    def expected_log_prob(self, observations: Tensor, function_dist: Any, *args: Any, **kwargs: Any) -> Tensor:
        r"""
        :math:`\mathbb E_f[\log p(y\mid f)]` for each observation (used by
        :obj:`~qpytorch.mlls.VariationalELBO`). With the log link it is in closed form (truncated-normal moments of
        :math:`\min(f,f_{\max})` given the mixing variable), exact where the Gauss-Hermite rule is approximate (wide
        marginals, the cap).
        """
        if self.link != "exp" or not self._builtin_forward:
            return super().expected_log_prob(observations, function_dist, *args, **kwargs)
        return _log_link_expected_log_prob(observations, function_dist, self.max_log_rate)

    def log_marginal(self, observations: Tensor, function_dist: Any, *args: Any, **kwargs: Any) -> Tensor:
        r"""
        :math:`\log\mathbb E_f[p(y\mid f)]` for each observation. With the log link, the part of :math:`f` above
        :math:`f_{\max}`, where :math:`p(y\mid f)` is constant, is integrated exactly, and the entries the
        Gauss-Hermite rule does not resolve (large counts, a narrow likelihood) are integrated by a rule centred at
        the mode, with analytic derivatives (also in inference mode).
        """
        if self.link != "exp" or not self._builtin_forward:
            return super().log_marginal(observations, function_dist, *args, **kwargs)
        return _log_link_marginal(observations, function_dist, self.max_log_rate, self.quadrature)

    @property
    def _builtin_forward(self) -> bool:
        """
        True if the conditional distribution is that of this class: a subclass that changes it (e.g. adds an offset to
        the log-rate in :meth:`forward`) is integrated by the generic quadrature of its :meth:`forward`.
        """
        return type(self).forward is PoissonLikelihood.forward
