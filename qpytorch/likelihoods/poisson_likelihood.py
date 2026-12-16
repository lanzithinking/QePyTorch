from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Poisson

from ..distributions import base_distributions
from ..utils.quadrature import _left_pad, mixing_gauss_rule
from .likelihood import _OneDimensionalLikelihood

# Above these counts the direct form y f - e^f - log y! of the Poisson log density, a difference of terms of size
# about y log y, loses more than about 1e-3 to rounding (in either precision): _stable_log_density
_LARGE_COUNT = {torch.float32: 2.0**10, torch.float64: 2.0**37}
# Gauss-Legendre rule on [-1, 1] for the integrals of the log marginal cut by the cap of the log-rate
_LEGENDRE_NODES = 48
_LEGENDRE_CACHE: dict = {}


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


def _large_counts(value: Tensor) -> bool:
    """True if some count is so large that the direct form of the log density loses precision (see `_LARGE_COUNT`)."""
    limit = _LARGE_COUNT.get(value.dtype, _LARGE_COUNT[torch.float32])
    return value.numel() > 0 and bool((value > limit).any())


def _count_terms(value: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    r"""
    For counts :math:`y`: :math:`\log y` as a sum of two numbers of the precision of `value` (high and low parts, 0
    for :math:`y=0`), and :math:`C(y)=\log y!-y\log y+y` (Stirling's series for :math:`y\ge10`), computed in double
    precision, so that :math:`\log p=-y(e^t-1-t)-C(y)` with :math:`t=f-\log y` is accurate for large counts.
    """
    y = value.detach().to(torch.float64) if value.device.type != "mps" else value.detach()
    pos = y > 0
    log_y = torch.where(pos, y, torch.ones_like(y)).log()
    big = y >= 10
    z = torch.where(big, y, torch.full_like(y, 10.0))
    z2 = z * z
    series = 0.5 * torch.log(2 * math.pi * z) + (1 / 12 - (1 / 360 - (1 / 1260 - 1 / (1680 * z2)) / z2) / z2) / z
    direct = torch.lgamma(y + 1) - torch.where(pos, y * log_y, torch.zeros_like(y)) + y
    hi = log_y.to(value.dtype)
    lo = (log_y - hi.to(log_y.dtype)).to(value.dtype)
    return hi, lo, torch.where(big, series, direct).to(value.dtype)


def _stable_log_density(f: Tensor, value: Tensor, rate: Tensor) -> Tensor:
    r"""
    The Poisson log density at the log-rate `f` (rate `rate`) in the form :math:`-y(e^t-1-t)-C(y)`,
    :math:`t=f-\log y` (:func:`_count_terms`), :math:`-e^f` at :math:`y=0`: a sum of terms of the size of the result
    (no cancellation of terms of size :math:`y\log y`), for large counts.
    """
    hi, lo, c = _count_terms(value)
    t = (f - hi) - lo
    return torch.where(value == 0, -rate, -value * (torch.expm1(t) - t) - c)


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
        value = torch.as_tensor(value, dtype=f.dtype, device=f.device)  # (lgamma has no half-precision CPU kernel)
        if _large_counts(value):
            return _stable_log_density(f, value, self.rate)
        # a count of 0 gives -e^f, also at a zero rate (f = -inf, where y f would be 0 * (-inf))
        return (value * f).masked_fill(value == 0, 0.0) - self.rate - (value + 1).lgamma()


def _log_link_values(f: Tensor, value: Tensor, log_factorial: Tensor, stable: bool) -> Tensor:
    """The Poisson log density at log-rates `f` (already capped), with log y! given."""
    if stable:
        return _stable_log_density(f, value, f.exp())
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
    gradient (the gradient flows through :math:`\phi` at the nodes and through the part above the cap).
    """
    log_2pi = math.log(2.0 * math.pi)
    hi, lo, c_y = _count_terms(y)

    def phi(f: Tensor, i: Optional[Tensor], m: Tensor, s: Tensor) -> Tensor:
        # log Poisson(y; e^f) + log N(f; m, s^2) for f <= cap (as _stable_log_density) at nodes f (entries x nodes)
        # of the entries i (all if None)
        yi, hii, loi, ci = (t if i is None else t[i] for t in (y, hi, lo, c_y))
        t = (f - hii.unsqueeze(-1)) - loi.unsqueeze(-1)
        log_lik = torch.where(
            (yi == 0).unsqueeze(-1), -f.exp(), -yi.unsqueeze(-1) * (torch.expm1(t) - t) - ci.unsqueeze(-1)
        )
        m, s = m.unsqueeze(-1), s.unsqueeze(-1)
        return log_lik - 0.5 * ((f - m) / s).square() - s.log() - 0.5 * log_2pi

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
            if bool((step.abs() <= 1e-13 * (1.0 + mode.abs())).all()):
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
    tail = _stable_log_density(torch.full_like(y, cap), y, torch.full_like(y, math.exp(cap)))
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
    it does not resolve, those whose mass reaches the cap :math:`f_{\max}` and, in single precision, large counts
    are computed by :func:`_hard_log_integrals` (in double precision), gathered. Derivatives are analytic (no autograd:
    usable in inference mode), and the counts are checked and :math:`\log y!` computed once.
    """
    means, variances = function_dist.mean, function_dist.variance
    dtype = means.dtype if means.dtype in (torch.float32, torch.float64) else torch.float32
    means, variances = means.to(dtype), variances.to(dtype)
    y = torch.as_tensor(observations, dtype=dtype, device=means.device)
    if not bool(((y >= 0) & (y == y.floor())).all()):
        raise ValueError("The observations of a Poisson likelihood must be non-negative integers (counts).")
    cap = min(max_log_rate, math.log(torch.finfo(dtype).max) - 1.0)
    rule = mixing_gauss_rule(function_dist, quadrature.num_mixing_nodes)
    if rule is None:
        xi, log_w = torch.ones(1, dtype=dtype, device=means.device), torch.zeros(1, dtype=dtype, device=means.device)
    else:
        xi, w = rule
        log_w = w.clamp_min(1e-300).log()
    num_dims = max(means.dim(), xi.dim() - 1)
    xi, log_w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(log_w, num_dims).unsqueeze(0)  # 1 x J x ...
    x = quadrature.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
    log_h = quadrature.weights.to(means).log().reshape(x.shape) - 0.5 * math.log(math.pi)
    sd = torch.sqrt(variances / xi)  # 1 x J x ...
    log_factorial = (y + 1).lgamma()
    stable = _large_counts(y)
    values = _log_link_values((sd * math.sqrt(2.0) * x + means).clamp_max(cap), y, log_factorial, stable)
    terms = values + log_h + log_w
    entries = terms.logsumexp(0)  # J x ... x n
    with torch.no_grad():  # the entries the rule does not resolve (see log_forward), or reaches the cap
        inner = terms - log_w
        share = torch.exp(inner - inner.logsumexp(0, keepdim=True)).amax(0)
        k = inner.argmax(0)
        limit = 1.35 * float(quadrature.weights.max()) / math.sqrt(math.pi)
        hard = (share > limit) | (k == 0) | (k == x.shape[0] - 1)
        s0, m0 = sd.squeeze(0).expand(entries.shape), means.expand(entries.shape)
        tail = _log_link_values(torch.full_like(s0, cap), y.expand(entries.shape), log_factorial, stable)
        hard |= tail + torch.special.log_ndtr((m0 - cap) / s0) > inner.logsumexp(0) - 40.0
        index = hard.reshape(-1).nonzero().squeeze(-1)
    if index.numel():
        work = torch.float64 if means.device.type != "mps" else dtype

        def gather(t: Tensor) -> Tensor:
            return t.expand(entries.shape).reshape(-1)[index].to(work)

        out = _hard_log_integrals(
            gather(y),
            gather(means),
            gather(sd.squeeze(0)),
            cap,
            quadrature.locations.to(device=means.device, dtype=work),
            quadrature.weights.to(device=means.device, dtype=work).log() - 0.5 * math.log(math.pi),
        )
        out = out + gather(log_w.squeeze(0))
        entries = entries.reshape(-1).index_put((index,), out.to(dtype)).reshape(entries.shape)
    return entries.logsumexp(0)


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
    Gauss-Hermite rule given it (:class:`~qpytorch.utils.quadrature.QExponentialQuadrature1D`).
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
        rates = torch.nn.functional.softplus(function_samples)
        return base_distributions.Poisson(rates)

    def log_marginal(self, observations: Tensor, function_dist: Any, *args: Any, **kwargs: Any) -> Tensor:
        r"""
        :math:`\log\mathbb E_f[p(y\mid f)]` for each observation. With the log link, the part of :math:`f` above
        :math:`f_{\max}`, where :math:`p(y\mid f)` is constant, is integrated exactly, and the entries the
        Gauss-Hermite rule does not resolve (large counts, a narrow likelihood) are integrated by a rule centred at
        the mode, with analytic derivatives (also in inference mode).
        """
        if self.link != "exp":
            return super().log_marginal(observations, function_dist, *args, **kwargs)
        return _log_link_marginal(observations, function_dist, self.max_log_rate, self.quadrature)
