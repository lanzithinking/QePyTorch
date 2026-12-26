#!/usr/bin/env python3

r"""
The mixing law of the consistent q-exponential distribution.

A consistent q-exponential random vector is a Gaussian scale mixture

.. math::

    \mathbf u = \boldsymbol\mu + \mathbf L \mathbf z / \sqrt{\xi}, \qquad
    \mathbf z \sim \mathcal N(\mathbf 0, \mathbf I_d), \quad \xi \sim F_q \perp \mathbf z,

where the law :math:`F_q` of the precision :math:`\xi` does not depend on the dimension :math:`d`
(this is what makes the family consistent, Kano (1994)). For :math:`0 < q < 2`, :math:`\xi = 2^{1-2/q} T`
where :math:`T` has density proportional to :math:`t^{-1/2} f_{q/2}(t)` and :math:`f_a` is the positive
:math:`a`-stable density (Laplace transform :math:`e^{-s^a}`). For :math:`q = 2`, :math:`\xi \equiv 1`.

This module implements :math:`F_q` and its two-parameter tilts

.. math::

    F_q^{(\nu,\rho)}(d\xi) \propto \xi^{\nu/2} e^{-\rho\xi/2} F_q(d\xi),
    \qquad M_\nu(\rho) = \mathbb E_{F_q}\left[\xi^{\nu/2} e^{-\rho\xi/2}\right],

which are closed under conditioning: if :math:`\mathbf u` has mixing law :math:`F_q^{(\nu,\rho)}` and
:math:`d_2` coordinates :math:`\mathbf u_2` are observed with Mahalanobis distance :math:`r_2`, then
:math:`\xi \mid \mathbf u_2 \sim F_q^{(\nu+d_2,\rho+r_2)}`.

All quantities are computed in double precision by quadrature in :math:`s=\log\xi` on a sinh-mapped grid that is
centred at the mode of the (tilted) density and scaled by its curvature, with :math:`\log f_{q/2}` evaluated by the
Zolotarev integral or the Pollard series. Everything is differentiable (by automatic differentiation) with respect to
the power :math:`q` and the tilt :math:`(\nu,\rho)`; samples are drawn either exactly (untilted law) or by inverting the
quadrature CDF, which gives implicit reparameterization gradients.

Exact draws of the untilted law (:func:`sample_qexponential_mixing`) use one of two representations:

* the tilted Kanter representation (Algorithm 1 of the consistent Q-EP paper), for every :math:`q`: an angle
  :math:`V\propto A(v)^{-(1/q-1/2)}` on :math:`(0,\pi)` drawn by rejection, :math:`G\sim\Gamma(1/q+1/2,1)` and
  :math:`\xi=2^{1-2/q}(A(V)/G)^{(2-q)/q}`;
* for a rational stable index :math:`q/2=m/n` (lowest terms), a product of independent gamma and beta variables
  without rejection (from the Mellin transform :math:`\mathbb E[\xi^{-s}]` and Gauss's multiplication formula):

  .. math::

      \xi^{-1}=2^{2/q-1}W^{1/m},\qquad W=\frac{n^n}{m^m}\prod_{j=1}^{m-1}B_j\prod_{k=m}^{n-1}G_k,\qquad
      B_j\sim\mathrm{Beta}\Big(\frac jn+\frac1{2m},\frac jm-\frac jn\Big),\quad
      G_k\sim\Gamma\Big(\frac kn+\frac1{2m},1\Big).

  For :math:`q=1` this is :math:`\xi^{-1}\sim\mathrm{Exp}` with mean :math:`\kappa_1=8`; for :math:`q=2/3`,
  :math:`\xi^{-1}=108\,G_{5/6}G_{7/6}`; for :math:`q=1/2`, :math:`\xi^{-1}=2048\,G_{3/4}G_1G_{5/4}`; for
  :math:`q=4/3`, :math:`\xi^{-1}=\sqrt2\,(\frac{27}4B\,G_{11/12})^{1/2}` with :math:`B\sim\mathrm{Beta}(\frac7{12},
  \frac16)`. By default the product is used where it is faster than rejection (:math:`q=1,2/3,1/2`).

Fast draws without gradients (:meth:`QExponentialMixing.sample`, :func:`sample_qexponential_mixing` with a tilt, and
:func:`qexponential_mixing_icdf`, as needed by Gibbs and white-noise MCMC samplers) do not place quadrature nodes:

* for :math:`q=1`, :math:`\xi\sim F_1^{(\nu,\rho)}` is generalized inverse Gaussian,
  :math:`\mathrm{GIG}(\nu/2-1,\rho,1/4)` (density proportional to
  :math:`\xi^{\nu/2-2}e^{-(\rho\xi+1/(4\xi))/2}`), and is drawn exactly by the rejection sampler of Devroye (2014),
  whose rejection rate is bounded uniformly in the tilt;
* otherwise the inverse CDF is computed on the cached table of :math:`\log p(s)` (:math:`2^{14}` nodes): with the log
  density linear between the table nodes it uses (about 32 per standard deviation of :math:`\log\xi` in the bulk;
  at most 2048 for one law, 768 for each law of a batch), the density is exponential on each cell and the CDF and its
  inverse are in closed form. Laws narrower than the table spacing (:math:`\nu` of the order of :math:`10^4` to
  :math:`10^5` or more) are refined on their own window. The CDF errors are at most about :math:`5\times10^{-5}`
  (:math:`10^{-8}` for the untilted law, on every table node), below those of the inverse of the 192-node quadrature
  CDF (about :math:`10^{-4}`), which :meth:`QExponentialMixing.rsample` keeps for its implicit gradients.
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Number
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch.distributions import constraints
from torch.distributions.kl import register_kl
from torch.distributions.utils import broadcast_all

from gpytorch.distributions.distribution import Distribution

__all__ = [
    "QExponentialMixing",
    "log_M",
    "log_qexponential_mixing_density",
    "qexponential_kappa",
    "qexponential_inverse_moment",
    "sample_qexponential_mixing",
    "qexponential_mixing_icdf",
    "LogMTable",
]

_DTYPE = torch.float64
_NUM_SERIES_TERMS = 64  # terms of the Pollard series
_NUM_PILOT = 512  # pilot grid used to locate the bulk of the (tilted) density
_NUM_NODES = 192  # quadrature nodes per tilted law
_TAIL_DROP = 60.0  # the quadrature window keeps the region where the log integrand is above its max minus this
_S_MAX = 700.0  # largest log xi on any grid (exp(709) overflows in double precision)
_NEWTON_STEPS = 8


def _as_power(power: Union[Tensor, Number]) -> Tensor:
    if hasattr(power, "power") and not isinstance(power, Tensor):  # qpytorch.distributions.Power module
        power = power.power
    if not isinstance(power, Tensor):
        power = torch.tensor(float(power), dtype=_DTYPE)
    if power.numel() != 1:
        raise ValueError(
            "The consistent q-exponential distribution supports a scalar power only; "
            f"got a power of shape {tuple(power.shape)}."
        )
    return power.reshape(())


def _is_two(power: Tensor) -> bool:
    return abs(float(power.detach()) - 2.0) < 1e-12


def _check_power(power: Tensor) -> None:
    q = float(power.detach())
    if not (0.0 < q <= 2.0 + 1e-12):
        raise ValueError(
            f"The consistent q-exponential distribution requires 0 < power <= 2 (got power={q}). "
            "No consistent elliptical family has q > 2; use the legacy distributions "
            "(e.g. qpytorch.legacy.distributions.MultivariateQExponential) for q > 2."
        )


# --------------------------------------------------------------------------------------------------------------------
# closed forms
# --------------------------------------------------------------------------------------------------------------------
def qexponential_kappa(power: Union[Tensor, Number]) -> Tensor:
    r"""
    Variance of the univariate q-exponential density :math:`\pi_q(u)\propto e^{-|u|^q/2}`:
    :math:`\kappa_q = 2^{2/q}\Gamma(3/q)/\Gamma(1/q) = \mathbb E_{F_q}[\xi^{-1}]`.
    It is the factor between the covariance of a consistent q-exponential vector and its scale matrix,
    and it does not depend on the dimension.
    """
    q = _as_power(power).to(_DTYPE)
    return torch.exp(2.0 / q * math.log(2.0) + torch.lgamma(3.0 / q) - torch.lgamma(1.0 / q))


def qexponential_inverse_moment(power: Union[Tensor, Number], s: Union[Tensor, Number]) -> Tensor:
    r"""
    Negative moments of the mixing law, :math:`\mathbb E_{F_q}[\xi^{-s}]`, for :math:`s > -(q+1)/2`:

    .. math::
        \mathbb E[\xi^{-s}] = 2^{(2/q-1)s}\frac{\Gamma(1+\frac{2s+1}q)\Gamma(\frac32)}{\Gamma(s+\frac32)\Gamma(1+\frac1q)}.
    """
    q = _as_power(power).to(_DTYPE)
    s = torch.as_tensor(s, dtype=_DTYPE, device=q.device)
    return torch.exp(
        (2.0 / q - 1.0) * s * math.log(2.0)
        + torch.lgamma(1.0 + (2.0 * s + 1.0) / q)
        + math.lgamma(1.5)
        - torch.lgamma(s + 1.5)
        - torch.lgamma(1.0 + 1.0 / q)
    )


def _log_inverse_moment(q: Tensor, s: Tensor) -> Tensor:
    r""":math:`\log\mathbb E_{F_q}[\xi^{-s}]` for :math:`s>-(q+1)/2` (differentiable in :math:`q` and :math:`s`)."""
    return (
        (2.0 / q - 1.0) * s * math.log(2.0)
        + torch.lgamma(1.0 + (2.0 * s + 1.0) / q)
        + math.lgamma(1.5)
        - torch.lgamma(s + 1.5)
        - torch.lgamma(1.0 + 1.0 / q)
    )


def _log_M_at_zero(q: Tensor, nu: Tensor) -> Tensor:
    r"""
    :math:`\log M_\nu(0)=\log\mathbb E_{F_q}[\xi^{\nu/2}]` (the boundary :math:`\rho=0`), in closed form: finite for
    :math:`\nu<q+1` and :math:`+\infty` (a divergent integral) for :math:`\nu\ge q+1`.
    """
    q, nu = q.to(_DTYPE), nu.to(_DTYPE)
    finite = nu < q + 1.0
    nu_safe = torch.where(finite, nu, torch.zeros_like(nu))
    val = _log_inverse_moment(q, -0.5 * nu_safe)
    return torch.where(finite, val, torch.full_like(val, math.inf))


def _exp_or_inf(log_value: Tensor) -> Tensor:
    r"""`exp(log_value)`, `+inf` where `log_value` is `+inf`, with finite gradients (zero where infinite)."""
    finite = torch.isfinite(log_value)
    res = torch.exp(torch.where(finite, log_value, torch.zeros_like(log_value)))
    return torch.where(finite, res, torch.full_like(res, math.inf))


def _mean_log_at_zero(q: Tensor, nu: Tensor) -> Tensor:
    r"""
    :math:`\mathbb E[\log\xi]` under :math:`F_q^{(\nu,0)}` (:math:`\nu<q+1`): :math:`2\,\partial_\nu\log M_\nu(0)`.
    """
    q, nu = q.to(_DTYPE), nu.to(_DTYPE)
    s = -0.5 * nu  # d/ds log E[xi^{-s}] at s = -nu/2, and E[log xi] = -d/ds
    d = (2.0 / q - 1.0) * math.log(2.0) + 2.0 / q * torch.digamma(1.0 + (2.0 * s + 1.0) / q) - torch.digamma(s + 1.5)
    return -d


# --------------------------------------------------------------------------------------------------------------------
# log density of s = log(xi)
# --------------------------------------------------------------------------------------------------------------------
# Breakpoints of the Zolotarev integral, in y = log(A(v) t^{-a/(1-a)}): the integrand is exp(y - e^y) dv, so its mass
# sits in -40 < y < 4.5 when the domain allows it; when y(0+) is large (left tail of f_a) the mass sits just above
# y(0+), within a drop of the log integrand by 0.05 ... 64.
_Y_BREAKS = (
    -40.0, -30.0, -24.0, -19.0, -15.0, -12.0, -9.5, -7.5, -6.0, -4.75, -3.75, -3.0, -2.25, -1.5, -0.75,
    0.0, 0.6, 1.2, 1.8, 2.4, 3.0, 3.6, 4.5,
)
_Y_DROPS = (0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)
_NUM_GL_PER_SEGMENT = 8
_NUM_V_GRID = 4096
_SMALL_V = 1e-3


def _log_kanter_A(v: Tensor, a: Tensor) -> Tensor:
    r"""
    :math:`\log A_a(v)`, :math:`A_a(v)=\sin(av)^{a/(1-a)}\sin((1-a)v)/\sin(v)^{1/(1-a)}` on :math:`(0,\pi)`.
    Near :math:`v=0` the series :math:`\log A_a(0+)+\frac a2v^2+\frac{a(1-a+a^2)}{36}v^4` avoids cancellation.
    """
    log_A0 = (a / (1.0 - a)) * torch.log(a) + torch.log1p(-a)
    v_big = v.clamp_min(_SMALL_V)
    direct = (a / (1.0 - a)) * torch.log(torch.sin(a * v_big)) + torch.log(torch.sin((1.0 - a) * v_big)) - torch.log(
        torch.sin(v_big)
    ) / (1.0 - a)
    v2 = v * v
    series = log_A0 + 0.5 * a * v2 + a * (1.0 - a + a * a) / 36.0 * v2 * v2
    return torch.where(v < _SMALL_V, series, direct)


def _log_A_excess(v: Tensor, a: float) -> Tensor:
    """log A(v) - log A(0+) (no gradient needed: used to place nodes)."""
    a_t = torch.tensor(a, dtype=_DTYPE, device=v.device)
    log_A0 = (a / (1.0 - a)) * math.log(a) + math.log1p(-a)
    return _log_kanter_A(v, a_t) - log_A0


_V_GRID_CACHE: dict = {}


def _v_grid(a: float, device) -> Tuple[Tensor, Tensor]:
    """A monotone table of (log A(v) - log A(0+), v), dense near both ends of (0, pi), for inverting log A."""
    key = (round(a, 15), str(device))
    if key not in _V_GRID_CACHE:
        if len(_V_GRID_CACHE) > 64:
            _V_GRID_CACHE.clear()
        with torch.inference_mode(False), torch.no_grad():  # cached: normal tensors, also under inference mode
            u = torch.linspace(0.0, 1.0, _NUM_V_GRID + 2, dtype=_DTYPE, device=device)[1:-1]
            v = math.pi * u * u * (3.0 - 2.0 * u)
            L = _log_A_excess(v, a)
            L, _ = torch.cummax(L, dim=0)  # guard against round-off
            _V_GRID_CACHE[key] = (L.contiguous(), v.contiguous())
    return _V_GRID_CACHE[key]


def _invert_log_A_excess(delta: Tensor, a: float) -> Tensor:
    """Approximate v in [0, pi) with log A(v) - log A(0+) = delta (delta >= 0); used only to place quadrature nodes."""
    L, v = _v_grid(a, delta.device)
    flat = delta.reshape(-1).contiguous()
    j = torch.searchsorted(L, flat).clamp(1, L.numel() - 1)
    L0, L1, v0, v1 = L[j - 1], L[j], v[j - 1], v[j]
    frac = ((flat - L0) / (L1 - L0).clamp_min(1e-300)).clamp(0.0, 1.0)
    interp = v0 + frac * (v1 - v0)
    small = torch.sqrt(2.0 * flat.clamp_min(0.0) / a)
    out = torch.where(flat < L[0], torch.minimum(small, v[0]), interp)
    out = torch.where(flat > L[-1], v[-1], out)
    return out.reshape(delta.shape)


def _log_stable_density(log_t: Tensor, a: Tensor) -> Tensor:
    r"""
    :math:`\log f_a(t)` of the positive :math:`a`-stable law (Laplace transform :math:`e^{-s^a}`), :math:`0<a<1`,
    as a function of :math:`\log t`: Pollard's series where :math:`t^{-a}\le 1/2` and Zolotarev's integral
    elsewhere, the latter by composite Gauss-Legendre rules on segments that follow the peak of the integrand.
    Differentiable in :math:`a` (the nodes are placed without gradient).
    """
    log_tau = -a.detach() * log_t.detach()  # tau = t^{-a}
    use_series = log_tau <= -math.log(2.0)
    out = torch.empty_like(log_t * a)

    if use_series.any():
        lt = log_t[use_series]
        ltau = (-a * lt).unsqueeze(-1)
        k = torch.arange(1, _NUM_SERIES_TERMS + 1, dtype=_DTYPE, device=log_t.device)
        ak = a * k
        sin_term = torch.sin(math.pi * ak)
        log_mag = torch.lgamma(ak + 1.0) - torch.lgamma(k + 1.0) + torch.log(sin_term.abs().clamp_min(1e-300))
        sign = torch.sign(sin_term) * torch.where(k % 2 == 1, 1.0, -1.0).to(_DTYPE)
        log_terms = log_mag + k * ltau
        m = log_terms[..., :1].detach()
        total = (sign * torch.exp(log_terms - m)).sum(-1, keepdim=True)
        out[use_series] = (m + torch.log(total.clamp_min(1e-300))).squeeze(-1) - math.log(math.pi) - lt

    if (~use_series).any():
        lt = log_t[~use_series]
        a_f = float(a.detach())
        log_sigma = -(a / (1.0 - a)) * lt.unsqueeze(-1)  # sigma = t^{-a/(1-a)}
        with torch.no_grad():
            log_A0 = (a_f / (1.0 - a_f)) * math.log(a_f) + math.log1p(-a_f)
            y0 = log_A0 + log_sigma.detach()  # y at v = 0+
            breaks = torch.tensor(_Y_BREAKS, dtype=_DTYPE, device=lt.device)
            drops = torch.tensor(_Y_DROPS, dtype=_DTYPE, device=lt.device)
            delta = torch.cat(
                [
                    torch.zeros_like(y0),
                    (breaks - y0).clamp_min(0.0),
                    torch.nn.functional.softplus(torch.log(drops) - y0),  # log(e^{y0} + drop) - y0
                ],
                dim=-1,
            )
            delta, _ = torch.sort(delta, dim=-1)
            vb = _invert_log_A_excess(delta, a_f)
            vb, _ = torch.cummax(vb, dim=-1)
            x, w = _gauss_legendre_unit(_NUM_GL_PER_SEGMENT, lt.device)
            half = 0.5 * (vb[..., 1:] - vb[..., :-1])
            mid = 0.5 * (vb[..., 1:] + vb[..., :-1])
            nodes = (mid.unsqueeze(-1) + half.unsqueeze(-1) * x).flatten(-2)
            logw = (torch.log(half.clamp_min(1e-300)).unsqueeze(-1) + torch.log(w)).flatten(-2)
            logw = torch.where((half > 0).unsqueeze(-1).expand(*half.shape, x.numel()).flatten(-2), logw, -math.inf)
        logA = _log_kanter_A(nodes, a)
        terms = logA + logw - torch.exp(logA + log_sigma)
        out[~use_series] = (
            torch.log(a / ((1.0 - a) * math.pi)) - lt / (1.0 - a) + torch.logsumexp(terms, dim=-1)
        )
    return out


_GLU_CACHE: dict = {}


def _gauss_legendre_unit(n: int, device) -> Tuple[Tensor, Tensor]:
    key = (n, str(device))
    if key not in _GLU_CACHE:
        import numpy as np

        x, w = np.polynomial.legendre.leggauss(n)
        with torch.inference_mode(False):  # cached: normal tensors, also under inference mode
            _GLU_CACHE[key] = (
                torch.as_tensor(x, dtype=_DTYPE, device=device),
                torch.as_tensor(w, dtype=_DTYPE, device=device),
            )
    return _GLU_CACHE[key]


def log_qexponential_mixing_density(s: Tensor, power: Union[Tensor, Number]) -> Tensor:
    r"""
    Log density of :math:`s=\log\xi` for :math:`\xi\sim F_q`, :math:`0<q<2`
    (the density of :math:`\xi` itself is :math:`e^{\text{this}-s}`).
    """
    q = _as_power(power).to(_DTYPE)
    s = s.to(_DTYPE)
    a = q / 2.0
    log_t = s + (2.0 / q - 1.0) * math.log(2.0)  # t = 2^{2/q-1} xi
    return 0.5 * log_t + _log_stable_density(log_t, a) + math.lgamma(1.5) - torch.lgamma(1.0 + 1.0 / q)


def _s_range(q: float) -> Tuple[float, float, float, float]:
    """Left end, rough centre, scale and right end of the region holding the mass of log(xi) (untilted)."""
    a = q / 2.0
    b = 2.0 / q - 1.0  # log xi = log(2^{1-2/q}) + b (log A(V) - log G)
    # left tail: log f_a(t) ~ -(1-a) a^{a/(1-a)} t^{-a/(1-a)}; keep where this is above -2000
    log_coef = math.log1p(-a) + (a / (1.0 - a)) * math.log(a)
    log_t_lo = -((1.0 - a) / a) * (math.log(2000.0) - log_coef)
    s_lo = log_t_lo - b * math.log(2.0)
    # centre: xi = 2^{1-2/q} (A(V)/G)^b with A(V) ~ A(0+) and G ~ 1/q + 1/2
    s_mid = -b * math.log(2.0) + b * (log_coef - math.log(1.0 / q + 0.5))
    s_mid = min(max(s_mid, s_lo + 1e-3 * b), 50.0)
    return s_lo, s_mid, max(b, 1e-6), _S_MAX


# --------------------------------------------------------------------------------------------------------------------
# quadrature for the tilted laws
# --------------------------------------------------------------------------------------------------------------------
_TABLE_CACHE: dict = {}
_NUM_TABLE = 16384
_NUM_FAR = 2048  # nodes of the table of the far-left correction of log p


class _LogDensityTable:
    r"""
    :math:`\log p(s)` and :math:`\frac{d}{ds}\log p(s)` tabulated on a sinh-mapped grid in :math:`s=\log\xi`
    (cached per power), with cubic Hermite interpolation in between. Used in place of the direct evaluation when
    no gradient with respect to the power is needed. Outside the table (strongly tilted laws and posteriors), the
    density is evaluated directly.
    """

    def __init__(self, q: float, device):
        self.q = q
        s_lo, s_mid, scale, s_hi = _s_range(q)
        self.s_lo, self.s_mid, self.scale, self.s_hi = s_lo, s_mid, scale, s_hi
        self.x0 = math.asinh((s_lo - s_mid) / scale)
        x1 = math.asinh((s_hi - s_mid) / scale)
        self.hx = (x1 - self.x0) / (_NUM_TABLE - 1)
        # internal derivatives: also under torch.inference_mode(), with (cached) normal tensors
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.linspace(self.x0, x1, _NUM_TABLE, dtype=_DTYPE, device=device)
            s = (s_mid + scale * torch.sinh(x)).requires_grad_(True)
            lp = log_qexponential_mixing_density(s, torch.tensor(q, dtype=_DTYPE, device=device))
            (dlp,) = torch.autograd.grad(lp.sum(), s)
        self.s = s.detach()
        self.lp = lp.detach()
        self.dlp = dlp.detach()
        # for the grids of tilted laws (_TableGrid, _NumpyLaw)
        self.xi = torch.exp(self.s)
        self.s_xi = torch.stack([self.s, self.xi])
        self._numpy = None
        self._lists = None
        self._setup_far_left(device)

    def _setup_far_left(self, device) -> None:
        r"""
        Left of the table, :math:`\log p` is the leading term of the left tail of the positive :math:`a`-stable law
        (:math:`a=q/2`, :math:`t=2^{2/q-1}\xi`, :math:`b=a/(1-a)`, :math:`\sigma=(1-a)a^bt^{-b}`),
        :math:`f_a(t)\approx\frac{a^{1/(2(1-a))}}{\sqrt{2\pi(1-a)}}t^{-(2-a)/(2(1-a))}e^{-\sigma}` (exact for
        :math:`q=1`), plus a correction :math:`g`: tabulated (cubic Hermite, from the direct density) down to where
        :math:`\sigma=10^5`, and :math:`g\propto1/\sigma` further left (its next term is below the precision of
        :math:`\log p`). Fast, and of full relative precision where the exponent of the direct integral is huge
        (strongly tilted laws).
        """
        q, a = self.q, self.q / 2.0
        b = a / (1.0 - a)
        c0 = (1.0 - a) * a**b
        const = (0.5 / (1.0 - a)) * math.log(a) - 0.5 * math.log(2.0 * math.pi * (1.0 - a))
        const += math.lgamma(1.5) - math.lgamma(1.0 + 1.0 / q)
        self._far = (b, c0, 0.5 - (2.0 - a) / (2.0 * (1.0 - a)), const, (2.0 / q - 1.0) * math.log(2.0))
        self._s_cut = min(-(math.log(1e5) - math.log(c0)) / b - self._far[4], self.s_lo)
        n = _NUM_FAR
        with torch.inference_mode(False), torch.enable_grad():
            v = torch.linspace(self._s_cut, self.s_lo, n, dtype=_DTYPE, device=device).requires_grad_(True)
            lp = log_qexponential_mixing_density(v, torch.tensor(q, dtype=_DTYPE, device=device))
            (dlp,) = torch.autograd.grad(lp.sum(), v)
        v = v.detach()
        self._g = lp.detach() - self._leading(v)
        self._dg = dlp.detach() - self._leading_slope(v)
        self._hg = (self.s_lo - self._s_cut) / (n - 1)
        self._g_cut = float(self._g[0])

    def _leading(self, s: Tensor) -> Tensor:
        b, c0, k, const, shift = self._far
        log_t = s + shift
        return k * log_t + const - c0 * torch.exp(-b * log_t)

    def _leading_slope(self, s: Tensor) -> Tensor:
        b, c0, k, _, shift = self._far
        return k + b * c0 * torch.exp(-b * (s + shift))

    def _correction(self, s: Tensor, slope: bool = False) -> Tensor:
        r"""The correction :math:`g` (or its derivative) left of the table."""
        tail = self._g_cut * torch.exp(self._far[0] * (s - self._s_cut).clamp_max(0.0))  # g ~ 1/sigma
        if slope:
            tail = self._far[0] * tail
        if self._hg <= 0:
            return tail
        x = ((s.detach() - self._s_cut) / self._hg).clamp(0.0, _NUM_FAR - 1.0)
        j = torch.floor(x).long().clamp(0, _NUM_FAR - 2)
        t = (s - self._s_cut) / self._hg - j
        h = self._hg
        g0, g1, d0, d1 = self._g[j], self._g[j + 1], self._dg[j], self._dg[j + 1]
        if slope:
            res = (6 * t * t - 6 * t) * (g0 - g1) / h + (3 * t * t - 4 * t + 1) * d0 + (3 * t * t - 2 * t) * d1
        else:
            t2, t3 = t * t, t * t * t
            res = (2 * t3 - 3 * t2 + 1) * g0 + (t3 - 2 * t2 + t) * h * d0 + (-2 * t3 + 3 * t2) * g1 + (t3 - t2) * h * d1
        return torch.where(s.detach() >= self._s_cut, res, tail)

    def slope(self, s: Tensor) -> Tensor:
        r""":math:`\frac{d}{ds}\log p(s)` (no gradient): interpolated in the table, the far-left form left of it."""
        s = s.detach().to(_DTYPE)
        x = torch.asinh((s - self.s_mid) / self.scale)
        j = torch.floor((x - self.x0) / self.hx).long().clamp(0, _NUM_TABLE - 2)
        s0, s1 = self.s[j], self.s[j + 1]
        h = s1 - s0
        t = (s - s0) / h
        res = (
            (6 * t * t - 6 * t) * (self.lp[j] - self.lp[j + 1]) / h
            + (3 * t * t - 4 * t + 1) * self.dlp[j]
            + (3 * t * t - 2 * t) * self.dlp[j + 1]
        )
        left = s < self.s_lo
        if bool(left.any()):
            res = res.index_put((left,), self._leading_slope(s[left]) + self._correction(s[left], slope=True))
        right = s > self.s_hi
        if bool(right.any()):
            with torch.inference_mode(False), torch.enable_grad():
                v = s[right].clone().requires_grad_(True)
                lp = log_qexponential_mixing_density(v, torch.tensor(self.q, dtype=_DTYPE, device=s.device))
                (g,) = torch.autograd.grad(lp.sum(), v)
            res = res.index_put((right,), g.detach())
        return res

    def __call__(self, s: Tensor) -> Tensor:
        x = torch.asinh((s.detach() - self.s_mid) / self.scale)
        j = torch.floor((x - self.x0) / self.hx).long().clamp(0, _NUM_TABLE - 2)
        s0, s1 = self.s[j], self.s[j + 1]
        h = s1 - s0
        t = (s - s0) / h
        t2, t3 = t * t, t * t * t
        res = (
            (2 * t3 - 3 * t2 + 1) * self.lp[j]
            + (t3 - 2 * t2 + t) * h * self.dlp[j]
            + (-2 * t3 + 3 * t2) * self.lp[j + 1]
            + (t3 - t2) * h * self.dlp[j + 1]
        )
        out = (s < self.s_lo) | (s > self.s_hi)
        if bool(out.any()):
            res = res.index_put((out,), self.direct(s[out]))
        return res

    def direct(self, s: Tensor) -> Tensor:
        """:math:`\log p(s)` outside the table: the far-left form left of it, evaluated directly right of it."""
        s = s.to(_DTYPE)
        left = s < self.s_lo
        if bool(left.all()):
            return self._leading(s) + self._correction(s)
        res = log_qexponential_mixing_density(s, torch.tensor(self.q, dtype=_DTYPE, device=s.device))
        if bool(left.any()):
            res = torch.where(left, self._leading(s) + self._correction(s), res)
        return res

    def numpy(self) -> dict:
        r"""NumPy views of the nodes, :math:`\log p` and :math:`e^s`, and the interpolant in NumPy (CPU tables only)."""
        if self._numpy is None:
            s, lp, dlp = self.s.numpy(), self.lp.numpy(), self.dlp.numpy()

            def interpolate(v: np.ndarray) -> np.ndarray:
                x = np.arcsinh((v - self.s_mid) / self.scale)
                j = np.clip(np.floor((x - self.x0) / self.hx).astype(np.int64), 0, _NUM_TABLE - 2)
                h = s[j + 1] - s[j]
                t = (v - s[j]) / h
                t2, t3 = t * t, t * t * t
                res = (
                    (2 * t3 - 3 * t2 + 1) * lp[j]
                    + (t3 - 2 * t2 + t) * h * dlp[j]
                    + (-2 * t3 + 3 * t2) * lp[j + 1]
                    + (t3 - t2) * h * dlp[j + 1]
                )
                out = (v < self.s_lo) | (v > self.s_hi)
                if out.any():
                    res = np.where(out, 0.0, res)
                    res[out] = self.direct(torch.from_numpy(np.ascontiguousarray(v[out]))).numpy()
                return res

            self._numpy = {"s": s, "lp": lp, "xi": self.xi.numpy(), "interpolate": interpolate}
        return self._numpy

    def log_density_float(self, s: float) -> float:
        """:math:`\\log p(s)` at one point, with Python floats (for the scalar moves of MCMC samplers)."""
        if self._lists is None:
            self._lists = (self.s.tolist(), self.lp.tolist(), self.dlp.tolist())
        if not self.s_lo <= s <= self.s_hi:
            return float(self.direct(torch.tensor([s], dtype=_DTYPE))) if math.isfinite(s) else -math.inf
        nodes, lp, dlp = self._lists
        x = math.asinh((s - self.s_mid) / self.scale)
        j = min(max(int(math.floor((x - self.x0) / self.hx)), 0), _NUM_TABLE - 2)
        h = nodes[j + 1] - nodes[j]
        t = (s - nodes[j]) / h
        t2 = t * t
        t3 = t2 * t
        return (
            (2 * t3 - 3 * t2 + 1) * lp[j]
            + (t3 - 2 * t2 + t) * h * dlp[j]
            + (-2 * t3 + 3 * t2) * lp[j + 1]
            + (t3 - t2) * h * dlp[j + 1]
        )


def _log_density_table(q: float, device) -> _LogDensityTable:
    key = (round(q, 15), str(device))
    if key not in _TABLE_CACHE:
        if len(_TABLE_CACHE) > 16:
            _TABLE_CACHE.clear()
        with torch.inference_mode(False), torch.no_grad():  # cached: normal tensors, also under inference mode
            _TABLE_CACHE[key] = _LogDensityTable(q, device)
    return _TABLE_CACHE[key]


def _log_p(s: Tensor, q: Tensor) -> Tensor:
    """log p(s): tabulated when no gradient with respect to q is needed, evaluated directly otherwise."""
    if q.requires_grad and torch.is_grad_enabled():
        return log_qexponential_mixing_density(s, q)
    return _log_density_table(float(q), s.device)(s.to(_DTYPE))


def _pilot_grid(q: float, device) -> Tuple[Tensor, Tensor, float]:
    """A coarse sinh-mapped grid in s = log(xi) with log p(s) on it, used to locate tilted laws."""
    table = _log_density_table(q, device)
    step = _NUM_TABLE // _NUM_PILOT
    return table.s[::step], table.lp[::step], table.s_lo


def _batch_last(values: Tensor, batch_shape: torch.Size) -> Tuple[Tensor, torch.Size]:
    """Values of shape `sample_shape x batch_shape` (or broadcastable to it) -> (`batch_shape x S`, sample_shape)."""
    nb = len(batch_shape)
    full = torch.broadcast_shapes(values.shape, batch_shape)
    sample_shape = full[: len(full) - nb]
    values = values.expand(full).reshape(sample_shape.numel(), *batch_shape)
    return values.movedim(0, -1), sample_shape


def _batch_first(values: Tensor, sample_shape: torch.Size) -> Tensor:
    """Inverse of :func:`_batch_last`: `batch_shape x S` -> `sample_shape x batch_shape`."""
    return values.movedim(-1, 0).reshape(torch.Size(sample_shape) + values.shape[:-1])


_PLACEMENT_LOG_STEP = 0.005


def _placement_power(q: Tensor) -> Tensor:
    """
    The power used to place quadrature nodes. The placement only locates the bulk of the tilted density (12 widths
    around its mode), so for a learned power (one that requires a gradient) it uses tables built at q rounded to a
    relative step of 0.5% (in log q), instead of building a table at every new value of q; the integrand itself is
    evaluated at the exact q.
    """
    q_d = q.detach()
    if not q.requires_grad or float(q_d) >= 2.0:
        return q_d
    q_r = math.exp(round(math.log(float(q_d)) / _PLACEMENT_LOG_STEP) * _PLACEMENT_LOG_STEP)
    return torch.tensor(min(q_r, 2.0 - 1e-3), dtype=q_d.dtype, device=q_d.device)


class _TiltedQuadrature:
    r"""
    Quadrature nodes and weights for a batch of tilted laws :math:`F_q^{(\nu,\rho)}`.

    :ivar nodes: (... x J) nodes in :math:`s=\log\xi`
    :ivar log_integrand: (... x J) :math:`\nu s/2-\rho e^s/2+\log p(s)+\log\Delta s` (differentiable)
    :ivar log_M: (...) :math:`\log M_\nu(\rho)` (differentiable); in closed form on the boundary :math:`\rho=0`
        (:math:`+\infty` where the integral diverges, :math:`\nu\ge q+1`), where a finite window cannot tell
    """

    def __init__(self, power: Tensor, nu: Tensor, rho: Tensor):
        # all on one device (e.g. a number nu, made a CPU tensor, with rho or the power on a GPU)
        device = _common_device(rho, nu, power)
        q = power.to(_DTYPE)
        if q.device != device and q.device.type != "cpu":  # a CPU scalar works with tensors on any device
            q = q.to(device)
        nu = nu.to(device=device, dtype=_DTYPE)
        rho = rho.to(device=device, dtype=_DTYPE)
        batch_shape = torch.broadcast_shapes(nu.shape, rho.shape)
        nu_f = nu.expand(batch_shape).reshape(-1)
        rho_f = rho.expand(batch_shape).reshape(-1)
        device = nu.device

        with torch.no_grad():
            nodes, log_ds = self._place_nodes(_placement_power(q), nu_f.detach(), rho_f.detach(), device)

        log_p = _log_p(nodes, q)
        tilt = 0.5 * rho_f.unsqueeze(-1) * torch.exp(nodes.clamp_max(_S_MAX))  # nodes above _S_MAX: rho = 0 only
        log_int = 0.5 * nu_f.unsqueeze(-1) * nodes - tilt + log_p + log_ds
        self.batch_shape = batch_shape
        self._cdf = None  # set only for the shared constant quadratures (see _untilted_quadrature)
        self.nodes = nodes.reshape(*batch_shape, -1)
        self.log_ds = log_ds.reshape(*batch_shape, -1)
        self.log_integrand = log_int.reshape(*batch_shape, -1)
        # normalizer of the quadrature weights
        self._log_Z = torch.logsumexp(self.log_integrand, dim=-1)
        self.rho_zero = (rho_f.detach() == 0).reshape(batch_shape)
        self.log_M = self._log_Z
        if bool(self.rho_zero.any()):
            nu_b = nu.expand(batch_shape)
            at_zero = _log_M_at_zero(q, nu_b)
            if rho.requires_grad:
                # the right derivative in rho at rho = 0, d log M / d rho = -E[xi]/2 with E[xi] = M_{nu+2}(0) / M_nu(0)
                # (the mean of F_q^{(nu, 0)}), where it is finite (nu < q - 1); where E[xi] is infinite the derivative
                # is left 0, so that a zero residual (rho + r with r = 0 at the mode) has a zero gradient, not NaN
                e_xi = torch.exp(_log_M_at_zero(q.detach(), nu_b.detach() + 2.0) - at_zero.detach())
                ok = self.rho_zero & torch.isfinite(e_xi)
                slope = torch.where(ok, -0.5 * e_xi, torch.zeros_like(e_xi))
                rho_b = rho.expand(batch_shape)
                at_zero = at_zero + slope * (rho_b - rho_b.detach())
            self.log_M = torch.where(self.rho_zero, at_zero, self._log_Z)

    @staticmethod
    def _psi(s: Tensor, q: Tensor, nu: Tensor, rho: Tensor) -> Tensor:
        return 0.5 * nu * s - 0.5 * rho * torch.exp(s) + _log_p(s, q)

    @classmethod
    def _place_nodes(cls, q: Tensor, nu: Tensor, rho: Tensor, device) -> Tuple[Tensor, Tensor]:
        B = nu.numel()
        pilot, log_p_pilot, s_lo = _pilot_grid(float(q), device)
        P = pilot.numel()
        psi = 0.5 * nu.unsqueeze(-1) * pilot - 0.5 * rho.unsqueeze(-1) * torch.exp(pilot) + log_p_pilot  # B x P
        psi = torch.where(torch.isfinite(psi), psi, torch.full_like(psi, -math.inf))
        psi_max, j_max = psi.max(dim=-1)
        keep = psi >= (psi_max.unsqueeze(-1) - _TAIL_DROP)
        # mass at an end of the table (a strong tilt rho, or rho = 0 with nu close to q + 1): see _open_window
        open_left = keep[:, 0]
        open_right = (keep[:, -1] & (rho == 0) & ~open_left).nonzero().squeeze(-1).tolist()
        idx = torch.arange(P, device=device).expand(B, -1)
        j_lo = torch.where(keep, idx, torch.full_like(idx, P)).min(-1).values.sub(1).clamp_min(0)
        j_hi = torch.where(keep, idx, torch.full_like(idx, -1)).max(-1).values.add(1).clamp_max(P - 1)
        win_lo, win_hi = pilot[j_lo], pilot[j_hi]

        # refine the mode by safeguarded Newton steps on psi
        s0 = pilot[j_max].clone()
        curv = torch.full_like(s0, math.nan)
        for _ in range(_NEWTON_STEPS):
            # derivatives of psi by autodiff, also under torch.inference_mode() (clones are normal tensors)
            with torch.inference_mode(False), torch.enable_grad():
                s_var = s0.clone().requires_grad_(True)
                val = cls._psi(s_var, q.clone(), nu.clone(), rho.clone())
                (g,) = torch.autograd.grad(val.sum(), s_var, create_graph=True)
                (h,) = torch.autograd.grad(g.sum(), s_var)
                g, h = g.detach(), h.detach()
            step = torch.where(h < 0, -g / h, torch.zeros_like(g))
            s_new = (s0 + step).clamp(min=win_lo, max=win_hi)  # do not jump outside the window
            ok = torch.isfinite(s_new)
            s0 = torch.where(ok, s_new, s0)
            curv = torch.where((h < 0) & torch.isfinite(h), -h, curv)
        # local scale of the peak; fall back to the pilot window when the curvature is not usable
        width = torch.where(torch.isfinite(curv) & (curv > 0), curv.rsqrt(), (win_hi - win_lo) / 20.0)
        width = width.clamp(min=1e-10, max=50.0)
        win_lo = torch.minimum(win_lo, s0 - 12.0 * width)
        win_hi = torch.maximum(win_hi, s0 + 12.0 * width).clamp_max(_S_MAX)
        win_lo = torch.maximum(win_lo, torch.full_like(win_lo, s_lo))
        if bool(open_left.any()):  # all at once
            b = open_left.nonzero().squeeze(-1)
            mode, sd, lo, hi = (t.to(device) for t in _left_windows(float(q), nu[b].detach(), rho[b].detach()))
            s0[b], width[b], win_lo[b], win_hi[b] = mode, sd.clamp(1e-10, 50.0), lo, hi
        for b in open_right:
            try:
                _, mode, sd, lo, hi, _ = _open_window(float(q), float(nu[b]), float(rho[b]))
            except ValueError:  # improper (nu >= q + 1): log M = +inf in closed form at rho = 0
                continue
            s0[b], width[b], win_lo[b], win_hi[b] = mode, min(max(sd, 1e-10), 50.0), lo, hi

        # sinh-mapped nodes s = s0 + w sinh(x), x uniform (trapezoidal rule in x)
        xl = torch.asinh((win_lo - s0) / width)
        xh = torch.asinh((win_hi - s0) / width)
        u = torch.linspace(0.0, 1.0, _NUM_NODES, dtype=_DTYPE, device=device)
        xs = xl.unsqueeze(-1) + (xh - xl).unsqueeze(-1) * u
        hx = (xh - xl) / (_NUM_NODES - 1)
        nodes = s0.unsqueeze(-1) + width.unsqueeze(-1) * torch.sinh(xs)
        log_ds = torch.log(width.unsqueeze(-1) * torch.cosh(xs) * hx.unsqueeze(-1))
        log_ds[..., 0] -= math.log(2.0)
        log_ds[..., -1] -= math.log(2.0)
        return nodes, log_ds

    def log_weights(self) -> Tensor:
        """Normalized log quadrature weights of the tilted law (... x J)."""
        return self.log_integrand - self._log_Z.unsqueeze(-1)

    def expect(self, fn: Callable[[Tensor], Tensor]) -> Tensor:
        """:math:`\\mathbb E[fn(s)]` with :math:`s=\\log\\xi` under the tilted law."""
        return (torch.exp(self.log_weights()) * fn(self.nodes)).sum(-1)

    def log_expect_exp(self, log_fn: Callable[[Tensor], Tensor]) -> Tensor:
        """:math:`\\log\\mathbb E[e^{log\\_fn(s)}]` under the tilted law."""
        return torch.logsumexp(self.log_weights() + log_fn(self.nodes), dim=-1)

    def gauss_rule(self, num_nodes: int) -> Tuple[Tensor, Tensor]:
        """Gauss rule in s for the tilted law by the (orthonormal) Stieltjes procedure: (nodes, log weights)."""
        w = torch.exp(self.log_weights())  # ... x J, sums to 1
        x = self.nodes
        center = (w * x).sum(-1, keepdim=True)
        scale = torch.sqrt((w * (x - center).square()).sum(-1, keepdim=True)).clamp_min(1e-300)
        xs = (x - center) / scale
        n = min(num_nodes, x.shape[-1] - 1)
        q_prev = torch.zeros_like(xs)
        q_cur = torch.ones_like(xs)
        b_prev = torch.zeros_like(center.squeeze(-1))
        alphas, betas = [], []
        for k in range(n):
            a_k = (w * xs * q_cur.square()).sum(-1)
            r = (xs - a_k.unsqueeze(-1)) * q_cur - b_prev.unsqueeze(-1) * q_prev
            b_k = torch.sqrt((w * r.square()).sum(-1)).clamp_min(1e-150)
            alphas.append(a_k)
            if k < n - 1:
                betas.append(b_k)
            q_prev, q_cur, b_prev = q_cur, r / b_k.unsqueeze(-1), b_k
        T = torch.diag_embed(torch.stack(alphas, -1))
        if betas:
            off = torch.stack(betas, -1)
            T = T + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)
        evals, evecs = torch.linalg.eigh(T)
        nodes = center + scale * evals
        log_w = 2.0 * torch.log(evecs[..., 0, :].abs().clamp_min(1e-300))
        log_w = log_w - torch.logsumexp(log_w, dim=-1, keepdim=True)
        return nodes, log_w

    def cdf_nodes(self) -> Tensor:
        if self._cdf is not None:
            return self._cdf
        w = torch.exp(self.log_weights())
        return torch.cumsum(w, dim=-1) - 0.5 * w

    def expand(self, batch_shape: torch.Size) -> "_TiltedQuadrature":
        """The same quadrature for a law of shape `()` repeated over `batch_shape` (views, no copies)."""
        new = _TiltedQuadrature.__new__(_TiltedQuadrature)
        new.batch_shape = torch.Size(batch_shape)
        for name in ("nodes", "log_ds", "log_integrand"):
            setattr(new, name, getattr(self, name).expand(*batch_shape, -1))
        for name in ("_log_Z", "rho_zero", "log_M"):
            setattr(new, name, getattr(self, name).expand(batch_shape))
        new._cdf = None if self._cdf is None else self._cdf.expand(*batch_shape, -1)
        return new

    def icdf(self, u: Tensor) -> Tensor:
        r"""
        Inverse CDF in :math:`s=\log\xi`. `u` has shape `sample_shape x batch_shape` (or broadcasts to it). Linear
        interpolation of the quadrature CDF; differentiable in the parameters (implicit reparameterization on the
        grid). The grid is not copied for each sample: memory is linear in the number of draws.
        """
        cdf = self.cdf_nodes()  # batch x J
        values, sample_shape = _batch_last(u.to(_DTYPE), self.batch_shape)  # batch x S
        j = torch.searchsorted(cdf.detach().contiguous(), values.contiguous()).clamp(1, cdf.shape[-1] - 1)
        c0, c1 = cdf.gather(-1, j - 1), cdf.gather(-1, j)
        s0, s1 = self.nodes.gather(-1, j - 1), self.nodes.gather(-1, j)
        frac = ((values - c0) / (c1 - c0).clamp_min(1e-300)).clamp(0.0, 1.0)
        return _batch_first(s0 + frac * (s1 - s0), sample_shape)


# --------------------------------------------------------------------------------------------------------------------
# fast draws without gradients: shared untilted quadratures, inverse CDF on the table, exact draws for q = 1
# --------------------------------------------------------------------------------------------------------------------
_UNTILTED_CACHE: dict = {}


def _untilted_quadrature(q: float, device) -> _TiltedQuadrature:
    """
    The quadrature of the untilted law :math:`F_q` (batch shape `()`, constant, with its CDF at the nodes), built
    once per power and device. Its values are those of a new :class:`_TiltedQuadrature` at :math:`\\nu=\\rho=0`.
    """
    key = ("quadrature", round(q, 15), str(device))
    quad = _UNTILTED_CACHE.get(key)
    if quad is None:
        if len(_UNTILTED_CACHE) > 32:
            _UNTILTED_CACHE.clear()
        with torch.inference_mode(False), torch.no_grad():
            zero = torch.zeros((), dtype=_DTYPE, device=device)
            quad = _TiltedQuadrature(torch.tensor(q, dtype=_DTYPE, device=device), zero, zero)
            quad._cdf = quad.cdf_nodes()
        _UNTILTED_CACHE[key] = quad
    return quad


_GRID_MAX_NODES = 2048  # nodes of the table grid of one law
_GRID_MAX_NODES_BATCH = 768  # nodes per law of the table grid of a batch of laws
_GRID_NODES_PER_SD = 32.0  # nodes per standard deviation of log(xi) at the mode in the core (fewer for wide laws)
_GRID_MIN_K = 256  # nodes in the core at least
_GRID_CORE_DROP = 20.0  # the core: where the log density is within this of its maximum
_GRID_TAIL_NODES = 64  # nodes on each tail (outside the core) at most
_GRID_MIN_NODES = 24  # nodes a grid needs where the log density is within 2 of its maximum (~6 per sd)
_NARROW_NODES = 512  # nodes on the window of a law too narrow for the table


class _PiecewiseExponential:
    r"""
    A batch of laws of :math:`s` whose log density :math:`\psi` is known at nodes (`B x K`, nondecreasing; repeated
    nodes make empty cells) and is linear in between, so that the density is exponential on each cell and the CDF
    and its inverse are in closed form. The mass of a cell of width :math:`h` with :math:`\psi=a,b` at its ends is
    :math:`h` times the logarithmic mean :math:`(e^b-e^a)/(b-a)`.
    """

    def __init__(self, s: Tensor, psi: Tensor):
        self.psi_max = psi.max(-1, keepdim=True).values
        dens = torch.exp(psi - self.psi_max)
        lo, hi = dens[..., :-1], dens[..., 1:]
        d = torch.nan_to_num(psi[..., 1:] - psi[..., :-1], nan=1.0, posinf=math.inf, neginf=-math.inf)
        width = s[..., 1:] - s[..., :-1]
        mass = width * torch.where(d.abs() < 1e-6, 0.5 * (lo + hi), (hi - lo) / d)
        self.cum = torch.cumsum(mass, dim=-1)
        self.s, self.psi, self.width, self.mass, self.d = s, psi, width, mass, d

    def icdf(self, u: Tensor) -> Tensor:
        """:math:`s` at the probabilities `u` (B x S); differentiable in `u`."""
        ut = u * self.cum[..., -1:]
        c = torch.searchsorted(self.cum, ut.detach().contiguous()).clamp_max(self.cum.shape[-1] - 1)
        mass = self.mass.gather(-1, c).clamp_min(1e-300)
        f = ((ut - self.cum.gather(-1, c) + mass) / mass).clamp(0.0, 1.0)  # fraction of the cell mass below
        # on the cell, the density is proportional to exp(e x), x in (0, 1), e = -|d| <= 0, read from its higher
        # end: x = log1p(f expm1(e)) / e
        d = self.d.gather(-1, c)
        up = d > 0
        e = -d.abs()
        small = e > -1e-8
        e = torch.where(small, -torch.ones_like(e), e)
        f = torch.where(up, 1.0 - f, f)
        x = torch.where(small, f, torch.log1p(f * torch.expm1(e)) / e).clamp(0.0, 1.0)
        x = torch.where(up, 1.0 - x, x)
        return self.s.gather(-1, c) + x * self.width.gather(-1, c)


class _TableGrid(_PiecewiseExponential):
    r"""
    A batch of tilted laws :math:`F_q^{(\nu,\rho)}` on the nodes of the cached table of :math:`\log p(s)`, for
    inverse-CDF draws without placing quadrature nodes. The log density :math:`\psi(s)=\nu s/2-\rho e^s/2+\log p(s)`
    is evaluated at table nodes in the window where it is within `_TAIL_DROP` of its maximum, and interpolated
    linearly in between (:class:`_PiecewiseExponential`). In the core, where :math:`\psi` is within `_GRID_CORE_DROP`
    of its maximum, every `stride`-th node is used: about `nodes_per_sd` nodes per standard deviation at the mode (from
    the curvature of :math:`\psi` on the pilot grid), with at least `_GRID_MIN_K` nodes and at most `max_nodes` nodes
    per law in all; each tail has at most `_GRID_TAIL_NODES` nodes. `resolved` flags the laws that are wide compared
    with the table spacing: at least `_GRID_MIN_NODES` nodes where :math:`\psi` is within 2 of its maximum (about 6
    nodes per standard deviation). The narrower laws (:math:`\nu` of the order of :math:`10^4` to :math:`10^5` or
    more, where the standard deviation of :math:`\log\xi` is about :math:`\sqrt{2/\nu}`) are refined by
    :func:`_narrow_laws`.
    :class:`_NumpyLaw` builds the same grid for one law on the CPU with less overhead.

    :param q: The power, :math:`0<q<2`.
    :param nu: (B) tilts :math:`\nu` (double, no gradient).
    :param rho: (B) tilts :math:`\rho` (double, no gradient).
    :param max_nodes: The most nodes per law.
    :param nodes_per_sd: The target number of nodes per standard deviation in the core (`inf`: every table node of the
        window, whatever `max_nodes`).
    """

    def __init__(
        self,
        q: float,
        nu: Tensor,
        rho: Tensor,
        max_nodes: int = _GRID_MAX_NODES_BATCH,
        nodes_per_sd: float = _GRID_NODES_PER_SD,
    ):
        table = _log_density_table(q, nu.device)
        N, P = _NUM_TABLE, _NUM_PILOT
        step = N // P
        device = nu.device
        coef = torch.stack([0.5 * nu, -0.5 * rho], dim=-1)  # B x 2
        # the window and the core from the pilot grid (as in _TiltedQuadrature._place_nodes), widened by one step
        psi = torch.addmm(table.lp[::step], coef, table.s_xi[:, ::step])  # B x P
        j = psi.argmax(-1)
        jc = j.clamp(1, P - 2).unsqueeze(-1) + torch.arange(-1, 2, device=device)  # B x 3
        pm, p0, pp = psi.gather(-1, jc).unbind(-1)
        sm, s0, sp = table.s[jc * step].unbind(-1)
        top = torch.maximum(torch.maximum(pm, p0), pp).unsqueeze(-1)
        ends = []
        for drop in (_TAIL_DROP, _GRID_CORE_DROP):
            keep = (psi >= top - drop).to(torch.int8)
            if drop == _TAIL_DROP:  # mass at an end of the table: see _open_law
                self.open_left = keep[..., 0] > 0
                self.open = self.open_left | (keep[..., -1] > 0)
            first, last = keep.argmax(-1), (P - 1) - keep.flip(-1).argmax(-1)
            ends += [
                (first - 1).clamp_min(0) * step,
                torch.where(last >= P - 2, torch.full_like(last, N - 1), (last + 1) * step),
            ]
        lo, hi, c_lo, c_hi = ends
        # the stride on the core: about nodes_per_sd nodes per standard deviation at the mode, with between
        # _GRID_MIN_K and max_nodes - 2 _GRID_TAIL_NODES nodes; the tails: _GRID_TAIL_NODES nodes at most
        n = c_hi - c_lo
        k_core = max_nodes - 2 * _GRID_TAIL_NODES
        stride = torch.div(n + (k_core - 2), k_core - 1, rounding_mode="floor").clamp_min(1)
        curv = 2.0 * ((pp - p0) / (sp - s0) - (p0 - pm) / (s0 - sm)) / (sp - sm)
        sd = torch.where(curv < 0, (-curv).clamp_min(1e-300).rsqrt(), torch.zeros_like(curv))
        jt = j * step
        by_sd = torch.floor(sd / (nodes_per_sd * (table.s[jt + 1] - table.s[jt]))).long()
        stride = torch.maximum(stride, torch.minimum(by_sd, torch.div(n, _GRID_MIN_K - 1, rounding_mode="floor")))
        every = math.isinf(nodes_per_sd)
        if every:
            stride = torch.ones_like(stride)
        blocks = []
        for a, b, st in ((lo, c_lo, None), (c_lo, c_hi, stride), (c_hi, hi, None)):
            m = b - a
            if st is None:  # a tail
                st = (
                    stride
                    if every
                    else torch.div(m + (_GRID_TAIL_NODES - 2), _GRID_TAIL_NODES - 1, rounding_mode="floor")
                )
                st = torch.maximum(st, stride)
            K = int(torch.div(m + st - 1, st, rounding_mode="floor").max()) + 1
            blocks.append(
                torch.minimum(a.unsqueeze(-1) + st.unsqueeze(-1) * torch.arange(K, device=device), b.unsqueeze(-1))
            )
        ix = torch.cat(blocks, dim=-1)  # nondecreasing: the repeated nodes make empty cells
        s = table.s[ix]
        psi = torch.addcmul(table.lp[ix] + coef[:, :1] * s, coef[:, 1:], table.xi[ix])
        super().__init__(s, psi)
        self.resolved = ((psi >= self.psi_max - 2.0).sum(-1) >= _GRID_MIN_NODES) | self.open


def _tilted_log_density(q: float, nu: float, rho: float, s: Tensor) -> Tensor:
    r""":math:`\psi(s)=\nu s/2-\rho e^s/2+\log p(s)` (no gradient), also outside the table."""
    tilt = 0.5 * nu * s
    if rho != 0.0:
        tilt = tilt - 0.5 * rho * torch.exp(s)
    return tilt + _log_density_table(q, s.device)(s)


def _tilted_derivatives(q: float, nu: Tensor, rho: Tensor, s: Tensor) -> Tuple[Tensor, Tensor]:
    r"""
    :math:`\psi'(s)` and :math:`\psi''(s)` of :func:`_tilted_log_density` (by autodiff of the direct density) for
    laws with tilts `nu`, `rho` at points `s` (vectors of one size) in the range of the table (far left of it the
    second derivative of the direct density loses all precision).
    """
    with torch.inference_mode(False), torch.enable_grad():
        v = s.clone().requires_grad_(True)
        nu_c, rho_c = nu.clone(), rho.clone()
        psi = 0.5 * nu_c * v - 0.5 * rho_c * torch.exp(v.clamp_max(_S_MAX)) + log_qexponential_mixing_density(v, q)
        (g,) = torch.autograd.grad(psi.sum(), v, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), v)
    return g.detach(), h.detach()


def _left_windows(q: float, nu: Tensor, rho: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    r"""
    The windows of tilted laws :math:`F_q^{(\nu,\rho)}` (vectors `nu`, `rho`) whose mass reaches beyond the left end
    of the table of :math:`\log p` (a strong tilt :math:`\rho`, as for the posterior of badly scaled data), where
    :math:`\log p` is evaluated directly. All laws at once: the mode, where :math:`\psi'` changes sign, is bracketed
    by doubling steps from the end of the table and found by bisection; the scale of the peak is where :math:`\psi`
    has dropped by about 1/2 (from a quadratic fit), and the window is extended from the mode by doubling steps until
    :math:`\psi` has dropped by `_TAIL_DROP`, using :math:`\log p` and its slope beyond the table (no second
    derivatives: see :func:`_tilted_derivatives`).

    :return: the modes, the scales (standard deviations for a Gaussian peak), and the windows' ends (on the CPU, in
        double precision)
    """
    nu, rho = nu.to(_DTYPE).cpu(), rho.to(_DTYPE).cpu()
    table = _log_density_table(q, torch.device("cpu"))

    def psi(v: Tensor) -> Tensor:
        out = 0.5 * nu * v - 0.5 * rho * torch.exp(v.clamp_max(_S_MAX)) + table(v)
        return torch.where(torch.isnan(out), torch.full_like(out, -math.inf), out)

    def slope(v: Tensor) -> Tensor:
        return 0.5 * nu - 0.5 * rho * torch.exp(v.clamp_max(_S_MAX)) + table.slope(v)

    # bracket the mode: psi' > 0 at lo, psi' <= 0 at hi
    end = torch.full_like(nu, float(table.s[0]))
    left = slope(end) <= 0  # the mode is left of the end of the table
    lo, hi = torch.where(left, end - 1.0, end), torch.where(left, end, end + 1.0)
    width = torch.ones_like(nu)
    for _ in range(60):
        move_lo, move_hi = left & ~(slope(lo) > 0), ~left & (slope(hi) > 0)
        if not bool((move_lo | move_hi).any()):
            break
        width = torch.where(move_lo | move_hi, 2.0 * width, width)
        hi, lo = torch.where(move_lo, lo, hi), torch.where(move_hi, hi, lo)
        lo, hi = torch.where(move_lo, lo - width, lo), torch.where(move_hi, hi + width, hi)
    else:
        raise RuntimeError(f"The modes of tilted mixing laws with power {q} were not found.")
    for _ in range(200):  # bisection
        mid = 0.5 * (lo + hi)
        active = (mid > lo) & (mid < hi)
        if not bool(active.any()):
            break
        up = slope(mid) > 0
        lo, hi = torch.where(active & up, mid, lo), torch.where(active & ~up, mid, hi)
    mode = 0.5 * (lo + hi)
    top = psi(mode)
    # the scale: the first width (doubling from a tiny one) where psi drops by 1/2, refined by a quadratic fit
    width = 1e-9 * (1.0 + mode.abs())
    for _ in range(80):
        drop = top - 0.5 * (psi(mode - width) + psi(mode + width))
        small = drop < 0.5
        if not bool(small.any()):
            break
        width = torch.where(small, 2.0 * width, width)
    sd = torch.where(torch.isfinite(drop), width / (2.0 * drop).clamp_min(1e-300).sqrt(), width).clamp_max(width)
    ends = []
    for sign in (-1.0, 1.0):
        width = sd.clone()
        for _ in range(80):
            wide = psi(mode + sign * width) >= top - _TAIL_DROP
            if not bool(wide.any()):
                break
            width = torch.where(wide, 2.0 * width, width)
        else:
            raise RuntimeError(f"Tilted mixing laws with power {q} spread too far to grid.")
        ends.append(mode + sign * width)
    if bool((ends[1] > float(table.s[-1])).any()):
        raise RuntimeError(f"Tilted mixing laws with power {q} spread too far to grid.")
    return mode, sd, ends[0], ends[1]


def _open_window(q: float, nu: float, rho: float) -> Tuple[bool, float, float, float, float, float]:
    r"""
    The window of one tilted law :math:`F_q^{(\nu,\rho)}` whose mass reaches an end of the table of :math:`\log p` (a
    strong tilt :math:`\rho`, as for the posterior of badly scaled data, or :math:`\rho=0` with :math:`\nu` close to
    :math:`q+1`):

    * beyond the left end: see :func:`_left_windows`;
    * beyond the right end, where :math:`\log p` is linear in :math:`s` (and :math:`\rho e^s` is negligible, or the
      mass would not reach it), the density is exponential: the window ends where :math:`\psi` has dropped by
      `_TAIL_DROP` along that tail. If :math:`\psi` does not decrease there, the law is improper (`ValueError`).

    :return: whether the mass is beyond the left end (otherwise the right end), the mode, the standard deviation at
        the mode (from the curvature), the window, and (right end) the slope of the exponential tail
    """
    table = _log_density_table(q, torch.device("cpu"))
    S = table.s
    full = _tilted_log_density(q, nu, rho, S)
    full = torch.where(torch.isnan(full), torch.full_like(full, -math.inf), full)
    j = int(full.argmax())
    top = float(full[j])
    if float(full[0]) >= top - _TAIL_DROP:  # mass beyond the left end
        out = _left_windows(q, torch.tensor([nu], dtype=_DTYPE), torch.tensor([rho], dtype=_DTYPE))
        mode, sd, lo, hi = (float(t) for t in out)
        return True, mode, sd, lo, hi, math.nan
    # open on the right only: the table window and an exponential tail
    slope = float(table.dlp[-1]) + 0.5 * nu - 0.5 * rho * math.exp(float(S[-1]))
    if not slope < 0:
        raise ValueError(
            f"The tilted mixing law with power {q}, nu={nu}, rho={rho} is improper (its density does not decay in "
            "log(xi))."
        )
    keep = (full >= top - _TAIL_DROP).nonzero().squeeze(-1)
    one = lambda x: torch.tensor([x], dtype=_DTYPE)  # noqa: E731
    h = float(_tilted_derivatives(q, one(nu), one(rho), S[j : j + 1])[1])
    sd = (-h) ** -0.5 if h < 0 else 1.0
    return False, float(S[j]), sd, float(S[max(int(keep[0]) - 1, 0)]), float(S[-1]) + _TAIL_DROP / -slope, slope


def _left_laws(q: float, nu: Tensor, rho: Tensor, device) -> Tuple[Tensor, Tensor]:
    r"""
    Nodes (`_GRID_MAX_NODES` equally spaced on the windows of :func:`_left_windows`) and log densities of tilted laws
    whose mass is beyond the left end of the table, for :class:`_PiecewiseExponential` (`B x _GRID_MAX_NODES`).
    """
    _, _, lo, hi = _left_windows(q, nu, rho)
    u = torch.linspace(0.0, 1.0, _GRID_MAX_NODES, dtype=_DTYPE)
    s = lo.unsqueeze(-1) + (hi - lo).unsqueeze(-1) * u
    nu, rho = nu.to(_DTYPE).cpu().unsqueeze(-1), rho.to(_DTYPE).cpu().unsqueeze(-1)
    psi = 0.5 * nu * s - 0.5 * rho * torch.exp(s) + _log_density_table(q, torch.device("cpu"))(s)
    return s.to(device), psi.to(device)


def _open_law(q: float, nu: float, rho: float, device) -> Tuple[Tensor, Tensor]:
    r"""
    Nodes and log density of one tilted law :math:`F_q^{(\nu,\rho)}` whose mass reaches an end of the table of
    :math:`\log p` (see :func:`_open_window`), for :class:`_PiecewiseExponential`: `_GRID_MAX_NODES` equally spaced
    nodes on the window beyond the left end (:func:`_left_laws`); beyond the right end, the table nodes of the window
    and one more node at its end, where the exponential tail has dropped by `_TAIL_DROP`.
    """
    left, _, _, lo, hi, _ = _open_window(q, nu, rho)
    if left:
        s, p = _left_laws(q, torch.tensor([nu], dtype=_DTYPE), torch.tensor([rho], dtype=_DTYPE), device)
        return s[0], p[0]
    table = _log_density_table(q, torch.device("cpu"))
    s = torch.cat([table.s[table.s >= lo], torch.tensor([hi], dtype=_DTYPE)])
    p = _tilted_log_density(q, nu, rho, s[:-1])
    p = torch.cat([p, p[-1:] - _TAIL_DROP])
    return s.to(device), p.to(device)


def _posterior_nodes(
    log_density: Callable[[Tensor], Tensor],
    q: float,
    num_nodes: int,
    drop: float,
    dtype: torch.dtype = _DTYPE,
    device=None,
    chunk: int = 2048,
) -> Tuple[Tensor, Tensor]:
    r"""
    Equally spaced nodes in :math:`s=\log\xi` on the window where `log_density` (:math:`\log p(s)` of the power `q`
    plus a log-likelihood, vectorized in :math:`s`) is within `drop` of its maximum, and its values there. The window
    is found on the table nodes of :math:`\log p` and, where the likelihood puts the mass beyond the left end of the
    table (badly scaled data), extended by doubling steps; it is narrowed until at least `_GRID_MIN_NODES` nodes are
    within 2 of the maximum.
    """
    table = _log_density_table(q, device)

    def f(v: Tensor) -> Tensor:
        out = log_density(v.to(dtype))
        return torch.where(torch.isnan(out), torch.full_like(out, -math.inf), out)

    s = table.s.to(dtype)
    vals = torch.cat([f(s[i : i + chunk]) for i in range(0, s.numel(), chunk)])
    top = float(vals.max())
    if not math.isfinite(top):
        raise ValueError("The log density of the mixing variable is not finite anywhere on its grid.")
    keep = (vals >= top - drop).nonzero().squeeze(-1)
    lo, hi = float(s[max(int(keep[0]) - 1, 0)]), float(s[min(int(keep[-1]) + 1, s.numel() - 1)])
    if int(keep[0]) == 0:  # mass beyond the left end of the table
        a, width = float(s[0]), 1.0
        for _ in range(60):
            seg = torch.linspace(a - width, a, 65, dtype=_DTYPE, device=device)
            v = f(seg)
            top = max(top, float(v.max()))
            a -= width
            if float(v[0]) < top - drop and float(v[0]) <= float(v[1]):
                break
            width *= 2.0
        else:
            raise RuntimeError("The posterior of the mixing variable spreads too far to grid.")
        lo = a
    for _ in range(12):
        nodes = torch.linspace(lo, hi, num_nodes, dtype=dtype, device=device)
        vals = f(nodes)
        top_n = vals.max()
        if int((vals >= top_n - 2.0).sum()) >= _GRID_MIN_NODES:
            break
        keep = (vals >= top_n - drop).nonzero().squeeze(-1)
        lo, hi = float(nodes[max(int(keep[0]) - 1, 0)]), float(nodes[min(int(keep[-1]) + 1, num_nodes - 1)])
    return nodes, vals


def _narrow_laws(q: float, grid: _TableGrid, nu: Tensor, rho: Tensor) -> _PiecewiseExponential:
    """
    The laws of `grid` that it does not resolve (`nu`, `rho`: their tilts): `_NARROW_NODES` equally spaced nodes on
    the window where the log density is within `_TAIL_DROP` of its maximum (from the grid nodes, widened by one cell on
    each side), with :math:`\\log p` interpolated from the table between its nodes.
    """
    bad = ~grid.resolved
    s, psi = grid.s[bad], grid.psi[bad]
    K = s.shape[-1]
    keep = (psi >= grid.psi_max[bad] - _TAIL_DROP).to(torch.int8)
    first = (keep.argmax(-1, keepdim=True) - 1).clamp_min(0)
    last = ((K - 1) - keep.flip(-1).argmax(-1, keepdim=True) + 1).clamp_max(K - 1)
    lo, hi = s.gather(-1, first), s.gather(-1, last)
    nodes = lo + (hi - lo) * torch.linspace(0.0, 1.0, _NARROW_NODES, dtype=_DTYPE, device=s.device)
    psi = 0.5 * nu.unsqueeze(-1) * nodes - 0.5 * rho.unsqueeze(-1) * torch.exp(nodes)
    return _PiecewiseExponential(nodes, psi + _log_density_table(q, s.device)(nodes))


class _NumpyLaw:
    r"""
    One tilted law :math:`F_q^{(\nu,\rho)}` on the table nodes, in NumPy on the CPU: the grid of :class:`_TableGrid`
    (with `max_nodes` nodes at most) and, for a narrow law, the refined window of :func:`_narrow_laws`, with a
    fraction of the overhead per call of small tensor operations (a new tilt and one draw take about 0.1 ms).

    :param q: The power, :math:`0<q<2`.
    :param nu: The tilt :math:`\nu`.
    :param rho: The tilt :math:`\rho\ge0`.
    :param max_nodes: The most nodes.
    :param nodes_per_sd: The target number of nodes per standard deviation in the core (`inf`: every table node of the
        window, whatever `max_nodes`).
    """

    def __init__(
        self,
        q: float,
        nu: float,
        rho: float,
        max_nodes: int = _GRID_MAX_NODES,
        nodes_per_sd: float = _GRID_NODES_PER_SD,
    ):
        tab = _log_density_table(q, torch.device("cpu")).numpy()
        S, LP, XI = tab["s"], tab["lp"], tab["xi"]
        N, P = _NUM_TABLE, _NUM_PILOT
        step = N // P
        hn, hr = 0.5 * nu, 0.5 * rho
        with np.errstate(over="ignore"):
            psi = LP[::step] + hn * S[::step] - hr * XI[::step]
        j = int(psi.argmax())
        jc = min(max(j, 1), P - 2)
        pm, p0, pp = psi[jc - 1], psi[jc], psi[jc + 1]
        top = max(pm, p0, pp)
        if psi[0] >= top - _TAIL_DROP or psi[-1] >= top - _TAIL_DROP:  # mass at an end of the table
            with torch.inference_mode(False), torch.no_grad():
                s, psi = _open_law(q, nu, rho, torch.device("cpu"))
            self._build(s.numpy(), psi.numpy())
            return
        ends = []
        for drop in (_TAIL_DROP, _GRID_CORE_DROP):
            keep = np.flatnonzero(psi >= top - drop)
            ends += [max(int(keep[0]) - 1, 0) * step, N - 1 if keep[-1] >= P - 2 else (int(keep[-1]) + 1) * step]
        lo, hi, c_lo, c_hi = ends
        n = c_hi - c_lo
        k_core = max_nodes - 2 * _GRID_TAIL_NODES
        stride = max(1, -(-n // (k_core - 1)))
        sm, s0, sp = S[(jc - 1) * step], S[jc * step], S[(jc + 1) * step]
        curv = 2.0 * ((pp - p0) / (sp - s0) - (p0 - pm) / (s0 - sm)) / (sp - sm)
        if curv < 0:
            by_sd = math.floor((-curv) ** -0.5 / (nodes_per_sd * (S[j * step + 1] - S[j * step])))
            stride = max(stride, min(by_sd, n // (_GRID_MIN_K - 1)))
        if math.isinf(nodes_per_sd):
            stride = st_lo = st_hi = 1
        else:
            st_lo = max(-(-(c_lo - lo) // (_GRID_TAIL_NODES - 1)), stride)
            st_hi = max(-(-(hi - c_hi) // (_GRID_TAIL_NODES - 1)), stride)
        window = np.concatenate(
            [np.arange(lo, c_lo, st_lo), np.arange(c_lo, c_hi, stride), np.arange(c_hi, hi, st_hi), [hi]]
        )
        s = S[window]
        psi = LP[window] + hn * s - hr * XI[window]
        self._build(s, psi)
        if np.count_nonzero(psi >= self.psi_max - 2.0) < _GRID_MIN_NODES:  # a narrow law: refine its window
            keep = np.flatnonzero(psi >= self.psi_max - _TAIL_DROP)
            a, b = s[max(int(keep[0]) - 1, 0)], s[min(int(keep[-1]) + 1, s.shape[0] - 1)]
            s = np.linspace(a, b, _NARROW_NODES)
            self._build(s, hn * s - hr * np.exp(s) + tab["interpolate"](s))

    def _build(self, s: np.ndarray, psi: np.ndarray) -> None:
        self.psi_max = psi.max()
        dens = np.exp(psi - self.psi_max)
        d = psi[1:] - psi[:-1]
        if not np.isfinite(d).all():  # cells with a log density of -inf at an end have no mass
            d = np.nan_to_num(d, nan=1.0, posinf=np.inf, neginf=-np.inf)
        small = np.abs(d) < 1e-6
        width = s[1:] - s[:-1]
        mass = width * np.where(small, 0.5 * (dens[1:] + dens[:-1]), (dens[1:] - dens[:-1]) / np.where(small, 1.0, d))
        self.cum = np.cumsum(mass)
        self.s, self.width, self.mass, self.d = s, width, mass, d

    def icdf(self, u: np.ndarray) -> np.ndarray:
        """:math:`s=\\log\\xi` at the probabilities `u` (as :meth:`_PiecewiseExponential.icdf`)."""
        if u.size == 1:
            return np.array([self._icdf_float(float(u[0]))])
        ut = u * self.cum[-1]
        c = np.minimum(np.searchsorted(self.cum, ut), self.cum.shape[0] - 1)
        mass = np.maximum(self.mass[c], 1e-300)
        f = np.clip((ut - self.cum[c] + mass) / mass, 0.0, 1.0)
        d = self.d[c]
        up = d > 0
        e = -np.abs(d)
        small = e > -1e-8
        e = np.where(small, -1.0, e)
        f = np.where(up, 1.0 - f, f)
        x = np.clip(np.where(small, f, np.log1p(f * np.expm1(e)) / e), 0.0, 1.0)
        return self.s[c] + np.where(up, 1.0 - x, x) * self.width[c]

    def _icdf_float(self, u: float) -> float:
        """:meth:`icdf` at one probability, with Python floats."""
        ut = u * float(self.cum[-1])
        c = min(int(np.searchsorted(self.cum, ut)), self.cum.shape[0] - 1)
        mass = max(float(self.mass[c]), 1e-300)
        f = min(max((ut - float(self.cum[c]) + mass) / mass, 0.0), 1.0)
        d = float(self.d[c])
        e = -abs(d)
        if d > 0:
            f = 1.0 - f
        y = f * math.expm1(e)
        x = f if e > -1e-8 else 1.0 if y <= -1.0 else min(max(math.log1p(y) / e, 0.0), 1.0)
        return float(self.s[c]) + (1.0 - x if d > 0 else x) * float(self.width[c])


def _untilted_grid(q: float, device, use_numpy: bool) -> Union[_TableGrid, _NumpyLaw]:
    """
    The grid of the untilted law :math:`F_q` on every table node of its window (the most accurate), built once per
    power and device: a :class:`_NumpyLaw` (CPU) or a :class:`_TableGrid` of one law.
    """
    key = ("numpy" if use_numpy else "grid", round(q, 15), str(device))
    grid = _UNTILTED_CACHE.get(key)
    if grid is None:
        if len(_UNTILTED_CACHE) > 32:
            _UNTILTED_CACHE.clear()
        if use_numpy:
            grid = _NumpyLaw(q, 0.0, 0.0, max_nodes=_NUM_TABLE, nodes_per_sd=math.inf)
        else:
            with torch.inference_mode(False), torch.no_grad():
                zero = torch.zeros(1, dtype=_DTYPE, device=device)
                grid = _TableGrid(q, zero, zero, max_nodes=_NUM_TABLE, nodes_per_sd=math.inf)
        _UNTILTED_CACHE[key] = grid
    return grid


_WHITE_NOISE_RANGE = 8.5  # the table of the white-noise map covers |w| <= this
_WHITE_NOISE_NODES = 2**17 + 1


class _WhiteNoiseMap:
    r"""
    The white-noise map :math:`w\mapsto s=\log F_q^{-1}(\Phi(w))` of the untilted law on a uniform grid of
    `_WHITE_NOISE_NODES` nodes in :math:`|w|\le8.5` (spacing :math:`1.3\times10^{-4}`), built once per power and
    device from the grid inverse CDF and interpolated linearly (errors in :math:`s` of the order of :math:`10^{-8}`),
    for white-noise samplers: one table lookup per draw. Below the grid, the inverse CDF is evaluated directly; above
    it (:math:`\Phi(w)` rounds to 1 above :math:`w\approx8.2` anyway), the last node is used.
    """

    def __init__(self, q: float, device):
        self.law = _untilted_grid(q, torch.device("cpu"), True)
        w = torch.linspace(-_WHITE_NOISE_RANGE, _WHITE_NOISE_RANGE, _WHITE_NOISE_NODES, dtype=_DTYPE)
        self.w = w.numpy()
        self.s = self.law.icdf(torch.special.ndtr(w).numpy())
        self.h = 2.0 * _WHITE_NOISE_RANGE / (_WHITE_NOISE_NODES - 1)
        self.s_t = torch.from_numpy(self.s).to(device)

    def _below(self, w: np.ndarray) -> np.ndarray:
        return self.law.icdf(torch.special.ndtr(torch.from_numpy(np.ascontiguousarray(w))).numpy())

    def numpy(self, w: np.ndarray) -> np.ndarray:
        """:math:`s` at `w` (a NumPy array)."""
        s = np.interp(w, self.w, self.s)
        low = w < -_WHITE_NOISE_RANGE
        if low.any():
            s[low] = self._below(w[low])
        return s

    def __call__(self, w: Tensor) -> Tensor:
        """:math:`s` at `w` (a tensor, on the device of the table; double precision)."""
        x = ((w.to(_DTYPE) + _WHITE_NOISE_RANGE) / self.h).clamp(0.0, _WHITE_NOISE_NODES - 1.0)
        j = x.floor().long().clamp_max(_WHITE_NOISE_NODES - 2)
        s = torch.lerp(self.s_t[j], self.s_t[j + 1], x - j)
        low = w < -_WHITE_NOISE_RANGE
        if bool(low.any()):
            below = torch.from_numpy(self._below(w[low].detach().cpu().to(_DTYPE).numpy())).to(s.device)
            s = s.index_put((low,), below)
        return s


def _white_noise_map(q: float, device) -> _WhiteNoiseMap:
    """The white-noise map of the untilted law (:class:`_WhiteNoiseMap`), cached per power and device."""
    key = ("white noise", round(q, 15), str(device))
    table = _UNTILTED_CACHE.get(key)
    if table is None:
        if len(_UNTILTED_CACHE) > 32:
            _UNTILTED_CACHE.clear()
        with torch.inference_mode(False), torch.no_grad():  # cached: normal tensors, also under inference mode
            table = _UNTILTED_CACHE[key] = _WhiteNoiseMap(q, device)
    return table


def _grid_log_icdf(
    q: float,
    nu: Union[Tensor, float],
    rho: Union[Tensor, float],
    value: Tensor,
    batch_shape: torch.Size,
    tilted: bool = True,
) -> Tensor:
    r"""
    :math:`\log\xi` at the probabilities `value` (`sample_shape x batch_shape`, or broadcastable to it) for the laws
    :math:`F_q^{(\nu,\rho)}` (tilts of shape `batch_shape`, or numbers), on the table grids (:class:`_NumpyLaw` for
    one law on the CPU, :class:`_TableGrid` otherwise). No gradient with respect to :math:`q,\nu,\rho`;
    differentiable in `value` (by the tensor version).
    """
    device = value.device
    u = value.to(_DTYPE)
    full = torch.broadcast_shapes(u.shape, batch_shape)
    use_numpy = device.type == "cpu" and not (u.requires_grad and torch.is_grad_enabled())
    if not tilted or batch_shape.numel() == 1:
        if use_numpy:
            law = _untilted_grid(q, device, True) if not tilted else _NumpyLaw(q, float(nu), float(rho))
            return torch.from_numpy(law.icdf(u.detach().expand(full).reshape(-1).numpy())).reshape(full)
        if not tilted:
            return _untilted_grid(q, device, False).icdf(u.expand(full).reshape(1, -1)).reshape(full)
    with torch.no_grad():
        nu_f = torch.as_tensor(nu, dtype=_DTYPE, device=device).detach().expand(batch_shape).reshape(-1)
        rho_f = torch.as_tensor(rho, dtype=_DTYPE, device=device).detach().expand(batch_shape).reshape(-1)
        grid = _TableGrid(q, nu_f, rho_f)
    values, sample_shape = _batch_last(u, batch_shape)  # batch_shape x S
    flat = values.reshape(nu_f.numel(), -1)
    s = grid.icdf(flat)
    if not bool(grid.resolved.all()):
        bad = (~grid.resolved).nonzero().squeeze(-1)
        with torch.no_grad():
            narrow = _narrow_laws(q, grid, nu_f[bad], rho_f[bad])
        s = s.index_put((bad,), narrow.icdf(flat[bad]))
    if bool(grid.open_left.any()):  # all at once
        b = grid.open_left.nonzero().squeeze(-1)
        with torch.no_grad():
            nodes, psi = _left_laws(q, nu_f[b], rho_f[b], device)
        s = s.index_put((b,), _PiecewiseExponential(nodes, psi).icdf(flat[b]))
    if bool((grid.open & ~grid.open_left).any()):
        for b in (grid.open & ~grid.open_left).nonzero().squeeze(-1).tolist():
            with torch.no_grad():
                nodes, psi = _open_law(q, float(nu_f[b]), float(rho_f[b]), device)
            row = _PiecewiseExponential(nodes.unsqueeze(0), psi.unsqueeze(0)).icdf(flat[b : b + 1])
            s = s.index_put((torch.tensor([b], device=device),), row)
    return _batch_first(s.reshape(values.shape), sample_shape)


# exact draws for q = 1: generalized inverse Gaussian laws
_GIG_CANDIDATES = 4  # candidates drawn at once for each variate (the acceptance rate is above 1/3)


def _gig_hat(lam, omega, lib):
    r"""
    The hat of the rejection sampler of Devroye (2014, Statistics and Computing 24, 239-246) for
    :math:`Y\sim\mathrm{GIG}(\lambda,\omega)`, with density proportional to :math:`y^{\lambda-1}e^{-\omega(y+1/y)/2}`,
    :math:`\lambda\ge0`, :math:`\omega>0`: the log-concave law of :math:`X=\log Y-\operatorname{asinh}(\lambda/\omega)`
    has the log density :math:`\psi(x)=-\alpha(\cosh x-1)-\lambda(e^x-x-1)`, :math:`\alpha=\sqrt{\omega^2+\lambda^2}
    -\lambda`, up to a constant; the hat is 1 on :math:`(-s',t')` and has exponential tails tangent to :math:`\psi` at
    :math:`t` and :math:`-s`, which gives a rejection rate bounded uniformly in :math:`(\lambda,\omega)`. `lib` is
    :mod:`math` (floats) or :mod:`torch` (tensors).

    :return: :math:`\alpha,t,s,\eta=-\psi(t),\zeta=-\psi'(t),\theta=-\psi(-s),\xi=\psi'(-s),p=1/\xi,r=1/\zeta,t',s'`
    """
    alpha = omega * omega / (lib.sqrt(omega * omega + lam * lam) + lam)  # sqrt(omega^2 + lam^2) - lam, stably

    def psi(x):
        return -alpha * (lib.cosh(x) - 1.0) - lam * (lib.expm1(x) - x)

    def dpsi(x):
        return -alpha * lib.sinh(x) - lam * lib.expm1(x)

    if lib is math:
        right, left = -psi(1.0), -psi(-1.0)
        t = (
            math.sqrt(2.0 / (alpha + lam))
            if right > 2.0
            else math.log(4.0 / (alpha + 2.0 * lam)) if right < 0.5 else 1.0
        )
        if left > 2.0:
            s = math.sqrt(4.0 / (alpha * math.cosh(1.0) + lam))
        elif left < 0.5:
            s_small = math.log1p(alpha + math.sqrt(1.0 + 2.0 * alpha)) - math.log(alpha)
            s = min(1.0 / lam, s_small) if lam > 0 else s_small
        else:
            s = 1.0
    else:
        one = torch.ones_like(lam)
        right, left = -psi(one), -psi(-one)
        t = torch.where(
            right > 2.0,
            torch.sqrt(2.0 / (alpha + lam)),
            torch.where(right < 0.5, torch.log(4.0 / (alpha + 2.0 * lam)), one),
        )
        s_small = torch.log1p(alpha + torch.sqrt(1.0 + 2.0 * alpha)) - torch.log(alpha)  # log(1+1/a+sqrt(1/a^2+2/a))
        s = torch.where(
            left > 2.0,
            torch.sqrt(4.0 / (alpha * math.cosh(1.0) + lam)),
            torch.where(left < 0.5, torch.minimum(1.0 / lam, s_small), one),
        )
    eta, zeta, theta, xi = -psi(t), -dpsi(t), -psi(-s), dpsi(-s)
    p, r = 1.0 / xi, 1.0 / zeta
    return alpha, t, s, eta, zeta, theta, xi, p, r, t - r * eta, s - p * theta


def _log_gig(lam: Tensor, omega: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
    r""":math:`\log Y`, :math:`Y\sim\mathrm{GIG}(\lambda,\omega)` (flat tensors of one size; see :func:`_gig_hat`)."""
    alpha, t, s, eta, zeta, theta, xi, p, r, t_end, s_end = _gig_hat(lam, omega, torch)
    q = t_end + s_end
    params = torch.stack([alpha, lam, t, s, eta, zeta, theta, xi, p, r, t_end, s_end, q, p + q + r], dim=-1)
    out = torch.empty_like(lam)
    pending = torch.arange(lam.numel(), device=lam.device)
    while pending.numel() > 0:
        al, la, t, s, eta, zeta, theta, xi, p, r, t_end, s_end, q, total = params[pending].unsqueeze(-2).unbind(-1)
        U, V, W = torch.rand(
            3, pending.numel(), _GIG_CANDIDATES, dtype=lam.dtype, device=lam.device, generator=generator
        )
        U = U * total
        log_V = torch.log(V)
        X = torch.where(U < q, -s_end + q * V, torch.where(U < q + r, t_end - r * log_V, -s_end + p * log_V))
        log_hat = torch.where(
            X > t_end, -eta - zeta * (X - t), torch.where(X < -s_end, -theta + xi * (X + s), torch.zeros_like(X))
        )
        psi = -al * (torch.cosh(X) - 1.0) - la * (torch.expm1(X) - X)
        accept = (torch.log(W) + log_hat <= psi) & torch.isfinite(X)
        done = accept.any(-1)
        first = accept.to(torch.int8).argmax(-1)
        out[pending[done]] = X[done, first[done]]
        pending = pending[~done]
    return out + torch.asinh(lam / omega)


def _log_gig_float(lam: float, omega: float, size: int, generator: Optional[torch.Generator] = None) -> List[float]:
    """:func:`_log_gig` for `size` draws of one law with Python floats (less overhead for a few draws)."""
    alpha, t, s, eta, zeta, theta, xi, p, r, t_end, s_end = _gig_hat(lam, omega, math)
    q = t_end + s_end
    total = p + q + r
    shift = math.asinh(lam / omega)
    out: List[float] = []
    while len(out) < size:
        device = generator.device if generator is not None else None
        for U, V, W in torch.rand(size - len(out) + 2, 3, dtype=_DTYPE, device=device, generator=generator).tolist():
            if V <= 0.0 or W <= 0.0:
                continue
            U *= total
            X = -s_end + q * V if U < q else t_end - r * math.log(V) if U < q + r else -s_end + p * math.log(V)
            if abs(X) > 700.0:
                continue
            log_hat = -eta - zeta * (X - t) if X > t_end else -theta + xi * (X + s) if X < -s_end else 0.0
            if math.log(W) + log_hat <= -alpha * (math.cosh(X) - 1.0) - lam * (math.expm1(X) - X):
                out.append(X + shift)
                if len(out) == size:
                    break
    return out


def _log_xi_q1(
    nu: Union[Tensor, Number],
    rho: Union[Tensor, Number],
    shape: torch.Size,
    batch_shape: torch.Size,
    generator: Optional[torch.Generator],
    device,
) -> Tensor:
    r"""
    Exact draws of :math:`\log\xi` for :math:`\xi\sim F_1^{(\nu,\rho)}` (tilts of shape `batch_shape`, draws of
    shape `shape`). Under :math:`F_1`, :math:`1/\xi` is exponential with mean 8, so
    :math:`\xi\sim\mathrm{GIG}(\nu/2-1,\rho,1/4)` (density proportional to
    :math:`\xi^{\nu/2-2}e^{-(\rho\xi+1/(4\xi))/2}`):
    :math:`\xi=Y/(2\sqrt\rho)` with :math:`Y\sim\mathrm{GIG}(\nu/2-1,\sqrt\rho/2)`, drawn as
    :math:`1/\mathrm{GIG}(1-\nu/2,\sqrt\rho/2)` for :math:`\nu<2`. For :math:`\rho=0`,
    :math:`1/\xi=8G` with :math:`G\sim\Gamma(1-\nu/2)` (a proper law for :math:`\nu<2`).
    """
    if batch_shape.numel() == 1 and shape.numel() <= 8 and torch.device(device).type == "cpu":
        nu_v, rho_v = float(nu), float(rho)
        if rho_v > 0:  # a few draws of one law, with Python floats
            lam = 0.5 * nu_v - 1.0
            try:
                log_y = _log_gig_float(abs(lam), 0.5 * math.sqrt(rho_v), shape.numel(), generator)
            except (OverflowError, ValueError, ZeroDivisionError):
                pass
            else:
                shift, sign = -math.log(2.0) - 0.5 * math.log(rho_v), 1.0 if lam >= 0 else -1.0
                return torch.tensor([sign * v + shift for v in log_y], dtype=_DTYPE).reshape(shape)
    nu = torch.as_tensor(nu, dtype=_DTYPE, device=device).expand(shape).reshape(-1)
    rho = torch.as_tensor(rho, dtype=_DTYPE, device=device).expand(shape).reshape(-1)
    lam = 0.5 * nu - 1.0
    pos = rho > 0
    out = torch.empty_like(nu)
    if bool(pos.any()):
        la, rh = lam[pos], rho[pos]
        log_y = _log_gig(la.abs(), 0.5 * torch.sqrt(rh), generator)
        out[pos] = torch.where(la >= 0, log_y, -log_y) - math.log(2.0) - 0.5 * torch.log(rh)
    if not bool(pos.all()):
        shape_g = -lam[~pos]
        small = shape_g < 1.0
        if bool(small.any()):  # log G = log G' + log(U) / a with G' ~ Gamma(a + 1): no underflow of G for small a
            g = torch._standard_gamma(shape_g + small.to(_DTYPE), generator=generator)
            u = torch.rand(shape_g.shape, dtype=_DTYPE, device=shape_g.device, generator=generator)
            log_g = torch.log(g) + torch.where(small, torch.log(u) / shape_g, torch.zeros_like(u))
        else:
            log_g = torch.log(torch._standard_gamma(shape_g, generator=generator))
        out[~pos] = -math.log(8.0) - log_g
    return out.reshape(shape)


def _draw_log_xi(q: float, nu: float, rho: float, generator: Optional[torch.Generator] = None) -> float:
    r"""
    One draw of :math:`\log\xi`, :math:`\xi\sim F_q^{(\nu,\rho)}`, :math:`0<q<2`, as a float (for Gibbs samplers): exact
    for :math:`q=1` (generalized inverse Gaussian), on the table grid otherwise (:class:`_NumpyLaw`). The uniform
    variates come from `generator` (on its device).
    """
    device = generator.device if generator is not None else None
    if q == 1.0 and rho > 0:
        lam = 0.5 * nu - 1.0
        try:
            (log_y,) = _log_gig_float(abs(lam), 0.5 * math.sqrt(rho), 1, generator)
        except (OverflowError, ValueError, ZeroDivisionError):
            pass
        else:
            return (log_y if lam >= 0 else -log_y) - math.log(2.0) - 0.5 * math.log(rho)
    u = float(torch.rand((), dtype=_DTYPE, device=device, generator=generator))
    return _NumpyLaw(q, nu, rho)._icdf_float(u)


# --------------------------------------------------------------------------------------------------------------------
# exact samplers of the untilted law (tilted Kanter representation; gamma/beta products for rational q/2)
# --------------------------------------------------------------------------------------------------------------------
_PRODUCT_MAX_DENOMINATOR = 64


def _rational_index(q: float) -> Optional[Tuple[int, int]]:
    """(m, n) with q / 2 = m / n in lowest terms, n <= 64, if q / 2 is such a fraction (to rounding), else None."""
    a = Fraction(q / 2.0).limit_denominator(_PRODUCT_MAX_DENOMINATOR)
    m, n = a.numerator, a.denominator
    if m <= 0 or m >= n or abs(m / n - q / 2.0) > 1e-12:
        return None
    return m, n


def _gamma(shape_param: float, n: int, device, generator=None) -> Tensor:
    if shape_param == 1.0:
        return torch.empty(n, dtype=_DTYPE, device=device).exponential_(generator=generator)
    return torch._standard_gamma(torch.full((n,), shape_param, dtype=_DTYPE, device=device), generator=generator)


def _log_inv_xi_product(q: float, m: int, n: int, size: int, device, generator=None) -> Tensor:
    r"""
    :math:`\log\xi^{-1}` for :math:`q/2=m/n` (lowest terms) from the gamma/beta product of the module docstring:
    :math:`\mathbb E[\xi^{-s}]=\mathbb E[W^{s/m}]2^{(2/q-1)s}` with the Mellin transform of
    :math:`W=T^{-m}` a ratio of :math:`n-1` and :math:`m-1` gamma functions (Gauss's multiplication formula),
    each pair of which is the Mellin transform of a beta variable.
    """
    log_w = torch.full((size,), n * math.log(n) - m * math.log(m), dtype=_DTYPE, device=device)
    for j in range(1, m):  # B_j ~ Beta(c, d - c) = G_c / (G_c + G_{d-c})
        c, d = j / n + 0.5 / m, j / m + 0.5 / m
        g1, g2 = _gamma(c, size, device, generator), _gamma(d - c, size, device, generator)
        log_w = log_w + torch.log(g1) - torch.log(g1 + g2)
    for k in range(m, n):
        log_w = log_w + torch.log(_gamma(k / n + 0.5 / m, size, device, generator))
    return (2.0 / q - 1.0) * math.log(2.0) + log_w / m


def _log_inv_xi_kanter(q: float, size: int, device, generator=None) -> Tensor:
    r"""
    :math:`\log\xi^{-1}` by the tilted Kanter representation (Algorithm 1 of the consistent Q-EP paper):
    :math:`V\propto A(v)^{-c}` on :math:`(0,\pi)` by rejection, :math:`G\sim\Gamma(1/q+1/2,1)`,
    :math:`\xi=2^{1-2/q}(A(V)/G)^{(2-q)/q}`.
    """
    a, c = q / 2.0, 1.0 / q - 0.5
    a_t = torch.tensor(a, dtype=_DTYPE, device=device)
    log_A0 = (a / (1.0 - a)) * math.log(a) + math.log(1.0 - a)
    out = []
    got = 0
    while got < size:
        m = int(2.2 * (size - got)) + 16
        v = torch.rand(m, dtype=_DTYPE, device=device, generator=generator) * math.pi
        w = torch.rand(m, dtype=_DTYPE, device=device, generator=generator)
        logA = _log_kanter_A(v, a_t)
        keep = torch.log(w) <= c * (log_A0 - logA)
        out.append(logA[keep])
        got += int(keep.sum())
    logA = torch.cat(out)[:size]
    g = _gamma(1.0 / q + 0.5, size, device, generator)
    return -((1.0 - 2.0 / q) * math.log(2.0) + (2.0 - q) / q * (logA - torch.log(g)))


# rational indices q/2 = m/n for which the product is faster than rejection (q = 1, 2/3, 1/2)
_FAST_PRODUCT = {(1, 2), (1, 3), (1, 4)}


def _tilt_shape(nu: Union[Tensor, Number], rho: Union[Tensor, Number]) -> torch.Size:
    return torch.broadcast_shapes(*[x.shape for x in (nu, rho) if isinstance(x, Tensor)])


def _nonzero(x: Union[Tensor, Number]) -> bool:
    return bool((x.detach() != 0).any()) if isinstance(x, Tensor) else x != 0


def _check_tilts(q: float, nu: Union[Tensor, Number], rho: Union[Tensor, Number]) -> None:
    r"""
    Tilts of a proper law :math:`F_q^{(\nu,\rho)}`, :math:`0<q<2`: finite, :math:`\rho\ge0`, and :math:`\nu<q+1` where
    :math:`\rho=0` (elementwise).
    """
    nu_t = torch.as_tensor(nu, dtype=_DTYPE).detach()
    rho_t = torch.as_tensor(rho, dtype=_DTYPE, device=nu_t.device).detach()
    nu_t, rho_t = torch.broadcast_tensors(nu_t, rho_t)
    if not bool((torch.isfinite(nu_t) & torch.isfinite(rho_t)).all()):
        raise ValueError("The tilts nu and rho of a mixing law must be finite.")
    if bool((rho_t < 0).any()):
        bad = rho_t[rho_t < 0].flatten()[:3].tolist()
        raise ValueError(f"The tilt rho of a mixing law must be nonnegative (got {bad}).")
    improper = (rho_t == 0) & (nu_t >= q + 1.0)
    if bool(improper.any()):
        raise ValueError(
            "The tilted mixing law F_q^(nu, rho) with rho = 0 is improper for nu >= q + 1 "
            f"(power={q:.4g}, nu={nu_t[improper].flatten()[:3].tolist()}): M_nu(0) = E[xi^(nu/2)] diverges."
        )


def sample_qexponential_mixing(
    power: Union[Tensor, Number],
    sample_shape: torch.Size = torch.Size(),
    method: str = "auto",
    generator: Optional[torch.Generator] = None,
    device=None,
    nu: Union[Tensor, Number] = 0.0,
    rho: Union[Tensor, Number] = 0.0,
) -> Tensor:
    r"""
    Draws of :math:`\xi\sim F_q^{(\nu,\rho)}` in double precision, without gradients: by default of the untilted
    law :math:`F_q`, exactly. The draws have the shape `sample_shape x batch_shape`, with `batch_shape` the broadcast
    shape of `nu` and `rho`.

    :param power: The power :math:`q\in(0,2]`.
    :param sample_shape: Shape of the draws (for each tilt).
    :param method: For the untilted law: `'kanter'` (rejection, any :math:`q`), `'product'` (gamma/beta product
        without rejection, for a rational :math:`q/2=m/n` with :math:`n\le 64`; see the module docstring) or
        `'auto'` (default): the product where it is faster (:math:`q=1,2/3,1/2`), the Kanter sampler otherwise.
        For tilted laws: `'auto'` (default): `'exact'` for :math:`q=1`, `'grid'` otherwise; `'exact'`: exact draws,
        for :math:`q=1` only, where :math:`\xi` is generalized inverse Gaussian (drawn by the rejection sampler of
        Devroye, 2014); `'grid'`: :func:`qexponential_mixing_icdf` at uniform variates. `'exact'` and `'grid'` apply
        to the untilted law too.
    :param generator: Optional random number generator.
    :param device: Device of the draws (default: that of `nu`, `rho` or `power`, if a tensor, else the CPU).
    :param nu: The tilt :math:`\nu` (Default: 0).
    :param rho: The tilt :math:`\rho\ge0` (Default: 0).
    """
    q_t = _as_power(power)
    _check_power(q_t)
    if device is None:
        device = _common_device(nu, rho, q_t)  # as QExponentialMixing: the first tensor not on the CPU
    nu, rho = (x.to(device) if isinstance(x, Tensor) else x for x in (nu, rho))
    batch_shape = _tilt_shape(nu, rho)
    if _is_two(q_t):
        return torch.ones(torch.Size(sample_shape) + batch_shape, dtype=_DTYPE, device=device)
    _check_tilts(float(q_t), nu, rho)
    tilted = _nonzero(nu) or _nonzero(rho)
    return _sample_mixing(float(q_t), nu, rho, sample_shape, batch_shape, tilted, method, generator, device)


def _sample_mixing(
    q: float,
    nu: Union[Tensor, Number],
    rho: Union[Tensor, Number],
    sample_shape: torch.Size,
    batch_shape: torch.Size,
    tilted: bool,
    method: str,
    generator: Optional[torch.Generator],
    device,
) -> Tensor:
    """:func:`sample_qexponential_mixing` for 0 < q < 2, with the shape and the tilt already known."""
    if method not in ("auto", "kanter", "product", "exact", "grid"):
        raise ValueError(f"Unknown sampler {method!r}: use 'auto', 'kanter', 'product', 'exact' or 'grid'.")
    shape = torch.Size(sample_shape) + batch_shape
    if not tilted and method != "grid":
        return _sample_untilted_exact(q, shape, "auto" if method == "exact" else method, generator, device)
    if method in ("kanter", "product"):
        raise ValueError(f"The {method!r} sampler draws the untilted law only: use method='auto', 'exact' or 'grid'.")
    if method == "exact" or (method == "auto" and q == 1.0):
        if q != 1.0:
            raise ValueError(f"Exact draws of a tilted mixing law exist only for q = 1 (got q = {q}): use 'grid'.")
        return torch.exp(_log_xi_q1(nu, rho, shape, batch_shape, generator, device))
    u = torch.rand(shape, dtype=_DTYPE, device=device, generator=generator)
    return torch.exp(_grid_log_icdf(q, nu, rho, u, batch_shape, tilted))


def _sample_untilted_exact(q: float, shape: torch.Size, method: str, generator, device) -> Tensor:
    """Exact draws of xi ~ F_q, 0 < q < 2, by the Kanter or the product sampler (see sample_qexponential_mixing)."""
    if method not in ("auto", "kanter", "product"):
        raise ValueError(f"Unknown sampler {method!r}: use 'auto', 'kanter' or 'product'.")
    index = _rational_index(q) if method != "kanter" else None
    if method == "product" and index is None:
        raise ValueError(f"The product sampler needs a rational q / 2 = m / n with n <= 64 (got q = {q}).")
    size = shape.numel()
    if index is not None and (method == "product" or index in _FAST_PRODUCT):
        log_inv_xi = _log_inv_xi_product(q, *index, size, device, generator)
    else:
        log_inv_xi = _log_inv_xi_kanter(q, size, device, generator)
    return torch.exp(-log_inv_xi).reshape(shape)


def _sample_untilted(power: Tensor, shape: torch.Size, device, generator=None) -> Tensor:
    """Exact draws of xi ~ F_q, 0 < q < 2 (:func:`sample_qexponential_mixing` with `method="auto"`)."""
    return _sample_untilted_exact(float(power.detach()), torch.Size(shape), "auto", generator, device)


def qexponential_mixing_icdf(
    power: Union[Tensor, Number],
    value: Tensor,
    nu: Union[Tensor, Number] = 0.0,
    rho: Union[Tensor, Number] = 0.0,
) -> Tensor:
    r"""
    The inverse CDF of :math:`F_q^{(\nu,\rho)}` (in double precision) on the cached table of the log density of
    :math:`\log\xi` (:math:`2^{14}` nodes): the log density is linear between the nodes it uses, so the CDF and its
    inverse are in closed form (the `'grid'` method of :meth:`QExponentialMixing.icdf`). No quadrature nodes are
    placed, so a new tilt costs a fraction of a millisecond; laws too narrow for the table (:math:`\nu` of the order of
    :math:`10^4` to :math:`10^5` or more) are refined on their own window. For the untilted law the grid is built once
    per power, which makes the white-noise map :math:`\xi=F_q^{-1}(\Phi(w))` cheap. The CDF errors are about
    :math:`10^{-6}` to :math:`10^{-5}`. No gradient with respect to :math:`q,\nu,\rho`; differentiable in `value`.

    :param power: The power :math:`q\in(0,2]`.
    :param value: Probabilities, of shape `sample_shape x batch_shape` (or broadcastable to it), with `batch_shape`
        the broadcast shape of `nu` and `rho`.
    :param nu: The tilt :math:`\nu` (Default: 0).
    :param rho: The tilt :math:`\rho\ge0` (Default: 0).
    """
    q_t = _as_power(power)
    _check_power(q_t)
    batch_shape = _tilt_shape(nu, rho)
    if not bool(((value >= 0) & (value <= 1)).all()):
        raise ValueError("The probabilities of the inverse CDF must be in [0, 1].")
    if _is_two(q_t):
        return torch.ones(torch.broadcast_shapes(value.shape, batch_shape), dtype=_DTYPE, device=value.device)
    _check_tilts(float(q_t), nu, rho)
    tilted = _nonzero(nu) or _nonzero(rho)
    return torch.exp(_grid_log_icdf(float(q_t), nu, rho, value, batch_shape, tilted))


# --------------------------------------------------------------------------------------------------------------------
# the distribution
# --------------------------------------------------------------------------------------------------------------------
def _as_tensor(x: Union[Tensor, Number], device=None) -> Tensor:
    x = x if isinstance(x, Tensor) else torch.tensor(float(x), dtype=_DTYPE)
    return x if device is None else x.to(device)


def _common_device(*args) -> torch.device:
    """The device for a computation with `args` (tensors or numbers): that of the first tensor not on the CPU."""
    return next((x.device for x in args if isinstance(x, Tensor) and x.device.type != "cpu"), torch.device("cpu"))


def _result_dtype(*args) -> torch.dtype:
    dtypes = [x.dtype for x in args if isinstance(x, Tensor) and x.is_floating_point()]
    if not dtypes:
        return torch.get_default_dtype()
    out = dtypes[0]
    for d in dtypes[1:]:
        out = torch.promote_types(out, d)
    return out


class QExponentialMixing(Distribution):
    r"""
    The mixing law :math:`F_q^{(\nu,\rho)}` of the precision :math:`\xi` of a consistent q-exponential distribution,

    .. math::

        F_q^{(\nu,\rho)}(d\xi) = \frac{\xi^{\nu/2} e^{-\rho\xi/2}}{M_\nu(\rho)} F_q(d\xi), \qquad
        M_\nu(\rho) = \mathbb E_{F_q}\left[\xi^{\nu/2}e^{-\rho\xi/2}\right].

    :math:`(\nu,\rho)=(0,0)` (the default) is the mixing law :math:`F_q` itself, for which
    :math:`z/\sqrt{\xi}` has exactly the q-exponential density :math:`\pi_q(u)\propto e^{-|u|^q/2}`.
    A tilt arises from conditioning: given :math:`d` observed coordinates with Mahalanobis distance :math:`r`,
    the posterior of :math:`\xi` is :math:`F_q^{(\nu+d,\rho+r)}`. :math:`M_\nu(\rho)` is finite if
    :math:`\rho>0`, or if :math:`\rho=0` and :math:`\nu<q+1`. For :math:`q=2`, :math:`\xi\equiv1`.

    :param power: The power :math:`q\in(0,2]` (scalar).
    :param nu: Tilt :math:`\nu` (Default: 0).
    :param rho: Tilt :math:`\rho\ge 0` (Default: 0).
    """

    arg_constraints = {"nu": constraints.real, "rho": constraints.greater_than_eq(0.0)}
    support = constraints.positive
    has_rsample = True

    def __init__(
        self,
        power: Union[Tensor, Number],
        nu: Union[Tensor, Number] = 0.0,
        rho: Union[Tensor, Number] = 0.0,
        validate_args: Optional[bool] = None,
    ):
        power = _as_power(power)
        _check_power(power)
        self._dtype = _result_dtype(power, nu, rho)
        self.power = power
        device = _common_device(nu, rho, power)  # numbers and CPU tilts go to the device of the other arguments
        nu, rho = broadcast_all(_as_tensor(nu, device), _as_tensor(rho, device))
        self.nu, self.rho = nu, rho
        super().__init__(batch_shape=self.nu.shape, validate_args=validate_args)
        self._quad = None
        self._tilted = None
        if self._validate_args and not _is_two(power):
            improper = (rho.detach() == 0) & (nu.detach() >= float(power.detach()) + 1.0)
            if bool(improper.any()):
                raise ValueError(
                    "The tilted mixing law F_q^(nu, rho) with rho = 0 is improper for nu >= q + 1 "
                    f"(power={float(power):.4g}, nu={nu.detach()[improper].flatten()[:3].tolist()}): "
                    "M_nu(0) = E[xi^(nu/2)] diverges."
                )

    # ---------------------------------------------------------------- helpers
    @property
    def is_degenerate(self) -> bool:
        """True if :math:`q=2`, in which case :math:`\\xi\\equiv 1`."""
        return _is_two(self.power)

    @property
    def is_tilted(self) -> bool:
        if self._tilted is None:
            self._tilted = bool((self.nu.detach() != 0).any() or (self.rho.detach() != 0).any())
        return self._tilted

    @property
    def _constant_untilted(self) -> bool:
        r"""
        Untilted law whose tilt needs no gradient, so the closed forms of the untilted law apply. A tilt
        :math:`\nu=\rho=0` that requires a gradient goes through the boundary-aware tilted computation, which gives
        the derivatives at :math:`\nu=\rho=0` (e.g. :math:`\partial_\rho\log M_0(0)=-\mathbb E[\xi]/2`).
        """
        if self.is_tilted:
            return False
        return not (torch.is_grad_enabled() and (self.nu.requires_grad or self.rho.requires_grad))

    @property
    def _shared_untilted(self) -> bool:
        """Untilted law with no parameter that requires a gradient: its quadrature is shared (built once per power)."""
        return not (self.power.requires_grad or self.nu.requires_grad or self.rho.requires_grad or self.is_tilted)

    @property
    def quadrature(self) -> _TiltedQuadrature:
        if self._quad is None:
            if self.is_degenerate:
                raise RuntimeError("No quadrature for q = 2 (point mass at 1).")
            if self._shared_untilted:
                self._quad = _untilted_quadrature(float(self.power), self.nu.device).expand(self.batch_shape)
            else:
                self._quad = _TiltedQuadrature(self.power, self.nu, self.rho)
        return self._quad

    def _out(self, x: Tensor, dtype: Optional[torch.dtype] = None) -> Tensor:
        # on the device of the law (closed forms in the power give CPU tensors for a number power)
        return x.to(device=self.nu.device, dtype=self._dtype if dtype is None else dtype)

    def _on_device(self, value: Union[Tensor, Number]) -> Tensor:
        """Values given to a method (quantiles, probabilities, uniforms, powers k), on the device of the law."""
        if isinstance(value, Tensor):
            return value.to(self.nu.device)
        return torch.as_tensor(value, dtype=_DTYPE, device=self.nu.device)

    def _full(self, value: float) -> Tensor:
        return torch.full(self.batch_shape, value, dtype=self._dtype, device=self.nu.device)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(QExponentialMixing, _instance)
        batch_shape = torch.Size(batch_shape)
        new.power = self.power
        new._dtype = self._dtype
        new.nu = self.nu.expand(batch_shape)
        new.rho = self.rho.expand(batch_shape)
        new._quad = None
        new._tilted = self._tilted
        super(QExponentialMixing, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    # ---------------------------------------------------------------- normalizer and moments
    def log_normalizer(self) -> Tensor:
        r""":math:`\log M_\nu(\rho)` (differentiable in :math:`q,\nu,\rho`)."""
        if self.is_degenerate:
            return self._out(-0.5 * self.rho)
        if self._constant_untilted:
            return self._full(0.0)
        return self._out(self.quadrature.log_M)

    def expect_power(self, k: Union[Tensor, Number]) -> Tensor:
        r""":math:`\mathbb E[\xi^k]=M_{\nu+2k}(\rho)/M_\nu(\rho)` (infinite if the moment does not exist)."""
        if self.is_degenerate:
            return self._full(1.0)
        if self._constant_untilted and (not isinstance(k, Tensor) or k.numel() == 1):
            k_val = float(k)
            if k_val < (float(self.power) + 1.0) / 2.0:
                return self._out(qexponential_inverse_moment(self.power, -k_val).expand(self.batch_shape))
            return self._full(math.inf)
        quad = self.quadrature
        if not isinstance(k, Tensor) or k.numel() == 1:
            k_val = float(k)
            res = quad.log_expect_exp(lambda s: k_val * s).exp()
            if bool(quad.rho_zero.any()):  # E[xi^k] = M_{nu+2k}(0) / M_nu(0), infinite for nu + 2k >= q + 1
                q, nu = self.power.to(_DTYPE), self.nu.to(_DTYPE).expand(self.batch_shape)
                exact = _exp_or_inf(_log_M_at_zero(q, nu + 2.0 * k_val) - quad.log_M)
                res = torch.where(quad.rho_zero, exact, res)
            return self._out(res)
        k = self._on_device(k)
        return self._out(torch.exp(log_M(self.power, self.nu + 2.0 * k, self.rho) - quad.log_M))

    @property
    def mean(self) -> Tensor:
        r""":math:`\mathbb E[\xi]` (infinite for the untilted law when :math:`q\le 1`)."""
        return self.expect_power(1.0)

    @property
    def variance(self) -> Tensor:
        return self.expect_power(2.0) - self.mean.pow(2)

    @property
    def mean_inverse(self) -> Tensor:
        r""":math:`\mathbb E[\xi^{-1}]`: the ratio of the covariance to the scale matrix of the induced q-exponential."""
        return self.expect_power(-1.0)

    @property
    def mean_log(self) -> Tensor:
        r""":math:`\mathbb E[\log\xi]`."""
        if self.is_degenerate:
            return self._full(0.0)
        quad = self.quadrature
        res = quad.expect(lambda s: s)
        if bool(quad.rho_zero.any()):
            exact = _mean_log_at_zero(self.power, self.nu.expand(self.batch_shape))
            res = torch.where(quad.rho_zero, exact, res)
        return self._out(res)

    def entropy(self) -> Tensor:
        if self.is_degenerate:
            return self._full(-math.inf)
        quad = self.quadrature
        q = self.power.to(_DTYPE)
        nu = self.nu.to(_DTYPE).unsqueeze(-1)
        rho = self.rho.to(_DTYPE).unsqueeze(-1)
        s = quad.nodes
        # nodes above _S_MAX only where rho = 0 (as in the normalizer): no 0 * inf
        log_dens = _log_p(s, q) - s + 0.5 * nu * s - 0.5 * rho * torch.exp(s.clamp_max(_S_MAX))
        log_dens = log_dens - quad.log_M.unsqueeze(-1)
        weights = torch.exp(quad.log_weights())
        # nodes of zero weight may have a log density of -inf (q = 1 at the far left): leave them out
        log_dens = torch.where(weights > 0, log_dens, torch.zeros_like(log_dens))
        return self._out(-(weights * log_dens).sum(-1))

    def gauss_rule(self, num_nodes: int = 16, dtype: Optional[torch.dtype] = None) -> Tuple[Tensor, Tensor]:
        r"""
        A `num_nodes`-point Gauss rule for the law of :math:`\log\xi` (exact for polynomials in :math:`\log\xi` of degree
        :math:`2n-1` up to the accuracy of the underlying quadrature), obtained by the Stieltjes procedure.
        Differentiable in :math:`q,\nu,\rho`.

        :param dtype: The precision of the rule (default: that of the law). It is computed in double precision and
            rounded once to it.
        :return: nodes :math:`\xi_k` and log weights, both of shape `batch_shape x num_nodes`
            (a single node at 1 for :math:`q=2`).
        """
        dtype = self._dtype if dtype is None else dtype
        if self.is_degenerate:
            return (
                torch.ones(*self.batch_shape, 1, dtype=dtype, device=self.nu.device),
                torch.zeros(*self.batch_shape, 1, dtype=dtype, device=self.nu.device),
            )
        quad = self.quadrature
        s_nodes, log_w = quad.gauss_rule(num_nodes)
        return self._out(torch.exp(s_nodes), dtype), self._out(log_w, dtype)

    # ---------------------------------------------------------------- density, cdf
    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        value = self._on_device(value)
        if self.is_degenerate:
            return self._out(torch.where(value == 1, 0.0, -math.inf))
        s = torch.log(value.to(_DTYPE))
        res = (
            _log_p(s, self.power.to(_DTYPE))
            - s
            + 0.5 * self.nu.to(_DTYPE) * s
            - 0.5 * self.rho.to(_DTYPE) * torch.exp(s)
            - self.log_normalizer().to(_DTYPE)
        )
        return self._out(res)

    def cdf(self, value: Tensor) -> Tensor:
        value = self._on_device(value)
        if self.is_degenerate:
            return self._out((value >= 1).to(_DTYPE))
        quad = self.quadrature
        cdf, nodes = quad.cdf_nodes(), quad.nodes  # batch x J
        # linear interpolation of the CDF between nodes (memory linear in the number of values)
        s, sample_shape = _batch_last(torch.log(value.to(_DTYPE)), self.batch_shape)  # batch x S
        J = nodes.shape[-1]
        j = torch.searchsorted(nodes.detach().contiguous(), s.detach().contiguous()).clamp(1, J - 1)
        s0, s1 = nodes.gather(-1, j - 1), nodes.gather(-1, j)
        c0, c1 = cdf.gather(-1, j - 1), cdf.gather(-1, j)
        frac = ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        res = c0 + frac * (c1 - c0)
        res = torch.where(s < nodes[..., :1], 0.0, res)
        res = torch.where(s > nodes[..., -1:], 1.0, res)
        return self._out(_batch_first(res, sample_shape))

    def icdf(self, value: Tensor, method: str = "quadrature") -> Tensor:
        r"""
        The inverse CDF of :math:`\xi`.

        :param value: Probabilities, of shape `sample_shape x batch_shape` (or broadcastable to it).
        :param method: `'quadrature'` (default): linear interpolation of the CDF of the adaptive quadrature,
            differentiable in `value` and in :math:`q,\nu,\rho`. For the untilted law with constant parameters the
            quadrature is built once per power and shared, so a new object costs no more than a reused one.
            `'grid'`: the inverse of a piecewise exponential CDF on the nodes of the cached table of the log density
            of :math:`\log\xi` (:math:`2^{14}` nodes), which places no quadrature nodes and so is faster for a new
            tilt; no gradient with respect to :math:`q,\nu,\rho`, but differentiable in `value`. Laws too narrow for
            the table (:math:`\nu` of the order of :math:`10^4` or more) use the adaptive quadrature.
        """
        if method not in ("quadrature", "grid"):
            raise ValueError(f"Unknown method {method!r}: use 'quadrature' or 'grid'.")
        value = self._on_device(value)
        if self.is_degenerate:
            return self._out(torch.ones_like(value, dtype=_DTYPE))
        if method == "grid":
            log_xi = _grid_log_icdf(float(self.power), self.nu, self.rho, value, self.batch_shape, self.is_tilted)
            return self._out(torch.exp(log_xi))
        if self._shared_untilted:
            full = torch.broadcast_shapes(value.shape, self.batch_shape)
            quad = _untilted_quadrature(float(self.power), self.nu.device)
            return self._out(torch.exp(quad.icdf(value.expand(full))))
        return self._out(torch.exp(self.quadrature.icdf(value)))

    # ---------------------------------------------------------------- sampling
    def rsample(self, sample_shape: torch.Size = torch.Size(), base_samples: Optional[Tensor] = None) -> Tensor:
        r"""
        Reparameterized samples of :math:`\xi`, drawn by inverting the quadrature CDF at uniform variates
        (`base_samples`, if given, are those uniforms, of shape `sample_shape x batch_shape`). The gradients with
        respect to :math:`q,\nu,\rho` are the implicit reparameterization gradients on the quadrature grid.
        If no gradient is needed and the law is untilted, the exact sampler is used instead.
        """
        shape = self._extended_shape(sample_shape)
        if self.is_degenerate:
            return torch.ones(shape, dtype=self._dtype, device=self.nu.device)
        needs_grad = torch.is_grad_enabled() and (
            self.power.requires_grad or self.nu.requires_grad or self.rho.requires_grad
        )
        if base_samples is None and not needs_grad and not self.is_tilted:
            return self._out(_sample_untilted(self.power, shape, self.nu.device))
        if base_samples is None:
            base_samples = torch.rand(shape, dtype=_DTYPE, device=self.nu.device)
        return self._out(torch.exp(self.quadrature.icdf(self._on_device(base_samples))))

    def sample(
        self,
        sample_shape: torch.Size = torch.Size(),
        method: str = "auto",
        generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        r"""
        Draws of :math:`\xi`, without gradients.

        :param sample_shape: Shape of the draws (before `batch_shape`).
        :param method: `'auto'` (default): exact draws where they exist, else `'grid'`. Exact draws exist for the
            untilted law (:func:`sample_qexponential_mixing`) and, for :math:`q=1`, for every tilt (:math:`\xi` is
            then generalized inverse Gaussian). `'grid'`: :meth:`icdf` with `method='grid'` at uniform variates (a
            fraction of a millisecond for a new tilt). `'exact'`: exact draws (an error where there are none).
            `'quadrature'`: the draws of :meth:`rsample` under `torch.no_grad()` (the inverse CDF of the adaptive
            quadrature, and exact draws for the untilted law).
        :param generator: Optional random number generator.
        """
        if method not in ("auto", "grid", "exact", "quadrature"):
            raise ValueError(f"Unknown method {method!r}: use 'auto', 'grid', 'exact' or 'quadrature'.")
        device = self.nu.device
        with torch.no_grad():
            if self.is_degenerate:
                return torch.ones(self._extended_shape(sample_shape), dtype=self._dtype, device=device)
            if method != "quadrature":
                q, nu, rho = float(self.power), self.nu, self.rho
                tilted = self.is_tilted
                return self._out(
                    _sample_mixing(q, nu, rho, sample_shape, self.batch_shape, tilted, method, generator, device)
                )
            if generator is None:
                return self.rsample(sample_shape)
            shape = self._extended_shape(sample_shape)
            if not self.is_tilted:
                return self._out(_sample_untilted(self.power, shape, device, generator))
            u = torch.rand(shape, dtype=_DTYPE, device=device, generator=generator)
            return self._out(torch.exp(self.quadrature.icdf(u)))

    def __repr__(self) -> str:
        return (
            f"QExponentialMixing(power: {float(self.power):.4g}, nu: {tuple(self.nu.shape)}, "
            f"rho: {tuple(self.rho.shape)})"
        )


@register_kl(QExponentialMixing, QExponentialMixing)
def kl_mixing_mixing(p: QExponentialMixing, q: QExponentialMixing) -> Tensor:
    r"""
    :math:`\mathrm{KL}(F_q^{(\nu_1,\rho_1)}\Vert F_q^{(\nu_2,\rho_2)})=\frac{\nu_1-\nu_2}2\mathbb E_1\log\xi
    -\frac{\rho_1-\rho_2}2\mathbb E_1\xi-\log M_{\nu_1}(\rho_1)+\log M_{\nu_2}(\rho_2)`
    (both laws must have the same power).
    """
    if not torch.equal(p.power.detach(), q.power.detach()):
        raise ValueError("KL divergence between mixing laws with different powers is not supported.")
    shape = torch.broadcast_shapes(p.batch_shape, q.batch_shape)
    if p.is_degenerate:
        return torch.zeros(shape, dtype=p._dtype, device=p.nu.device)
    p = p.expand(shape) if p.batch_shape != shape else p
    dnu = (p.nu - q.nu.to(p.nu.device)).to(_DTYPE)
    drho = (p.rho - q.rho.to(p.rho.device)).to(_DTYPE)
    quad = p.quadrature
    w = torch.exp(quad.log_weights())
    e_log = (w * quad.nodes).sum(-1)
    e_xi = (w * torch.exp(quad.nodes)).sum(-1)
    if bool(quad.rho_zero.any()):
        # on the boundary rho = 0 the moments of p in closed form (a finite window of nodes misses the heavy right
        # tail of xi: E[xi] is infinite for nu >= q - 1)
        q_p, nu_p = p.power.to(_DTYPE), p.nu.to(_DTYPE)
        e_log = torch.where(quad.rho_zero, _mean_log_at_zero(q_p, nu_p), e_log)
        e_xi_zero = _exp_or_inf(_log_M_at_zero(q_p, nu_p + 2.0) - _log_M_at_zero(q_p, nu_p))
        e_xi = torch.where(quad.rho_zero, e_xi_zero, e_xi)
    # (rho_1 - rho_2) E_1[xi], with 0 * inf = 0: E_1[xi] is infinite only on the boundary rho_1 = 0, where
    # rho_1 - rho_2 <= 0, so the term is -inf unless rho_1 = rho_2 (and the KL divergence is +inf)
    finite = torch.isfinite(e_xi)
    fit = drho * torch.where(finite, e_xi, torch.zeros_like(e_xi))
    if not bool(finite.all()):
        fit = torch.where(finite | (drho == 0), fit, torch.full_like(fit, -math.inf))
    res = 0.5 * dnu * e_log - 0.5 * fit - quad.log_M
    res = res + q.log_normalizer().to(device=res.device, dtype=_DTYPE)
    return res.to(p._dtype)


def log_M(power: Union[Tensor, Number], nu: Union[Tensor, Number], rho: Union[Tensor, Number]) -> Tensor:
    r"""
    :math:`\log M_\nu(\rho)=\log\mathbb E_{F_q}[\xi^{\nu/2}e^{-\rho\xi/2}]`, broadcasting over `nu` and `rho`
    (differentiable in all arguments). The generator of the consistent q-exponential distribution in dimension
    :math:`d` is :math:`g_d(r)=(2\pi)^{-d/2}M_d(r)`.
    """
    q = _as_power(power)
    dtype = _result_dtype(q, nu, rho)
    device = _common_device(nu, rho, q)
    nu_t, rho_t = broadcast_all(_as_tensor(nu, device), _as_tensor(rho, device))
    if _is_two(q):
        return (-0.5 * rho_t).to(dtype)
    _check_power(q)
    return _TiltedQuadrature(q, nu_t, rho_t).log_M.to(dtype)


# --------------------------------------------------------------------------------------------------------------------
# tabulated log M for many tilts with one nu (group mixing variables of local priors)
# --------------------------------------------------------------------------------------------------------------------
class _TableLogM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rho, table):
        log_m, log_mean = table._lookup(rho.detach())
        ctx.save_for_backward(log_mean)
        return log_m

    @staticmethod
    def backward(ctx, grad):
        (log_mean,) = ctx.saved_tensors
        return -0.5 * grad * torch.exp(log_mean), None


class LogMTable:
    r"""
    :math:`\log M_\nu(\rho)=\log\mathbb E_{F_q}[\xi^{\nu/2}e^{-\rho\xi/2}]` for a fixed power :math:`q` and a
    fixed :math:`\nu`, tabulated once (by :func:`log_M`) on a uniform grid in :math:`\log\rho` and looked up for any
    number of :math:`\rho` at the cost of an interpolation. This is what the mixing variables of a local prior
    need: :math:`G` groups of size :math:`n` give :math:`G` tilts :math:`(n, r_g)` at every step
    (:class:`~qpytorch.distributions.LocalQExponential`).

    The lookup is a cubic Hermite interpolation in :math:`\log\rho` with the exact slopes
    :math:`\partial\log M_\nu/\partial\rho=-\mathbb E[\xi\mid\nu,\rho]/2`, and it is differentiable in
    :math:`\rho` with that derivative. :meth:`mean` gives :math:`\mathbb E[\xi\mid\nu,\rho]=M_{\nu+2}(\rho)/
    M_\nu(\rho)`, the mean of :math:`F_q^{(\nu,\rho)}` (the weights of EM for a MAP estimate). The methods also
    take a number or a NumPy array, and then return a float or an array (computed with Python floats or NumPy, the
    same interpolation, without gradient): a few microseconds per call, for scalar loops such as SciPy optimizers
    and root finders. Outside :math:`[e^{\text{log\_rho\_min}}, e^{\text{log\_rho\_max}}]`, :math:`\log M_\nu` is
    continued by its tangent at the end of the table (in :math:`\rho`; :math:`\log M_\nu` is convex in
    :math:`\rho`), and :math:`\mathbb E[\xi\mid\nu,\rho]` by its value there, so that the value, the derivative
    and the mean agree everywhere (and EM for a MAP estimate decreases its objective). Below the table this smooths
    :math:`\log M_\nu` where it is singular at :math:`\rho=0` (for :math:`\nu\ge q+1`, :math:`M_\nu(\rho)\to\infty`
    as :math:`\rho\to0`): a finite penalty at :math:`\rho<e^{-20}` (by default). Integer tensors are promoted to
    double precision. For :math:`q=2`, :math:`\log M_\nu(\rho)=-\rho/2` exactly.

    :param power: The power :math:`q\in(0,2]` (a number; no gradient in :math:`q`).
    :param nu: The tilt :math:`\nu\ge0` (a number, e.g. the size of a group).
    :param log_rho_min: Smallest :math:`\log\rho` of the table. (Default: -20.)
    :param log_rho_max: Largest :math:`\log\rho` of the table. (Default: 60.)
    :param num: Number of table nodes. (Default: 8001.)
    :param device: Device of the table. (Default: CPU.)
    """

    _cache: dict = {}

    def __init__(self, power, nu, log_rho_min: float = -20.0, log_rho_max: float = 60.0, num: int = 8001, device=None):
        q = float(_as_power(power).detach())
        _check_power(torch.tensor(q))
        self.power, self.nu = q, float(nu)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.gaussian = abs(q - 2.0) < 1e-12
        self.lr0, self.num = float(log_rho_min), int(num)
        self.dlr = (float(log_rho_max) - float(log_rho_min)) / (self.num - 1)
        self._rho_ends = (math.exp(self.lr0), math.exp(self.lr0 + (self.num - 1) * self.dlr))  # (tangents beyond)
        self._host = None  # the table as Python lists and NumPy arrays, for numbers and arrays (see _lookup_host)
        if self.gaussian:
            return
        key = (round(q, 15), self.nu, self.lr0, float(log_rho_max), self.num, str(self.device))
        if key not in LogMTable._cache:
            if len(LogMTable._cache) > 64:
                LogMTable._cache.clear()
            with torch.inference_mode(False), torch.no_grad():  # cached: normal tensors, also under inference mode
                lr = torch.linspace(log_rho_min, log_rho_max, self.num, dtype=_DTYPE, device=self.device)
                rho = lr.exp()
                lm = torch.cat([log_M(q, self.nu, rho[i : i + 1000]) for i in range(0, self.num, 1000)])
                lm2 = torch.cat([log_M(q, self.nu + 2.0, rho[i : i + 1000]) for i in range(0, self.num, 1000)])
                LogMTable._cache[key] = (lm.to(_DTYPE), (lm2 - lm).to(_DTYPE))
        self.lm, self.lmx = LogMTable._cache[key]  # log M_nu and log E[xi | nu, rho] on the grid

    def _position(self, rho: Tensor) -> Tuple[Tensor, Tensor]:
        x = (torch.log(rho.clamp_min(1e-300)) - self.lr0) / self.dlr
        x = x.clamp(0.0, self.num - 1 - 1e-9)
        i = torch.floor(x).long()
        return i, x - i

    def _lookup(self, rho: Tensor) -> Tuple[Tensor, Tensor]:
        """(log M_nu(rho), log E[xi | nu, rho]) by interpolation (no gradient), continued by tangents beyond."""
        out_dtype = rho.dtype if rho.is_floating_point() else _DTYPE
        rho = rho.to(_DTYPE)
        i, t = self._position(rho)
        lm, lmx = self.lm.to(rho.device), self.lmx.to(rho.device)
        r0 = torch.exp(self.lr0 + i.to(_DTYPE) * self.dlr)
        r1 = r0 * math.exp(self.dlr)
        d0 = -0.5 * r0 * torch.exp(lmx[i]) * self.dlr  # d log M / d log rho at the nodes
        d1 = -0.5 * r1 * torch.exp(lmx[i + 1]) * self.dlr
        t2, t3 = t * t, t * t * t
        log_m = (
            (2 * t3 - 3 * t2 + 1) * lm[i] + (t3 - 2 * t2 + t) * d0 + (-2 * t3 + 3 * t2) * lm[i + 1] + (t3 - t2) * d1
        )
        log_mean = lmx[i] * (1 - t) + lmx[i + 1] * t
        # beyond the table: the tangent (rho - its end, 0 inside), with the mean at the end
        log_m = log_m - 0.5 * torch.exp(log_mean) * (rho - rho.clamp(*self._rho_ends))
        return log_m.to(out_dtype), log_mean.to(out_dtype)

    def _lookup_host(self, rho) -> tuple:
        """:meth:`_lookup` for a number (Python floats) or a NumPy array (NumPy), without tensors."""
        if self._host is None:
            lm, lmx = self.lm.cpu().numpy(), self.lmx.cpu().numpy()
            self._host = (lm.tolist(), lmx.tolist(), lm, lmx, math.exp(self.dlr))
        lm_l, lmx_l, lm_a, lmx_a, step = self._host
        lr0, dlr = self.lr0, self.dlr
        lo, hi = self._rho_ends
        if isinstance(rho, Number):
            rho = float(rho)
            x = (math.log(max(rho, 1e-300)) - lr0) / dlr
            x = min(max(x, 0.0), self.num - 1 - 1e-9)
            i = int(x)  # (x >= 0)
            t = x - i
            m0, m1, e0, e1 = lm_l[i], lm_l[i + 1], lmx_l[i], lmx_l[i + 1]
            exp = math.exp
            beyond = rho - min(max(rho, lo), hi)
        else:
            rho = np.asarray(rho, dtype=np.float64)
            x = (np.log(np.maximum(rho, 1e-300)) - lr0) / dlr
            x = np.clip(x, 0.0, self.num - 1 - 1e-9)
            i = x.astype(np.intp)
            t = x - i
            m0, m1, e0, e1 = lm_a[i], lm_a[i + 1], lmx_a[i], lmx_a[i + 1]
            exp = np.exp
            beyond = rho - np.clip(rho, lo, hi)
        r0 = exp(lr0 + i * dlr)
        d0 = -0.5 * r0 * exp(e0) * dlr  # d log M / d log rho at the nodes
        d1 = -0.5 * (r0 * step) * exp(e1) * dlr
        t2 = t * t
        t3 = t2 * t
        log_m = (2 * t3 - 3 * t2 + 1) * m0 + (t3 - 2 * t2 + t) * d0 + (-2 * t3 + 3 * t2) * m1 + (t3 - t2) * d1
        log_mean = e0 * (1 - t) + e1 * t
        return log_m - 0.5 * exp(log_mean) * beyond, log_mean

    def log_M(self, rho: Union[Tensor, Number, np.ndarray]) -> Union[Tensor, float, np.ndarray]:
        r""":math:`\log M_\nu(\rho)` (differentiable in `rho`, if a tensor)."""
        if not isinstance(rho, Tensor):
            if self.gaussian:
                return -0.5 * (float(rho) if isinstance(rho, Number) else np.asarray(rho, dtype=np.float64))
            return self._lookup_host(rho)[0]
        rho = rho if rho.is_floating_point() else rho.to(_DTYPE)
        if self.gaussian:
            return -0.5 * rho
        return _TableLogM.apply(rho, self)

    def log_mean(self, rho: Union[Tensor, Number, np.ndarray]) -> Union[Tensor, float, np.ndarray]:
        r""":math:`\log\mathbb E[\xi\mid\nu,\rho]` (no gradient)."""
        if not isinstance(rho, Tensor):
            if self.gaussian:
                return 0.0 if isinstance(rho, Number) else np.zeros(np.shape(rho))
            return self._lookup_host(rho)[1]
        rho = rho if rho.is_floating_point() else rho.to(_DTYPE)
        if self.gaussian:
            return torch.zeros_like(rho)
        return self._lookup(rho.detach())[1]

    def mean(self, rho: Union[Tensor, Number, np.ndarray]) -> Union[Tensor, float, np.ndarray]:
        r""":math:`\mathbb E[\xi\mid\nu,\rho]=M_{\nu+2}(\rho)/M_\nu(\rho)`, the mean of :math:`F_q^{(\nu,\rho)}`."""
        if not isinstance(rho, Tensor):
            log_mean = self.log_mean(rho)
            return math.exp(log_mean) if isinstance(rho, Number) else np.exp(log_mean)
        return torch.exp(self.log_mean(rho))

    def __repr__(self) -> str:
        return f"LogMTable(power={self.power:.4g}, nu={self.nu:g}, num={self.num})"
