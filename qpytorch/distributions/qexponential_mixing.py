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
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Number
from typing import Callable, Optional, Tuple, Union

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
    return bool(power.detach().double().sub(2.0).abs() < 1e-12)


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


class _LogDensityTable:
    r"""
    :math:`\log p(s)` and :math:`\frac{d}{ds}\log p(s)` tabulated on a sinh-mapped grid in :math:`s=\log\xi`
    (cached per power), with cubic Hermite interpolation in between. Used in place of the direct evaluation when
    no gradient with respect to the power is needed.
    """

    def __init__(self, q: float, device):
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
        return torch.where(s < self.s_lo, -math.inf, res)


def _log_density_table(q: float, device) -> _LogDensityTable:
    key = (round(q, 15), str(device))
    if key not in _TABLE_CACHE:
        if len(_TABLE_CACHE) > 16:
            _TABLE_CACHE.clear()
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
        q = power.to(_DTYPE)
        nu = nu.to(_DTYPE)
        rho = rho.to(_DTYPE)
        batch_shape = torch.broadcast_shapes(nu.shape, rho.shape)
        nu_f = nu.expand(batch_shape).reshape(-1)
        rho_f = rho.expand(batch_shape).reshape(-1)
        device = nu.device

        with torch.no_grad():
            nodes, log_ds = self._place_nodes(_placement_power(q), nu_f.detach(), rho_f.detach(), device)

        log_p = _log_p(nodes, q)
        log_int = 0.5 * nu_f.unsqueeze(-1) * nodes - 0.5 * rho_f.unsqueeze(-1) * torch.exp(nodes) + log_p + log_ds
        self.batch_shape = batch_shape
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
        keep = psi > (psi_max.unsqueeze(-1) - _TAIL_DROP)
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
        w = torch.exp(self.log_weights())
        return torch.cumsum(w, dim=-1) - 0.5 * w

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


def sample_qexponential_mixing(
    power: Union[Tensor, Number],
    sample_shape: torch.Size = torch.Size(),
    method: str = "auto",
    generator: Optional[torch.Generator] = None,
    device=None,
) -> Tensor:
    r"""
    Exact draws of :math:`\xi\sim F_q` (the untilted mixing law) in double precision.

    :param power: The power :math:`q\in(0,2]`.
    :param sample_shape: Shape of the draws.
    :param method: `'kanter'` (rejection, any :math:`q`), `'product'` (gamma/beta product without rejection, for a
        rational :math:`q/2=m/n` with :math:`n\le 64`; see the module docstring) or `'auto'` (default): the product
        where it is faster (:math:`q=1,2/3,1/2`), the Kanter sampler otherwise.
    :param generator: Optional random number generator.
    :param device: Device of the draws (default: that of `power` if it is a tensor, else the CPU).
    """
    q_t = _as_power(power)
    _check_power(q_t)
    device = device if device is not None else q_t.device
    shape = torch.Size(sample_shape)
    if _is_two(q_t):
        return torch.ones(shape, dtype=_DTYPE, device=device)
    q = float(q_t.detach())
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
    return sample_qexponential_mixing(power, shape, generator=generator, device=device)


# --------------------------------------------------------------------------------------------------------------------
# the distribution
# --------------------------------------------------------------------------------------------------------------------
def _as_tensor(x: Union[Tensor, Number]) -> Tensor:
    return x if isinstance(x, Tensor) else torch.tensor(float(x), dtype=_DTYPE)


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
        nu, rho = broadcast_all(_as_tensor(nu), _as_tensor(rho))
        self.nu, self.rho = nu, rho
        super().__init__(batch_shape=self.nu.shape, validate_args=validate_args)
        self._quad = None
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
        return bool((self.nu.detach() != 0).any() or (self.rho.detach() != 0).any())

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
    def quadrature(self) -> _TiltedQuadrature:
        if self._quad is None:
            if self.is_degenerate:
                raise RuntimeError("No quadrature for q = 2 (point mass at 1).")
            self._quad = _TiltedQuadrature(self.power, self.nu, self.rho)
        return self._quad

    def _out(self, x: Tensor) -> Tensor:
        return x.to(self._dtype)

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
        log_dens = _log_p(s, q) - s + 0.5 * nu * s - 0.5 * rho * torch.exp(s)
        log_dens = log_dens - quad.log_M.unsqueeze(-1)
        return self._out(-(torch.exp(quad.log_weights()) * log_dens).sum(-1))

    def gauss_rule(self, num_nodes: int = 16) -> Tuple[Tensor, Tensor]:
        r"""
        A `num_nodes`-point Gauss rule for the law of :math:`\log\xi` (exact for polynomials in :math:`\log\xi` of degree
        :math:`2n-1` up to the accuracy of the underlying quadrature), obtained by the Stieltjes procedure.
        Differentiable in :math:`q,\nu,\rho`.

        :return: nodes :math:`\xi_k` and log weights, both of shape `batch_shape x num_nodes`
            (a single node at 1 for :math:`q=2`).
        """
        if self.is_degenerate:
            return (
                torch.ones(*self.batch_shape, 1, dtype=self._dtype, device=self.nu.device),
                torch.zeros(*self.batch_shape, 1, dtype=self._dtype, device=self.nu.device),
            )
        quad = self.quadrature
        s_nodes, log_w = quad.gauss_rule(num_nodes)
        return self._out(torch.exp(s_nodes)), self._out(log_w)

    # ---------------------------------------------------------------- density, cdf
    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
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

    def icdf(self, value: Tensor) -> Tensor:
        if self.is_degenerate:
            return self._out(torch.ones_like(value, dtype=_DTYPE))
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
        return self._out(torch.exp(self.quadrature.icdf(base_samples)))

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape)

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
    dnu = (p.nu - q.nu).to(_DTYPE)
    drho = (p.rho - q.rho).to(_DTYPE)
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
    res = res + q.log_normalizer().to(_DTYPE)
    return res.to(p._dtype)


def log_M(power: Union[Tensor, Number], nu: Union[Tensor, Number], rho: Union[Tensor, Number]) -> Tensor:
    r"""
    :math:`\log M_\nu(\rho)=\log\mathbb E_{F_q}[\xi^{\nu/2}e^{-\rho\xi/2}]`, broadcasting over `nu` and `rho`
    (differentiable in all arguments). The generator of the consistent q-exponential distribution in dimension
    :math:`d` is :math:`g_d(r)=(2\pi)^{-d/2}M_d(r)`.
    """
    q = _as_power(power)
    dtype = _result_dtype(q, nu, rho)
    nu_t, rho_t = broadcast_all(_as_tensor(nu), _as_tensor(rho))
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
    M_\nu(\rho)`, the mean of :math:`F_q^{(\nu,\rho)}` (the weights of EM for a MAP estimate). Values of
    :math:`\rho` outside :math:`[e^{\text{log\_rho\_min}}, e^{\text{log\_rho\_max}}]` are clamped to the range
    (for :math:`\nu\ge q+1`, :math:`M_\nu(\rho)\to\infty` as :math:`\rho\to0`). For :math:`q=2`,
    :math:`\log M_\nu(\rho)=-\rho/2` exactly.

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
        if self.gaussian:
            return
        key = (round(q, 15), self.nu, self.lr0, float(log_rho_max), self.num, str(self.device))
        if key not in LogMTable._cache:
            if len(LogMTable._cache) > 64:
                LogMTable._cache.clear()
            lr = torch.linspace(log_rho_min, log_rho_max, self.num, dtype=_DTYPE, device=self.device)
            rho = lr.exp()
            with torch.no_grad():
                lm = torch.cat([log_M(q, self.nu, rho[i : i + 1000]) for i in range(0, self.num, 1000)])
                lm2 = torch.cat([log_M(q, self.nu + 2.0, rho[i : i + 1000]) for i in range(0, self.num, 1000)])
            LogMTable._cache[key] = (lm.to(_DTYPE), (lm2 - lm).to(_DTYPE))
        self.lm, self.lmx = LogMTable._cache[key]  # log M_nu and log E[xi | nu, rho] on the grid

    def _position(self, rho: Tensor) -> Tuple[Tensor, Tensor]:
        x = (torch.log(rho.to(_DTYPE).clamp_min(1e-300)) - self.lr0) / self.dlr
        x = x.clamp(0.0, self.num - 1 - 1e-9)
        i = torch.floor(x).long()
        return i, x - i

    def _lookup(self, rho: Tensor) -> Tuple[Tensor, Tensor]:
        """(log M_nu(rho), log E[xi | nu, rho]) by interpolation (no gradient)."""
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
        return log_m.to(rho.dtype), log_mean.to(rho.dtype)

    def log_M(self, rho: Tensor) -> Tensor:
        r""":math:`\log M_\nu(\rho)` (differentiable in `rho`)."""
        if self.gaussian:
            return -0.5 * rho
        return _TableLogM.apply(rho, self)

    def log_mean(self, rho: Tensor) -> Tensor:
        r""":math:`\log\mathbb E[\xi\mid\nu,\rho]` (no gradient)."""
        if self.gaussian:
            return torch.zeros_like(rho)
        return self._lookup(rho.detach())[1]

    def mean(self, rho: Tensor) -> Tensor:
        r""":math:`\mathbb E[\xi\mid\nu,\rho]=M_{\nu+2}(\rho)/M_\nu(\rho)`, the mean of :math:`F_q^{(\nu,\rho)}`."""
        return torch.exp(self.log_mean(rho))

    def __repr__(self) -> str:
        return f"LogMTable(power={self.power:.4g}, nu={self.nu:g}, num={self.num})"
