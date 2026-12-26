#!/usr/bin/env python3

r"""
Quadrature rules. :class:`GaussHermiteQuadrature1D` is GPyTorch's rule for Gaussian marginals;
:class:`QExponentialQuadrature1D` extends it to the consistent q-exponential marginals, which are Gaussian given
the mixing variable :math:`\xi`: a Gauss rule in :math:`\xi` (for the possibly tilted mixing law) is combined with
the Gauss-Hermite rule of the conditional Gaussian.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from gpytorch.utils.quadrature import GaussHermiteQuadrature1D

__all__ = ["GaussHermiteQuadrature1D", "QExponentialQuadrature1D", "mixing_gauss_rule"]


def _uses_mixing(dist: Any) -> bool:
    """True if `dist` is a consistent q-exponential distribution with a non-degenerate mixing law."""
    from ..distributions import MultivariateQExponential, QExponential

    if not isinstance(dist, (MultivariateQExponential, QExponential)):
        return False
    return not dist.mixing.is_degenerate


def _event_trailing(dist: Any) -> Tuple[int, ...]:
    """Singleton dimensions to append to the batch shape of the mixing law of `dist` (its event dimensions)."""
    from ..distributions import MultivariateQExponential

    return (1,) * len(dist.event_shape) if isinstance(dist, MultivariateQExponential) else ()


def mixing_gauss_rule(
    dist: Any, num_nodes: int = 16, dtype: Optional[torch.dtype] = None
) -> Optional[Tuple[Tensor, Tensor]]:
    r"""
    A Gauss rule for the mixing law of a consistent q-exponential distribution `dist`
    (:class:`~qpytorch.distributions.MultivariateQExponential` or :class:`~qpytorch.distributions.QExponential`).

    :param dtype: The precision of the rule (default: that of `dist.mean`; it is computed in double precision and
        rounded to it). Half-precision marginals are better computed with a rule in single precision, whose range
        holds the nodes.
    :return: `None` if the mixing law is degenerate (:math:`\xi\equiv1`, the Gaussian case); otherwise nodes
        :math:`\xi_j` and weights :math:`w_j` of shape `num_nodes x ...`, where `...` broadcasts against
        `dist.mean` (right-aligned), so that :math:`\mathbb E[h(\xi)]\approx\sum_j w_j h(\xi_j)`.
    """
    rule = _mixing_log_rule(dist, num_nodes, dtype)
    return None if rule is None else (rule[0], rule[1].exp())


def _mixing_log_rule(
    dist: Any, num_nodes: int = 16, dtype: Optional[torch.dtype] = None
) -> Optional[Tuple[Tensor, Tensor]]:
    """:func:`mixing_gauss_rule` with log weights (for integration in the log domain)."""
    if not _uses_mixing(dist):
        return None
    # in double precision, rounded once to `dtype` (a half-precision law would round its nodes before)
    xi, log_w = dist.mixing.gauss_rule(num_nodes, dtype=torch.float64)  # mixing batch_shape x J
    xi, log_w = xi.movedim(-1, 0), log_w.movedim(-1, 0)
    trailing = _event_trailing(dist)  # the tilt is per batch: append the event dimensions
    xi, log_w = xi.reshape(*xi.shape, *trailing), log_w.reshape(*log_w.shape, *trailing)
    dtype = dist.mean.dtype if dtype is None else dtype
    device = dist.mean.device
    return xi.to(device=device, dtype=dtype), log_w.to(device=device, dtype=dtype)


def _working_dtype(dtype: torch.dtype) -> torch.dtype:
    """At least single precision (the conditional scales and weights of half-precision marginals overflow)."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


_HALF_RANGE_RULES: dict = {}
_DECREMENT = 1e-6  # (of the mode search in the adaptive rule)


def _half_range_rule(num_nodes: int) -> Tuple[Tensor, Tensor]:
    r"""
    The `num_nodes`-point Gauss rule for :math:`\int_0^\infty e^{-x^2}h(x)\,dx` (nodes :math:`x_k>0` and log
    weights, in double precision on the CPU; computed once by the Stieltjes procedure on a fine Gauss-Legendre
    discretization of :math:`[0,9]`).
    """
    if num_nodes not in _HALF_RANGE_RULES:
        with torch.inference_mode(False), torch.no_grad():
            t, wt = np.polynomial.legendre.leggauss(1000)
            x = torch.as_tensor(4.5 * (t + 1.0), dtype=torch.float64)
            log_w = torch.as_tensor(np.log(4.5 * wt), dtype=torch.float64) - x.square()
            nodes, log_g = _gauss_rule_on_grid(x, log_w, num_nodes)
            _HALF_RANGE_RULES[num_nodes] = (nodes, log_g + log_w.logsumexp(-1))
    return _HALF_RANGE_RULES[num_nodes]


def _mixing_grid(dist: Any) -> Tuple[Tensor, Tensor]:
    r"""
    The quadrature on which the mixing law of a consistent q-exponential `dist` is computed (a fine grid, about 200
    nodes over the range of :math:`\log\xi` where its density is above about :math:`e^{-60}` of its peak): nodes
    :math:`s_j=\log\xi_j` (increasing, without gradient) and normalized log weights (differentiable in the power and
    the tilt), in double precision, of shape `... x J`, where `...` broadcasts against `dist.mean` (right-aligned). The
    dimensions along which one law is shared have size 1.
    """
    quad = dist.mixing.quadrature
    nodes, log_integrand, log_z = quad.nodes, quad.log_integrand, quad._log_Z
    for d in range(nodes.dim() - 1):  # a law expanded over a batch (views of one quadrature): keep one copy
        if nodes.shape[d] > 1 and nodes.stride(d) == 0 and log_integrand.stride(d) == 0:
            nodes, log_integrand = nodes.narrow(d, 0, 1), log_integrand.narrow(d, 0, 1)
            log_z = log_z.narrow(d, 0, 1)
    log_w = log_integrand - log_z.unsqueeze(-1)
    trailing = _event_trailing(dist)
    shape = nodes.shape[:-1] + trailing + nodes.shape[-1:]
    return nodes.detach().reshape(shape), log_w.reshape(shape)


def _gauss_rule_on_grid(x: Tensor, log_w: Tensor, num_nodes: int) -> Tuple[Tensor, Tensor]:
    r"""
    The `num_nodes`-point Gauss rule (nodes, normalized log weights) for the discrete measure with log weights `log_w`
    at the points `x` (`... x J`), in the variable :math:`x`, by the Stieltjes procedure (differentiable in the
    weights).
    """
    w = torch.exp(log_w - log_w.logsumexp(-1, keepdim=True))
    center = (w * x).sum(-1, keepdim=True)
    scale = torch.sqrt((w * (x - center).square()).sum(-1, keepdim=True)).clamp_min(1e-300)
    xs = (x - center) / scale
    q_prev, q_cur = torch.zeros_like(xs), torch.ones_like(xs)
    b_prev = torch.zeros_like(xs[..., 0])
    alphas, betas = [], []
    n = min(num_nodes, x.shape[-1] - 1)
    for k in range(n):
        a_k = (w * xs * q_cur.square()).sum(-1)
        r = (xs - a_k.unsqueeze(-1)) * q_cur - b_prev.unsqueeze(-1) * q_prev
        b_k = torch.sqrt((w * r.square()).sum(-1)).clamp_min(1e-150)
        alphas.append(a_k)
        if k < n - 1:
            betas.append(b_k)
        q_prev, q_cur, b_prev = q_cur, r / b_k.unsqueeze(-1), b_k
    jacobi = torch.diag_embed(torch.stack(alphas, -1))
    if betas:
        off = torch.stack(betas, -1)
        jacobi = jacobi + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)
    evals, evecs = torch.linalg.eigh(jacobi)
    log_g = 2.0 * torch.log(evecs[..., 0, :].abs().clamp_min(1e-300))
    return center + scale * evals, log_g - log_g.logsumexp(-1, keepdim=True)


def _left_pad(x: Tensor, num_dims: int) -> Tensor:
    """Reshape `x` of shape `J x rest` to `J x 1 ... 1 x rest` with `1 + num_dims` dimensions."""
    rest = x.shape[1:]
    return x.reshape(x.shape[0], *([1] * (num_dims - len(rest))), *rest)


class QExponentialQuadrature1D(GaussHermiteQuadrature1D):
    r"""
    Quadrature for integrating a function with respect to several univariate marginals in batch mode.
    For a consistent q-exponential marginal :math:`f=m+\sqrt{v/\xi}\,z`, :math:`\xi\sim F_q^{(\nu,\rho)}`,

    .. math::
        \mathbb E[h(f)] \approx \sum_j w_j \sum_k \frac{h_k}{\sqrt\pi}\,
        h\big(m + \sqrt{2v/\xi_j}\,x_k\big),

    with a Gauss rule :math:`(\xi_j,w_j)` for the mixing law and the Gauss-Hermite rule :math:`(x_k,h_k)`.
    For Gaussian marginals (and the legacy q-exponential distributions) it is the Gauss-Hermite rule of
    :class:`GaussHermiteQuadrature1D`.

    :param num_locs: Number of Gauss-Hermite locations (default: `settings.num_gauss_hermite_locs`).
    :param num_mixing_nodes: Number of nodes of the Gauss rule for the mixing variable (default: 16).
    """

    def __init__(self, num_locs: Optional[int] = None, num_mixing_nodes: int = 16):
        super().__init__(num_locs)
        self.num_mixing_nodes = num_mixing_nodes

    def forward(self, func: Callable[[Tensor], Tensor], dists: Any, num_dims: Optional[int] = None) -> Tensor:
        r"""
        :math:`\mathbb E[\text{func}(f)]` for the marginals `dists`. `num_dims`: the number of dimensions of the result
        (at least that of the marginals; more where `func` broadcasts them against observations with leading batch
        dimensions), so that the quadrature dimensions stay ahead of them. Half-precision marginals are integrated in
        single precision (their conditional scales and weights overflow), which is the precision of the result.
        """
        work = _working_dtype(dists.mean.dtype)  # (half precision: in single precision, as the result)
        rule = mixing_gauss_rule(dists, self.num_mixing_nodes, dtype=work)
        means, variances = dists.mean.to(work), dists.variance.to(work)
        if rule is None:  # (Gauss-Hermite, with the nodes on the device of the marginals)
            num_dims = max(means.dim(), num_dims or 0)
            locations = self.locations.to(means).reshape(-1, *([1] * num_dims))  # K x 1 ...
            values = func(torch.sqrt(2.0 * variances) * locations + means)
            weights = self.weights.to(values).reshape(-1, *([1] * (values.dim() - 1)))
            return (values * weights).sum(0) / math.sqrt(math.pi)
        xi, w = rule
        num_dims = max(means.dim(), xi.dim() - 1, num_dims or 0)
        xi, w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(w, num_dims).unsqueeze(0)  # 1 x J x ...
        locations = self.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
        shifted_locs = torch.sqrt(2.0 * variances / xi) * locations + means
        values = func(shifted_locs)
        weights = self.weights.to(values).reshape(-1, *([1] * (values.dim() - 1)))
        w = w.reshape(*w.shape, *([1] * (values.dim() - w.dim())))
        return (values * weights * w).sum((0, 1)) / math.sqrt(math.pi)

    def log_forward(
        self, log_func: Callable[[Tensor], Tensor], dists: Any, adaptive: bool = True, num_dims: Optional[int] = None
    ) -> Tensor:
        r"""
        :math:`\log\mathbb E[e^{\text{log\_func}(f)}]` for the marginals `dists` (Gaussian or consistent
        q-exponential), accumulated in the log domain (no underflow where :math:`e^{\text{log\_func}}` is tiny), with
        `log_func` elementwise in :math:`f`. With `adaptive`, where the rule does not resolve the integrand (a node
        carries more than 1.35 times the largest Gauss-Hermite weight share, a share of the mass at which the error of
        the rule reaches about :math:`10^{-9}` for Poisson counts, or the largest term is at an outermost node: the
        integrand is narrow, far in a tail of the marginal, or cut off on one side), the integral is split at the mode
        of the integrand and each side is integrated by a half-range Gauss rule with its own scale (see
        :meth:`_adaptive_terms`; the nodes are placed without gradient, the gradient flows through the log density of
        the marginal at the nodes and through `log_func`). The other entries keep the plain rule, and so do those whose
        mode is not found. The mode is found with derivatives of `log_func` by autograd, or by central differences in
        inference mode (where autograd is not available), in double precision where `log_func` accepts it.
        Half precision and `num_dims`: as in :meth:`forward`.
        The mixing rule is not adapted: for heavy tails (:math:`q\le1/2`) and observations far in a tail of a narrow
        marginal (e.g. a count of 30 where :math:`f\approx0\pm0.1`), the integral comes from the few small
        :math:`\xi` that reach them, and `num_mixing_nodes` has to grow (to 32 or 64) for an error below
        :math:`10^{-2}`.
        """
        work = _working_dtype(dists.mean.dtype)
        rule = _mixing_log_rule(dists, self.num_mixing_nodes, dtype=work)
        means, variances = dists.mean.to(work), dists.variance.to(work)
        if rule is None:
            xi = torch.ones(1, dtype=means.dtype, device=means.device)
            log_w = torch.zeros(1, dtype=means.dtype, device=means.device)
        else:
            xi, log_w = rule
        num_dims = max(means.dim(), xi.dim() - 1, num_dims or 0)
        xi, log_w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(log_w, num_dims).unsqueeze(0)  # 1 x J x ...
        x = self.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
        log_h = self.weights.to(means).log().reshape(x.shape) - 0.5 * math.log(math.pi)
        sd = torch.sqrt(variances / xi)  # 1 x J x ...
        values = log_func(sd * math.sqrt(2.0) * x + means)
        inner = (values + log_h).logsumexp(0)  # J x ...: the log integrals given xi_j
        if adaptive:
            with torch.no_grad():
                terms = values + log_h
                share = torch.exp(terms - inner.unsqueeze(0)).amax(0)
                k = terms.argmax(0)
                edge = (k == 0) | (k == x.shape[0] - 1)
                limit = 1.35 * float(self.weights.max()) / math.sqrt(math.pi)
                poor = (share > limit) | edge  # J x ...
            if bool(poor.any()):
                adapted, found = self._adaptive_terms(log_func, means, sd, x, values, poor)
                inner = torch.where(poor & found, adapted, inner)
        return (inner + log_w.squeeze(0)).logsumexp(0)

    @staticmethod
    def _adaptive_terms(log_func, means, sd, x, values, poor: Tensor, steps: int = 60) -> Tuple[Tensor, Tensor]:
        r"""
        The log integrals :math:`\log\int e^{\phi(f)}df`, :math:`\phi(f)=\text{log\_func}(f)+\log\mathcal N(f;m,s^2)`,
        for the entries `poor` (`J x ...`, given the mixing nodes), and where the mode was found:

        * the mode :math:`\mu_*` of :math:`\phi` by Newton steps safeguarded by a bracket (where the derivative changes
          sign; where a step leaves it, false position (Illinois), or bisection where the bracket did not halve in two
          steps; while the bracket is open on one side, steps of at most 10, 20, 40,
          ... times :math:`s`), from the best node of the plain rule or :math:`m`, until a step or the bracket is
          below :math:`10^{-6}` of the local scale :math:`(-\phi'')^{-1/2}`, or :math:`\phi` is within
          :math:`10^{-6}` of its maximum by the Newton decrement;
        * on each side of the mode a scale :math:`\sigma` such that :math:`\phi` drops by about 1 at
          :math:`\sqrt2\sigma` (between 1/2 and 2; :math:`\sigma=(-\phi''(\mu_*))^{-1/2}` for a Gaussian-like side,
          otherwise found by expanding or shrinking by 4 and bisection in :math:`\log\sigma`), so that a side cut off
          by the likelihood (e.g. a count of 0 under a wide marginal) and a side as wide as the marginal are both
          resolved;
        * :math:`\int_{-\infty}^{\mu_*}+\int_{\mu_*}^\infty` by the half-range Gauss rule (:func:`_half_range_rule`,
          3/4 of the number of nodes on each side) in :math:`f=\mu_*\mp\sqrt2\sigma x` (an error of about
          :math:`10^{-5}` for counts under wide or heavy-tailed marginals, e.g. :math:`5\cdot10^{-5}` for a count of 0
          and :math:`m=0,s=100`).
        """
        inference = torch.is_inference_mode_enabled()
        if inference:  # differences in double precision where log_func accepts it (not lost to rounding)
            try:
                with torch.no_grad():
                    probe = log_func(values.new_zeros(values.shape[1:], dtype=torch.float64))
                wide = probe.dtype == torch.float64
            except (RuntimeError, TypeError, ValueError):
                wide = False

        def derivatives(f: Tensor, scale: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
            """log_func and its first two derivatives at f (no gradient)."""
            if inference:  # central differences at a step of 1e-3 of the current scale (in double precision)
                fw = f.to(torch.float64) if wide else f
                d = 1e-3 * scale.to(fw.dtype)
                lower, centre, upper = log_func(fw - d), log_func(fw), log_func(fw + d)
                g = ((upper - lower) / (2.0 * d)).to(f.dtype)
                h = ((upper - 2.0 * centre + lower) / d.square()).to(f.dtype)
                return centre.to(f.dtype), g, h
            with torch.enable_grad():
                v = f.clone().requires_grad_(True)
                lf = log_func(v)
                (g,) = torch.autograd.grad(lf.sum(), v, create_graph=True)
                if g.requires_grad:
                    (h,) = torch.autograd.grad(g.sum(), v)
                else:  # log_func linear in f
                    h = torch.zeros_like(g)
            return lf.detach(), g.detach(), h.detach()

        with torch.no_grad():
            m, s = means.detach().unsqueeze(0), sd.detach()  # 1 x J x ...
            prior = values.detach() - 0.5 * ((x * math.sqrt(2.0)) ** 2)
            best, start = prior.max(0, keepdim=True)
            f = (m + math.sqrt(2.0) * s * x).expand(prior.shape).gather(0, start).squeeze(0)  # J x ...
            m, s = m.squeeze(0).expand(f.shape), s.squeeze(0).expand(f.shape)
            centre = log_func(m)  # the mean is a start too (all nodes can be far from a narrow log_func)
            f = torch.where(centre > best.squeeze(0), m, f)
            inv = 1.0 / s.square()
            tol = max(1e-6, 32.0 * torch.finfo(f.dtype).eps)  # of the local scale: the rule needs no more
            lo, hi = torch.full_like(f, -math.inf), torch.full_like(f, math.inf)
            g_lo, g_hi = torch.ones_like(f), -torch.ones_like(f)
            last = torch.zeros_like(f)  # the end of the bracket moved last (-1 lower, +1 upper)
            before = torch.full((2, *f.shape), math.inf, dtype=f.dtype, device=f.device)  # the last two widths
            limit, scale = 10.0 * s, s
            done = ~poor
            for _ in range(steps):
                lf, g, h = derivatives(f, scale)
                g, h = g - (f - m) * inv, h - inv
                finite = torch.isfinite(g)
                curv = torch.where(finite & torch.isfinite(h) & (h < 0), h, -inv)
                local = (-curv).rsqrt()
                if inference:  # differences at a step too wide for the new scale: again at the step for it
                    finite = finite & (scale <= 10.0 * local)
                scale = local
                up, down = finite & (g > 0) & (f > lo), finite & (g < 0) & (f < hi)
                lo, g_lo = torch.where(up, f, lo), torch.where(up, g, g_lo)
                hi, g_hi = torch.where(down, f, hi), torch.where(down, g, g_hi)
                g_hi = torch.where(up & (last < 0), 0.5 * g_hi, g_hi)  # (Illinois: the same end twice)
                g_lo = torch.where(down & (last > 0), 0.5 * g_lo, g_lo)
                last = torch.where(up, -1.0, torch.where(down, 1.0, last))
                closed = torch.isfinite(lo) & torch.isfinite(hi)
                step = torch.where(finite, -g / curv, torch.zeros_like(g))
                step = torch.where(closed, step, torch.maximum(torch.minimum(step, limit), -limit))
                limit = torch.where(closed, limit, 2.0 * limit)
                new = f + step
                width = hi - lo
                newton = finite & (~closed | ((new > lo) & (new < hi)))  # (a Newton step that stays in the bracket)
                # otherwise in a closed bracket: false position, or the midpoint where the bracket did not halve in
                # two steps
                secant = lo + width * (g_lo / (g_lo - g_hi)).clamp(1e-3, 1.0 - 1e-3)
                inner = torch.where(width > 0.5 * before[0], 0.5 * (lo + hi), secant)
                before = torch.stack((before[1], torch.where(closed, width, before[1])))
                new = torch.where(newton, new, torch.where(closed, inner, f))
                size = tol * local
                near = (step.abs() <= size) | (g.square() <= -curv * _DECREMENT)  # (phi within that of its maximum)
                done = done | (newton & near) | (closed & (width <= size))
                if bool(done.all()):
                    break
                f = torch.where(done, f, new)
            found = done & torch.isfinite(lf)
            mode, phi0 = f, lf - 0.5 * ((f - m) / s).square()

            # the scales of the two sides
            sign = torch.tensor([-1.0, 1.0], dtype=f.dtype, device=f.device).reshape(2, *([1] * f.dim()))

            def drop(sigma: Tensor) -> Tensor:
                at = mode + sign * math.sqrt(2.0) * sigma  # 2 x J x ...
                d = phi0 - (log_func(at) - 0.5 * ((at - m) / s).square())
                return torch.where(torch.isnan(d), torch.ones_like(d), d)  # (keep the scale where undefined)

            sigma = (-curv).rsqrt().expand(2, *f.shape).clone()
            low, high = torch.zeros_like(sigma), torch.full_like(sigma, math.inf)
            d = drop(sigma)
            for _ in range(24):
                flat, steep = d < 0.5, d > 2.0
                if not bool(((flat | steep) & (poor & found)).any()):
                    break
                low, high = torch.where(flat, sigma, low), torch.where(steep, sigma, high)
                wider = torch.where(torch.isfinite(high), (sigma * high).sqrt(), 4.0 * sigma)
                narrower = torch.where(low > 0, (sigma * low).sqrt(), 0.25 * sigma)
                sigma = torch.where(flat, wider, torch.where(steep, narrower, sigma))
                d = drop(sigma)

            num = max(1, (3 * x.shape[0]) // 4)
            xh, log_wh = _half_range_rule(num)
            xh = xh.to(device=f.device, dtype=f.dtype).reshape(num, 1, *([1] * f.dim()))  # num x 1 x J x ...
            log_wh = log_wh.to(device=f.device, dtype=f.dtype).reshape(xh.shape)
            nodes = (mode + sign * math.sqrt(2.0) * sigma * xh).reshape(2 * num, *f.shape)  # 2num x J x ...
            log_jac = (log_wh + xh.square() + torch.log(math.sqrt(2.0) * sigma)).reshape(2 * num, *f.shape)
        log_prior = -0.5 * ((nodes - means) / sd).square() - torch.log(sd) - 0.5 * math.log(2.0 * math.pi)
        return (log_func(nodes) + log_prior + log_jac).logsumexp(0), found
