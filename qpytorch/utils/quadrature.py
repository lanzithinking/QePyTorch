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
    if not _uses_mixing(dist):
        return None
    # in double precision, rounded once to `dtype` (a half-precision law would round its nodes before)
    xi, log_w = dist.mixing.gauss_rule(num_nodes, dtype=torch.float64)  # mixing batch_shape x J
    xi, w = xi.movedim(-1, 0), log_w.exp().movedim(-1, 0)
    trailing = _event_trailing(dist)  # the tilt is per batch: append the event dimensions
    xi, w = xi.reshape(*xi.shape, *trailing), w.reshape(*w.shape, *trailing)
    dtype = dist.mean.dtype if dtype is None else dtype
    return xi.to(dtype), w.to(dtype)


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
        dimensions), so that the quadrature dimensions stay ahead of them.
        """
        rule = mixing_gauss_rule(dists, self.num_mixing_nodes)
        means, variances = dists.mean, dists.variance
        if rule is None:
            if num_dims is None or num_dims <= means.dim():
                return super().forward(func, dists)
            locations = self.locations.to(means).reshape(-1, *([1] * num_dims))  # K x 1 ... (Gauss-Hermite)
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
        integrand is narrow or far in a tail of the marginal), the Gauss-Hermite rule is centred at the mode of the
        integrand, with the Laplace scale (adaptive Gauss-Hermite quadrature; the nodes are placed without gradient,
        the gradient flows through the log density of the marginal at the nodes and through `log_func`). The other
        entries keep the plain rule. The mode is found with derivatives of `log_func` by autograd, or by central
        differences in inference mode (where autograd is not available), in double precision where `log_func` accepts
        it. `num_dims`: as in :meth:`forward`.
        """
        rule = mixing_gauss_rule(dists, self.num_mixing_nodes)
        means, variances = dists.mean, dists.variance
        if rule is None:
            xi = torch.ones(1, dtype=means.dtype, device=means.device)
            log_w = torch.zeros(1, dtype=means.dtype, device=means.device)
        else:
            xi, w = rule
            log_w = w.clamp_min(1e-300).log()
        num_dims = max(means.dim(), xi.dim() - 1, num_dims or 0)
        xi, log_w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(log_w, num_dims).unsqueeze(0)  # 1 x J x ...
        x = self.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
        log_h = self.weights.to(means).log().reshape(x.shape) - 0.5 * math.log(math.pi)
        sd = torch.sqrt(variances / xi)  # 1 x J x ...
        values = log_func(sd * math.sqrt(2.0) * x + means)
        terms = values + log_h + log_w
        if adaptive:
            with torch.no_grad():
                inner = terms - log_w
                share = torch.exp(inner - inner.logsumexp(0, keepdim=True)).amax(0)
                k = inner.argmax(0)
                edge = (k == 0) | (k == x.shape[0] - 1)
                limit = 1.35 * float(self.weights.max()) / math.sqrt(math.pi)
                poor = (share > limit) | edge  # J x ...
            if bool(poor.any()):
                adapted = self._adaptive_terms(log_func, means, sd, x, log_h, log_w, values, poor)
                terms = torch.where(poor, adapted, terms)
        return terms.logsumexp(0).logsumexp(0)

    @staticmethod
    def _adaptive_terms(log_func, means, sd, x, log_h, log_w, values, poor: Tensor, steps: int = 30) -> Tensor:
        r"""
        The log terms of the Gauss-Hermite rule centred at the mode :math:`\mu_*` of
        :math:`\phi(f)=\text{log\_func}(f)+\log\mathcal N(f;m,s^2)` with the scale
        :math:`\tau=(-\phi''(\mu_*))^{-1/2}`: :math:`\log h_k/\sqrt\pi+\text{log\_func}(f_k)+\log\mathcal N(f_k;m,s^2)
        -\log\mathcal N(f_k;\mu_*,\tau^2)` at :math:`f_k=\mu_*+\sqrt2\tau x_k`. The mode is found by safeguarded
        Newton steps from the best node of the plain rule, until they are below a few units of the precision for the
        entries `poor` (the only ones used).
        """
        inference = torch.is_inference_mode_enabled()
        if inference:  # differences in double precision where log_func accepts it (not lost to rounding)
            try:
                with torch.no_grad():
                    probe = log_func(values.new_zeros(values.shape[1:], dtype=torch.float64))
                wide = probe.dtype == torch.float64
            except (RuntimeError, TypeError, ValueError):
                wide = False
        with torch.no_grad():
            m, s = means.detach().unsqueeze(0), sd.detach()  # 1 x J x ...
            prior = values.detach() - 0.5 * ((x * math.sqrt(2.0)) ** 2)
            start = prior.argmax(0, keepdim=True)
            f = (m + math.sqrt(2.0) * s * x).expand(prior.shape).gather(0, start).squeeze(0)  # J x ...
            m, s = m.squeeze(0).expand(f.shape), s.squeeze(0).expand(f.shape)
            curv = -1.0 / s.square()
            tol = max(1e-10, 32.0 * torch.finfo(f.dtype).eps)
            for _ in range(steps):
                if inference:  # central differences at a step of 1e-3 of the current scale (in double precision)
                    fw = f.to(torch.float64) if wide else f
                    d = 1e-3 * (-curv).to(fw.dtype).rsqrt()
                    lower, centre, upper = log_func(fw - d), log_func(fw), log_func(fw + d)
                    g = ((upper - lower) / (2.0 * d)).to(f.dtype)
                    h = ((upper - 2.0 * centre + lower) / d.square()).to(f.dtype)
                else:
                    with torch.enable_grad():
                        v = f.clone().requires_grad_(True)
                        (g,) = torch.autograd.grad(log_func(v).sum(), v, create_graph=True)
                        if g.requires_grad:
                            (h,) = torch.autograd.grad(g.sum(), v)
                        else:  # log_func linear in f
                            h = torch.zeros_like(g)
                g, h = g.detach() - (f - m) / s.square(), h.detach() - 1.0 / s.square()
                ok = torch.isfinite(g) & torch.isfinite(h) & (h < 0)
                curv = torch.where(ok, h, -1.0 / s.square())
                step = (-g / curv).clamp(-10.0 * s, 10.0 * s)
                step = torch.where(torch.isfinite(step), step, torch.zeros_like(step))
                f = f + step
                if bool(((step.abs() <= tol * (s + f.abs())) | ~poor).all()):
                    break
            tau = (-curv).rsqrt()
            mode = f
        nodes = mode.unsqueeze(0) + math.sqrt(2.0) * tau.unsqueeze(0) * x  # K x J x ...
        log_prior = -0.5 * ((nodes - means) / sd).square() - torch.log(sd) - 0.5 * math.log(2.0 * math.pi)
        log_proposal = -x.square() - torch.log(tau).unsqueeze(0) - 0.5 * math.log(2.0 * math.pi)
        return log_func(nodes) + log_prior - log_proposal + log_h + log_w
