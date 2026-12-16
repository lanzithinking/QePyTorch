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


def mixing_gauss_rule(dist: Any, num_nodes: int = 16) -> Optional[Tuple[Tensor, Tensor]]:
    r"""
    A Gauss rule for the mixing law of a consistent q-exponential distribution `dist`
    (:class:`~qpytorch.distributions.MultivariateQExponential` or :class:`~qpytorch.distributions.QExponential`).

    :return: `None` if the mixing law is degenerate (:math:`\xi\equiv1`, the Gaussian case); otherwise nodes
        :math:`\xi_j` and weights :math:`w_j` of shape `num_nodes x ...`, where `...` broadcasts against
        `dist.mean` (right-aligned), so that :math:`\mathbb E[h(\xi)]\approx\sum_j w_j h(\xi_j)`.
    """
    from ..distributions import MultivariateQExponential

    if not _uses_mixing(dist):
        return None
    xi, log_w = dist.mixing.gauss_rule(num_nodes)  # mixing batch_shape x J
    xi, w = xi.movedim(-1, 0), log_w.exp().movedim(-1, 0)
    if isinstance(dist, MultivariateQExponential):  # the tilt is per batch: append the event dimensions
        trailing = (1,) * len(dist.event_shape)
        xi, w = xi.reshape(*xi.shape, *trailing), w.reshape(*w.shape, *trailing)
    dtype = dist.mean.dtype
    return xi.to(dtype), w.to(dtype)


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

    def forward(self, func: Callable[[Tensor], Tensor], dists: Any) -> Tensor:
        rule = mixing_gauss_rule(dists, self.num_mixing_nodes)
        if rule is None:
            return super().forward(func, dists)
        xi, w = rule
        means, variances = dists.mean, dists.variance
        num_dims = max(means.dim(), xi.dim() - 1)
        xi, w = _left_pad(xi, num_dims).unsqueeze(0), _left_pad(w, num_dims).unsqueeze(0)  # 1 x J x ...
        locations = self.locations.to(means).reshape(-1, 1, *([1] * num_dims))  # K x 1 x ...
        shifted_locs = torch.sqrt(2.0 * variances / xi) * locations + means
        values = func(shifted_locs)
        weights = self.weights.to(values).reshape(-1, *([1] * (values.dim() - 1)))
        w = w.reshape(*w.shape, *([1] * (values.dim() - w.dim())))
        return (values * weights * w).sum((0, 1)) / math.sqrt(math.pi)

    def log_forward(self, log_func: Callable[[Tensor], Tensor], dists: Any, adaptive: bool = True) -> Tensor:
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
        differences in inference mode (where autograd is not available).
        """
        rule = mixing_gauss_rule(dists, self.num_mixing_nodes)
        means, variances = dists.mean, dists.variance
        if rule is None:
            xi = torch.ones(1, dtype=means.dtype, device=means.device)
            log_w = torch.zeros(1, dtype=means.dtype, device=means.device)
        else:
            xi, w = rule
            log_w = w.clamp_min(1e-300).log()
        num_dims = max(means.dim(), xi.dim() - 1)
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
        with torch.no_grad():
            m, s = means.detach().unsqueeze(0), sd.detach()  # 1 x J x ...
            prior = values.detach() - 0.5 * ((x * math.sqrt(2.0)) ** 2)
            start = prior.argmax(0, keepdim=True)
            f = (m + math.sqrt(2.0) * s * x).expand(prior.shape).gather(0, start).squeeze(0)  # J x ...
            m, s = m.squeeze(0).expand(f.shape), s.squeeze(0).expand(f.shape)
            curv = -1.0 / s.square()
            tol = max(1e-10, 32.0 * torch.finfo(f.dtype).eps)
            for _ in range(steps):
                if inference:  # central differences at a step of 1e-3 of the current scale
                    d = 1e-3 * (-curv).rsqrt()
                    lower, centre, upper = log_func(f - d), log_func(f), log_func(f + d)
                    g, h = (upper - lower) / (2.0 * d), (upper - 2.0 * centre + lower) / d.square()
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
