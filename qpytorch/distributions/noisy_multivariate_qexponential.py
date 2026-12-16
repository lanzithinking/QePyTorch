#!/usr/bin/env python3

r"""
The law of :math:`\mathbf y=\mathbf f+\boldsymbol\varepsilon` for a consistent q-exponential :math:`\mathbf f` and
Gaussian noise :math:`\boldsymbol\varepsilon` independent of :math:`\mathbf f` (and of its mixing variable): the
predictive law of :class:`~qpytorch.likelihoods.GaussianLikelihood` for a consistent Q-EP input.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
from linear_operator import to_dense
from torch import Tensor
from torch.distributions import Distribution

from .multivariate_qexponential import MultivariateQExponential
from .qexponential_mixing import _DTYPE, _S_MAX, _log_density_table, _log_p, _posterior_nodes

_NUM_NODES = 256  # nodes in log(xi) of the log density (trapezoid rule on the window of the posterior of xi)
_WINDOW_DROP = 40.0  # the window: where the log posterior density of log(xi) is within this of its maximum


class _NodeGaussianLogDensity(torch.autograd.Function):
    r"""
    :math:`\log\mathcal N(\mathbf y;\boldsymbol\mu,\mathbf C/\xi_j+\mathbf D)` at nodes :math:`\xi_j` (`... x J`, no
    gradient) for `diff` :math:`=\mathbf y-\boldsymbol\mu` (`... x N`), `C` (`... x N x N`) and the noise variances
    `D` (`... x N`), from one eigendecomposition of :math:`\mathbf D^{-1/2}\mathbf C\mathbf D^{-1/2}=\mathbf V
    \boldsymbol\Lambda\mathbf V^\top`. The gradients are those of the Gaussian log density at each node, assembled in
    the eigenbasis, so that they do not involve the derivatives of the eigenvectors (undefined for repeated
    eigenvalues).
    """

    @staticmethod
    def forward(ctx, diff: Tensor, C: Tensor, D: Tensor, xi: Tensor) -> Tensor:
        w = D.rsqrt()
        lam, V = torch.linalg.eigh(w.unsqueeze(-1) * C * w.unsqueeze(-2))
        lam = lam.clamp_min(0.0)
        t = (V.mT @ (w * diff).unsqueeze(-1)).squeeze(-1)  # ... x N
        a = 1.0 / (lam.unsqueeze(-2) / xi.unsqueeze(-1) + 1.0)  # ... x J x N: eigenvalues of D^{1/2} S_j^{-1} D^{1/2}
        logdet = D.log().sum(-1, keepdim=True) - a.log().sum(-1)
        quad = (a * t.unsqueeze(-2).square()).sum(-1)
        ctx.save_for_backward(w, V, t, a, xi, lam)
        return -0.5 * (quad + logdet + diff.shape[-1] * math.log(2 * math.pi))

    @staticmethod
    def backward(ctx, g: Tensor):
        w, V, t, a, xi, lam = ctx.saved_tensors
        B = w.unsqueeze(-1) * V  # S_j^{-1} = B diag(a_j) B'
        u = a * t.unsqueeze(-2)  # ... x J x N: B' S_j^{-1} (y - mu) = a_j * t
        gu = g.unsqueeze(-1) * u
        grad_diff = -(B @ gu.sum(-2).unsqueeze(-1)).squeeze(-1)
        # d/dS_j of the log density: (S_j^{-1} r r' S_j^{-1} - S_j^{-1}) / 2, with S_j = C / xi_j + D
        gx = g / xi
        inner_c = 0.5 * (u.mT @ (gx.unsqueeze(-1) * u) - torch.diag_embed((gx.unsqueeze(-1) * a).sum(-2)))
        grad_C = B @ inner_c @ B.mT
        inner_d = 0.5 * (u.mT @ (g.unsqueeze(-1) * u) - torch.diag_embed((g.unsqueeze(-1) * a).sum(-2)))
        grad_D = ((B @ inner_d) * B).sum(-1)
        return grad_diff, grad_C, grad_D, None


class NoisyMultivariateQExponential(Distribution):
    r"""
    The law of :math:`\mathbf y=\mathbf f+\boldsymbol\varepsilon` with :math:`\mathbf f` a consistent q-exponential
    vector (:class:`~qpytorch.distributions.MultivariateQExponential` with mean :math:`\boldsymbol\mu`, scale matrix
    :math:`\mathbf C` and mixing law :math:`F_q^{(\nu,\rho)}`) and
    :math:`\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\mathbf D)` independent of :math:`\mathbf f`, with
    :math:`\mathbf D` diagonal: given the mixing variable,
    :math:`\mathbf y\mid\xi\sim\mathcal N(\boldsymbol\mu,\mathbf C/\xi+\mathbf D)`. It is the predictive law of
    :class:`~qpytorch.likelihoods.GaussianLikelihood` for a consistent Q-EP input; it is not itself a consistent Q-EP
    (the noise does not scale with :math:`\xi`).

    `covariance_matrix`, `variance` and `stddev` are those of :math:`\mathbf y`
    (:math:`\mathbb E[\xi^{-1}]\mathbf C+\mathbf D`), and :meth:`confidence_region` is two standard deviations about the
    mean. :meth:`log_prob` integrates over :math:`s=\log\xi` by the trapezoid rule on the window of the posterior of
    :math:`s` given the value (accurate also for many coordinates, where that posterior is narrow); it is
    differentiable in the mean, the scale matrix, the noise and the mixing law.

    :param function_dist: The law of :math:`\mathbf f` (batch shape `...`, event shape `N`).
    :param noise: The noise variances (`... x N`).
    """

    has_rsample = True

    def __init__(self, function_dist: MultivariateQExponential, noise: Tensor, validate_args: bool = False):
        self.function_dist = function_dist
        self.noise = noise.expand(function_dist.mean.shape)
        super().__init__(function_dist.batch_shape, function_dist.event_shape, validate_args=False)

    # ---------------------------------------------------------------- moments
    @property
    def mean(self) -> Tensor:
        return self.function_dist.mean

    @property
    def variance(self) -> Tensor:
        return self.function_dist.variance * self.function_dist.rescalor.square() + self.noise

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    @property
    def covariance_matrix(self) -> Tensor:
        C = to_dense(self.function_dist.lazy_covariance_matrix)
        return C * self.function_dist.rescalor.square().unsqueeze(-1) + torch.diag_embed(self.noise)

    @property
    def mixing_kwargs(self) -> dict:
        raise TypeError(
            "Gaussian noise that does not scale with the mixing variable (GaussianLikelihood) leaves no exact "
            "consistent Q-EP posterior: for exact inference with a consistent Q-EP prior (q < 2), use "
            "QExponentialLikelihood; GaussianLikelihood suits variational inference."
        )

    def confidence_region(self) -> Tuple[Tensor, Tensor]:
        """Two standard deviations below and above the mean."""
        std2 = self.stddev.mul(2)
        return self.mean.sub(std2), self.mean.add(std2)

    # ---------------------------------------------------------------- sampling
    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        sample_shape = torch.Size(sample_shape)
        xi = self.function_dist.sample_mixing(sample_shape)
        f = self.function_dist.rsample(sample_shape, mixing_samples=xi)
        eps = torch.randn(f.shape, dtype=f.dtype, device=f.device)
        return f + eps * self.noise.sqrt()

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape)

    # ---------------------------------------------------------------- density
    def log_prob(self, value: Tensor) -> Tensor:
        r""":math:`\log\int\mathcal N(\mathbf y;\boldsymbol\mu,\mathbf C/\xi+\mathbf D)\,F_q^{(\nu,\rho)}(d\xi)`."""
        fd = self.function_dist
        if fd.is_gaussian:
            C = to_dense(fd.lazy_covariance_matrix) + torch.diag_embed(self.noise)
            return torch.distributions.MultivariateNormal(fd.mean, C).log_prob(value)
        diff = value - fd.mean  # sample_shape x batch_shape x N
        shape = diff.shape[:-1]
        C = to_dense(fd.lazy_covariance_matrix).expand(*shape, *diff.shape[-1:] * 2)
        D = self.noise.expand(diff.shape)
        nu, rho = fd.nu.expand(fd.batch_shape).expand(shape), fd.rho.expand(fd.batch_shape).expand(shape)
        s = self._nodes(diff.detach(), C.detach(), D.detach(), nu.detach(), rho.detach())  # ... x J
        # the mixing law at the nodes: log p(s) + nu s / 2 - rho e^s / 2 - log M_nu(rho) + log ds (trapezoid)
        q = fd.power.to(_DTYPE)
        log_ds = torch.log(s[..., 1:2] - s[..., :1]) + torch.zeros_like(s)
        log_ds[..., 0] -= math.log(2.0)
        log_ds[..., -1] -= math.log(2.0)
        log_norm = fd.mixing.log_normalizer().to(_DTYPE).expand(fd.batch_shape).expand(shape)
        log_w = (
            _log_p(s, q)
            + 0.5 * nu.to(_DTYPE).unsqueeze(-1) * s
            - 0.5 * rho.to(_DTYPE).unsqueeze(-1) * torch.exp(s.clamp_max(_S_MAX))
            - log_norm.unsqueeze(-1)
            + log_ds
        )
        dt = diff.dtype
        log_lik = _NodeGaussianLogDensity.apply(diff.to(_DTYPE), C.to(_DTYPE), D.to(_DTYPE), torch.exp(s))
        return torch.logsumexp(log_w + log_lik, dim=-1).to(dt)

    def _nodes(self, diff: Tensor, C: Tensor, D: Tensor, nu: Tensor, rho: Tensor) -> Tensor:
        """The nodes in log(xi) (`... x J`), each row on the window of the posterior of log(xi) given its value."""
        q = float(self.function_dist.power)
        table = _log_density_table(q, diff.device)
        w = D.rsqrt().to(_DTYPE)
        lam, V = torch.linalg.eigh((w.unsqueeze(-1) * C.to(_DTYPE) * w.unsqueeze(-2)))
        lam = lam.clamp_min(0.0)
        t2 = (V.mT @ (w * diff.to(_DTYPE)).unsqueeze(-1)).squeeze(-1).square()
        flat = diff.shape[:-1].numel()
        lam, t2 = lam.reshape(flat, -1), t2.reshape(flat, -1)
        nu, rho = nu.reshape(flat).tolist(), rho.reshape(flat).tolist()
        rows = []
        for i in range(flat):

            def log_post(v: Tensor, i=i) -> Tensor:
                v = v.to(_DTYPE)
                a = lam[i] * torch.exp(-v).unsqueeze(-1) + 1.0
                tilt = 0.5 * nu[i] * v - 0.5 * rho[i] * torch.exp(v.clamp_max(_S_MAX))
                return table(v) + tilt - 0.5 * (a.log() + t2[i] / a).sum(-1)

            nodes, _ = _posterior_nodes(log_post, q, _NUM_NODES, _WINDOW_DROP, _DTYPE, diff.device)
            rows.append(nodes)
        return torch.stack(rows).reshape(*diff.shape[:-1], -1)

    def __repr__(self) -> str:
        return f"NoisyMultivariateQExponential(event_shape: {self.event_shape}, batch_shape: {self.batch_shape})"
