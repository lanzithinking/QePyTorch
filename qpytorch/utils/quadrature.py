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
