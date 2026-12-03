#!/usr/bin/env python3

r"""
KL divergence added loss term for variational QEPLVM models.

For the consistent Q-EP the variational distribution :math:`q(\mathbf X)` of the latent variables is Gaussian
(as in the Bayesian GP-LVM) and the prior :math:`p(\mathbf X)` is a consistent q-exponential distribution. Since
:math:`p(\mathbf x)=|2\pi\boldsymbol\Sigma|^{-1/2}M_d(r)` and :math:`\log M_d(r)` is convex in
:math:`r=(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)`, Jensen's inequality gives
the upper bound

.. math::
    \mathrm{KL}(q\Vert p) \le -\mathbb H[q] + \frac12\log|2\pi\boldsymbol\Sigma| - \log M_d\big(\mathbb E_q r\big),
    \qquad \mathbb E_q r = (\mathbf m-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf m-\boldsymbol\mu)
    + \mathrm{tr}(\boldsymbol\Sigma^{-1}\mathbf S),

so the ELBO stays a lower bound. With the prior :math:`\mathrm{vec}(\mathbf X)\sim\mathrm{cq\text{-}ED}_{NQ}(\mathbf 0,
\mathbf I)` this is the prior term :math:`\log g_{NQ}(\mathrm{tr}(\boldsymbol\mu^\top\boldsymbol\mu)+\sum_n
\mathrm{tr}\,\mathbf S_n)` of the collapsed bound of the Bayesian cQEP-LVM; for :math:`q=2` it is the exact KL.
"""

from __future__ import annotations

import math
from typing import Union

import torch
from torch import Tensor
from torch.distributions import kl_divergence, MultivariateNormal as TMultivariateNormal, Normal

from gpytorch.mlls.added_loss_term import AddedLossTerm

from ..distributions import MultivariateQExponential, QExponential
from ..distributions.qexponential_mixing import log_M

__all__ = ["KLQExponentialAddedLossTerm", "gaussian_qexponential_kl_bound"]


def gaussian_qexponential_kl_bound(
    q_x: Union[Normal, TMultivariateNormal], p_x: Union[QExponential, MultivariateQExponential]
) -> Tensor:
    r"""
    Upper bound (exact for :math:`q=2`) of :math:`\mathrm{KL}(q\Vert p)` for a Gaussian :math:`q` and a consistent
    q-exponential :math:`p` (see :mod:`qpytorch.mlls.kl_qexponential_added_loss_term`).

    * If `p_x` is a :class:`~qpytorch.distributions.QExponential` (each element has its own mixing variable),
      `q_x` is a :class:`~torch.distributions.Normal` that broadcasts against it, and the bound is elementwise.
    * If `p_x` is a :class:`~qpytorch.distributions.MultivariateQExponential` with event size :math:`d`
      (the elements of an event share the mixing variable), `q_x` is either a
      :class:`~torch.distributions.MultivariateNormal` with event size :math:`d`, or a
      :class:`~torch.distributions.Normal` whose elements are read as `... x d` events (e.g. an `n x Q` latent
      variable against a prior on :math:`\mathrm{vec}(\mathbf X)` with :math:`d=nQ`, or on the rows with
      :math:`d=Q`); the bound is per event.
    """
    if isinstance(p_x, QExponential):
        r = ((q_x.mean - p_x.loc).square() + q_x.variance) / p_x.scale.square()
        res = -q_x.entropy() + 0.5 * torch.log(2 * math.pi * p_x.scale.square())
        if p_x.is_gaussian:
            return res + 0.5 * r
        mixing = p_x.mixing
        log_ratio = log_M(mixing.power, mixing.nu + 1, mixing.rho + r) - log_M(mixing.power, mixing.nu, mixing.rho)
        return res - log_ratio.to(res.dtype)

    if isinstance(p_x, MultivariateQExponential):
        d = p_x.event_shape[-1]
        covar = p_x.covariance_matrix
        chol = torch.linalg.cholesky(covar)
        precision = torch.cholesky_inverse(chol)
        logdet = 2 * chol.diagonal(dim1=-1, dim2=-2).log().sum(-1)
        if isinstance(q_x, Normal):
            m = q_x.mean.reshape(-1, d)
            entropy = q_x.entropy().reshape(-1, d).sum(-1)
            trace = (precision.diagonal(dim1=-1, dim2=-2) * q_x.variance.reshape(-1, d)).sum(-1)
        else:
            m, entropy = q_x.mean, q_x.entropy()
            trace = (precision * q_x.covariance_matrix).sum((-1, -2))
        diff = m - p_x.loc
        r = (diff.unsqueeze(-2) @ precision @ diff.unsqueeze(-1)).squeeze(-1).squeeze(-1) + trace
        res = -entropy + 0.5 * (d * math.log(2 * math.pi) + logdet)
        if p_x.is_gaussian:
            return res + 0.5 * r
        nu, rho = p_x.nu, p_x.rho
        log_ratio = log_M(p_x.power, nu + d, rho + r) - log_M(p_x.power, nu, rho)
        return res - log_ratio.to(res.dtype)

    raise TypeError(f"Expected a consistent q-exponential prior, got {p_x.__class__.__name__}.")


class KLQExponentialAddedLossTerm(AddedLossTerm):
    r"""
    This class is used by variational QEPLVM models.
    It adds the KL divergence between the variational distribution and the prior of the latent variables,
    scaled by the size of the data and the number of output dimensions.

    .. math::

        D_\text{KL} \left( q(\mathbf x) \Vert p(\mathbf x) \right)

    For a Gaussian :math:`q(\mathbf x)` and a consistent q-exponential prior, the KL divergence is replaced by the
    upper bound of :func:`gaussian_qexponential_kl_bound` (exact for :math:`q=2`); otherwise (e.g. for the legacy
    Q-EP) it is :func:`torch.distributions.kl_divergence`.

    :param q_x: The variational distribution :math:`q(\mathbf x)`.
    :param p_x: The prior :math:`p(\mathbf x)`.
    :param n: Size of the latent space.
    :param data_dim: Dimensionality of the :math:`\mathbf Y` values.
    """

    def __init__(self, q_x, p_x, n: int, data_dim: int):
        super().__init__()
        self.q_x = q_x
        self.p_x = p_x
        self.n = n
        self.data_dim = data_dim

    def loss(self):
        if isinstance(self.q_x, (Normal, TMultivariateNormal)) and isinstance(
            self.p_x, (QExponential, MultivariateQExponential)
        ):
            kl = gaussian_qexponential_kl_bound(self.q_x, self.p_x)
        else:
            kl = kl_divergence(self.q_x, self.p_x)
        kl_per_point = kl.sum() / self.n  # scalar
        # inside the forward method of variational ELBO,
        # the added loss terms are expanded (using add_) to take the same
        # shape as the log_lik term (has shape data_dim)
        # so they can be added together. Hence, we divide by data_dim to avoid
        # overcounting the kl term
        return kl_per_point / self.data_dim
