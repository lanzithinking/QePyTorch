#!/usr/bin/env python3

from __future__ import annotations

from typing import Union
import torch

from ..distributions import MultivariateNormal, MultivariateQExponential
from ..distributions.qexponential_mixing import log_M
from ..likelihoods import (
    GaussianLikelihood,
    MultitaskGaussianLikelihood,
    MultitaskQExponentialLikelihood,
    QExponentialLikelihood,
)
from ..legacy.likelihoods import _QExponentialLikelihoodBase as _LegacyQExponentialLikelihoodBase
from gpytorch.mlls.added_loss_term import AddedLossTerm


class InducingPointKernelAddedLossTerm(AddedLossTerm):
    r"""
    An added loss term that computes the additional "regularization trace term" of the SGPR (SQEPR) objective function.

    .. math::
        Gaussian: -\frac{1}{2 \sigma^2} \text{Tr} \left( \mathbf K_{\mathbf X \mathbf X} - \mathbf Q \right)
    .. math::
        Q-Exponential: \frac{d}{2}\left(-\log\sigma^2 +\left(\frac{q}{2}-1\right)\log r\right) -\frac{1}{2}r^{\frac{q}{2}}, 
        r = \frac{1}{\sigma^2}\text{Tr} \left( \mathbf K_{\mathbf X \mathbf X} - \mathbf Q \right)


    where :math:`\mathbf Q = \mathbf K_{\mathbf X \mathbf Z} \mathbf K_{\mathbf Z \mathbf Z}^{-1}
    \mathbf K_{\mathbf Z \mathbf X}` is the Nystrom approximation of :math:`\mathbf K_{\mathbf X \mathbf X}`
    given by inducing points :math:`\mathbf Z`, :math:`\sigma^2` is the observational noise
    of the Gaussian (Q-Exponential) likelihood, and :math:`d` is the dimensions being summed over, 
    i.e. :math:`N` for likelihood or :math:`ND` for multi-task likelihood.

    See `Titsias, 2009`_, Eq. 9 for more more information.

    :param prior_dist: A multivariate normal :math:`\mathcal N ( \mathbf 0, \mathbf K_{\mathbf X \mathbf X} )`
        or q-exponential :math:`\mathcal Q ( \mathbf 0, \mathbf K_{\mathbf X \mathbf X} )`
        with covariance matrix :math:`\mathbf K_{\mathbf X \mathbf X}`.
    :param variational_dist: A multivariate normal :math:`\mathcal N ( \mathbf 0, \mathbf Q)`
        or or q-exponential :math:`\mathcal Q ( \mathbf 0, \mathbf Q)`
        with covariance matrix :math:`\mathbf Q = \mathbf K_{\mathbf X \mathbf Z}
        \mathbf K_{\mathbf Z \mathbf Z}^{-1} \mathbf K_{\mathbf Z \mathbf X}`.
    :param likelihood: The Gaussian (QExponential) likelihood with observational noise :math:`\sigma^2`.

    .. _Titsias, 2009:
        https://proceedings.mlr.press/v9/titsias10a/titsias10a.pdf
    """

    def __init__(
        self, prior_dist: Union[MultivariateNormal, MultivariateQExponential], 
        variational_dist: Union[MultivariateNormal, MultivariateQExponential], 
        likelihood: Union[GaussianLikelihood, QExponentialLikelihood],
    ):
        self.prior_dist = prior_dist
        self.variational_dist = variational_dist
        self.likelihood = likelihood

    def loss(self, *params) -> torch.Tensor:
        prior_covar = self.prior_dist.lazy_covariance_matrix
        variational_covar = self.variational_dist.lazy_covariance_matrix
        diag = prior_covar.diagonal(dim1=-1, dim2=-2) - variational_covar.diagonal(dim1=-1, dim2=-2)
        shape = prior_covar.shape[:-1]
        if isinstance(self.likelihood, (MultitaskGaussianLikelihood, MultitaskQExponentialLikelihood)):
            shape = torch.Size([*shape, 1])
            diag = diag.unsqueeze(-1)
        noise_diag = self.likelihood._shaped_noise_covar(shape, *params).diagonal(dim1=-1, dim2=-2)
        if isinstance(self.likelihood, (MultitaskGaussianLikelihood, MultitaskQExponentialLikelihood)):
            noise_diag = noise_diag.reshape(*shape[:-1], -1)
            r = (diag / noise_diag).sum(dim=[-1, -2])
        else:
            r = (diag / noise_diag).sum(dim=-1)
        if isinstance(self.likelihood, _LegacyQExponentialLikelihoodBase):
            # legacy Q-EP (Li et al., 2023)
            power = self.likelihood.power
            res = -0.5 * r ** (power / 2.0)
            if power != 2:
                res += -0.5 * noise_diag.log().sum() + torch.tensor(noise_diag.shape[-2:]).prod() / 2.0 * (
                    power / 2.0 - 1
                ) * r.log()
            return res
        marginal, target = getattr(self, "_marginal", None), getattr(self, "_target", None)
        if (
            isinstance(marginal, MultivariateQExponential)
            and not marginal.is_gaussian
            and target is not None
        ):
            # consistent Q-EP: p(y | xi) >= N(y; 0, (Q + s^2 I)/xi) exp(-xi r / 2) for every xi, and integrating over
            # xi gives log p(y) >= log q-ED(y; 0, Q + s^2 I) + log M_{nu+N}(rho + r_y + r) - log M_{nu+N}(rho + r_y)
            diff = (target - marginal.mean).reshape(*marginal.batch_shape, -1)
            r_y = marginal.lazy_covariance_matrix.inv_quad(diff.unsqueeze(-1))
            num = marginal.event_shape.numel()
            nu, rho = marginal.nu + num, marginal.rho
            res = log_M(marginal.power, nu, rho + r_y + r) - log_M(marginal.power, nu, rho + r_y)
            return res.to(r.dtype)
        return -0.5 * r

    def set_marginal(self, marginal: Union[MultivariateNormal, MultivariateQExponential], target: torch.Tensor) -> None:
        r"""
        Store the marginal :math:`p(\mathbf y)` of the (inducing point) model and the targets, which the bound of the
        consistent Q-EP needs (called by :class:`~qpytorch.mlls.ExactMarginalLogLikelihood`).
        """
        self._marginal = marginal
        self._target = target
