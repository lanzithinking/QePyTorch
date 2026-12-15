#!/usr/bin/env python3

r"""
Multitask likelihoods for the **legacy** Q-exponential process (Li et al., NeurIPS 2023), as in QPyTorch v0.2.
The consistent versions are in :mod:`qpytorch.likelihoods.multitask_qexponential_likelihood`.
"""

from __future__ import annotations

from typing import Any

from torch import Tensor

from ...distributions import base_distributions
from ...lazy import LazyEvaluatedKernelTensor
from ...likelihoods import multitask_qexponential_likelihood as consistent
from ..distributions import MultitaskMultivariateQExponential, QExponential
from .qexponential_likelihood import _QExponentialLikelihoodBase

__all__ = [
    "_MultitaskQExponentialLikelihoodBase",
    "MultitaskQExponentialLikelihood",
    "MultitaskFixedNoiseQExponentialLikelihood",
    "MultitaskQExponentialDirichletClassificationLikelihood",
]


class _MultitaskQExponentialLikelihoodBase(consistent._MultitaskQExponentialLikelihoodBase, _QExponentialLikelihoodBase):
    r"""
    Base class for multi-task likelihoods of the legacy Q-EP, supporting general heteroskedastic noise models.
    See :class:`qpytorch.likelihoods.multitask_qexponential_likelihood._MultitaskQExponentialLikelihoodBase`.
    """

    def marginal(
        self, function_dist: MultitaskMultivariateQExponential, *params: Any, **kwargs: Any
    ) -> MultitaskMultivariateQExponential:  # pyre-ignore[14]
        r"""
        Adds the task noises to the covariance matrix of the supplied legacy multitask distribution; the result
        is taken to be a :obj:`~qpytorch.legacy.distributions.MultitaskMultivariateQExponential` with the power of
        `function_dist`.
        """
        mean, covar, power = function_dist.mean, function_dist.lazy_covariance_matrix, function_dist.power

        # ensure that sumKroneckerLT is actually called
        if isinstance(covar, LazyEvaluatedKernelTensor):
            covar = covar.evaluate_kernel()

        covar_kron_lt = self._shaped_noise_covar(
            mean.shape, add_noise=self.has_global_noise, interleaved=function_dist._interleaved
        )
        covar = covar + covar_kron_lt

        dist_class = (
            function_dist.__class__
            if isinstance(function_dist, MultitaskMultivariateQExponential)
            else MultitaskMultivariateQExponential
        )
        return dist_class(mean, covar, power, interleaved=function_dist._interleaved)

    def forward(self, function_samples: Tensor, *params: Any, **kwargs: Any) -> QExponential:
        noise = self._shaped_noise_covar(function_samples.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        noise = noise.reshape(*noise.shape[:-1], *function_samples.shape[-2:])
        return base_distributions.Independent(QExponential(function_samples, noise.sqrt(), self.power), 1)


class MultitaskQExponentialLikelihood(consistent.MultitaskQExponentialLikelihood, _MultitaskQExponentialLikelihoodBase):
    r"""
    The multitask likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`qpytorch.likelihoods.MultitaskQExponentialLikelihood` for the arguments.
    """


class MultitaskFixedNoiseQExponentialLikelihood(
    consistent.MultitaskFixedNoiseQExponentialLikelihood, _MultitaskQExponentialLikelihoodBase
):
    r"""
    The multitask fixed-noise likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`qpytorch.likelihoods.MultitaskFixedNoiseQExponentialLikelihood` for the arguments.
    """


class MultitaskQExponentialDirichletClassificationLikelihood(
    consistent.MultitaskQExponentialDirichletClassificationLikelihood, _MultitaskQExponentialLikelihoodBase
):
    r"""
    The multitask Dirichlet classification likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`qpytorch.likelihoods.MultitaskQExponentialDirichletClassificationLikelihood` for the arguments.
    """
