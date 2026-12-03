#!/usr/bin/env python3

r"""
Multitask likelihoods for the **legacy** Q-exponential process (Li et al., NeurIPS 2023), as in QPyTorch v0.2.
The consistent versions are in :mod:`qpytorch.likelihoods.multitask_qexponential_likelihood`.
"""

from __future__ import annotations

from typing import Any

from torch import Tensor

from ..distributions import base_distributions, LegacyMultitaskMultivariateQExponential, LegacyQExponential
from ..lazy import LazyEvaluatedKernelTensor
from .legacy_qexponential_likelihood import _LegacyQExponentialLikelihoodBase
from .multitask_qexponential_likelihood import (
    _MultitaskQExponentialLikelihoodBase,
    MultitaskFixedNoiseQExponentialLikelihood,
    MultitaskQExponentialDirichletClassificationLikelihood,
    MultitaskQExponentialLikelihood,
)

__all__ = [
    "_LegacyMultitaskQExponentialLikelihoodBase",
    "LegacyMultitaskQExponentialLikelihood",
    "LegacyMultitaskFixedNoiseQExponentialLikelihood",
    "LegacyMultitaskQExponentialDirichletClassificationLikelihood",
]


class _LegacyMultitaskQExponentialLikelihoodBase(_MultitaskQExponentialLikelihoodBase, _LegacyQExponentialLikelihoodBase):
    r"""
    Base class for multi-task likelihoods of the legacy Q-EP, supporting general heteroskedastic noise models.
    See :class:`~qpytorch.likelihoods.multitask_qexponential_likelihood._MultitaskQExponentialLikelihoodBase`.
    """

    def marginal(
        self, function_dist: LegacyMultitaskMultivariateQExponential, *params: Any, **kwargs: Any
    ) -> LegacyMultitaskMultivariateQExponential:  # pyre-ignore[14]
        r"""
        Adds the task noises to the covariance matrix of the supplied legacy multitask distribution; the result
        is taken to be a :obj:`~qpytorch.distributions.LegacyMultitaskMultivariateQExponential` with the power of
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
            if isinstance(function_dist, LegacyMultitaskMultivariateQExponential)
            else LegacyMultitaskMultivariateQExponential
        )
        return dist_class(mean, covar, power, interleaved=function_dist._interleaved)

    def forward(self, function_samples: Tensor, *params: Any, **kwargs: Any) -> LegacyQExponential:
        noise = self._shaped_noise_covar(function_samples.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        noise = noise.reshape(*noise.shape[:-1], *function_samples.shape[-2:])
        return base_distributions.Independent(LegacyQExponential(function_samples, noise.sqrt(), self.power), 1)


class LegacyMultitaskQExponentialLikelihood(MultitaskQExponentialLikelihood, _LegacyMultitaskQExponentialLikelihoodBase):
    r"""
    The multitask likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`~qpytorch.likelihoods.MultitaskQExponentialLikelihood` for the arguments.
    """


class LegacyMultitaskFixedNoiseQExponentialLikelihood(
    MultitaskFixedNoiseQExponentialLikelihood, _LegacyMultitaskQExponentialLikelihoodBase
):
    r"""
    The multitask fixed-noise likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`~qpytorch.likelihoods.MultitaskFixedNoiseQExponentialLikelihood` for the arguments.
    """


class LegacyMultitaskQExponentialDirichletClassificationLikelihood(
    MultitaskQExponentialDirichletClassificationLikelihood, _LegacyMultitaskQExponentialLikelihoodBase
):
    r"""
    The multitask Dirichlet classification likelihood of the legacy Q-EP (Li et al., 2023).
    See :class:`~qpytorch.likelihoods.MultitaskQExponentialDirichletClassificationLikelihood` for the arguments.
    """
