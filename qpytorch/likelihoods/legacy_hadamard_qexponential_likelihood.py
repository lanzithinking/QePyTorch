#!/usr/bin/env python3

r"""
Hadamard (task-indexed) likelihood for the **legacy** Q-exponential process (Li et al., NeurIPS 2023), as in
QPyTorch v0.2. The consistent version is :class:`~qpytorch.likelihoods.HadamardQExponentialLikelihood`.
"""

from __future__ import annotations

from typing import Any

import torch

from ..distributions import LegacyMultivariateQExponential, LegacyQExponential
from .hadamard_qexponential_likelihood import HadamardQExponentialLikelihood
from .legacy_qexponential_likelihood import _LegacyQExponentialLikelihoodBase

__all__ = ["LegacyHadamardQExponentialLikelihood"]


class LegacyHadamardQExponentialLikelihood(HadamardQExponentialLikelihood, _LegacyQExponentialLikelihoodBase):
    r"""
    Likelihood of the legacy Q-EP for input-wise homoskedastic and task-wise heteroskedastic noise.
    See :class:`~qpytorch.likelihoods.HadamardQExponentialLikelihood` for the arguments.
    """

    def forward(self, function_samples: torch.Tensor, *params: Any, **kwargs: Any) -> LegacyQExponential:
        noise = self._shaped_noise_covar(function_samples.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        return LegacyQExponential(function_samples, noise.sqrt(), power=self.power)

    def marginal(
        self, function_dist: LegacyMultivariateQExponential, *params: Any, **kwargs: Any
    ) -> LegacyMultivariateQExponential:
        mean, covar = function_dist.mean, function_dist.lazy_covariance_matrix
        noise_covar = self._shaped_noise_covar(mean.shape, *params, **kwargs)
        full_covar = covar + noise_covar
        dist_class = (
            function_dist.__class__
            if isinstance(function_dist, LegacyMultivariateQExponential)
            else LegacyMultivariateQExponential
        )
        return dist_class(mean, full_covar, power=function_dist.power)
