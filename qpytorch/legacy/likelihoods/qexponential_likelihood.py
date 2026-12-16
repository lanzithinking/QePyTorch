#!/usr/bin/env python3

r"""
Likelihoods for the **legacy** Q-exponential process (Li et al., NeurIPS 2023).

These classes keep the behaviour of QPyTorch v0.2: the noise and the marginals are
:class:`qpytorch.legacy.distributions.QExponential` /
:class:`qpytorch.legacy.distributions.MultivariateQExponential` distributions, and the expected
log-likelihood is the lower bound of v0.2. The likelihoods of the same names in :mod:`qpytorch.likelihoods`
implement the consistent Q-EP.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from linear_operator.operators import DiagLinearOperator, MaskedLinearOperator
from torch import Tensor

from ... import settings
from ...likelihoods import qexponential_likelihood as consistent
from ...distributions._observed import observed_covariance_mask, select_observed, warn_legacy_reduced_data
from ..distributions import MultivariateQExponential, QExponential

__all__ = [
    "_QExponentialLikelihoodBase",
    "QExponentialLikelihood",
    "QExponentialLikelihoodWithMissingObs",
    "FixedNoiseQExponentialLikelihood",
    "QExponentialDirichletClassificationLikelihood",
]


def _legacy_class(function_dist: Any) -> type:
    return (
        function_dist.__class__
        if isinstance(function_dist, MultivariateQExponential)
        else MultivariateQExponential
    )


class _QExponentialLikelihoodBase(consistent._QExponentialLikelihoodBase):
    """
    Base class for legacy Q-Exponential likelihoods (legacy Q-EP of Li et al., 2023), supporting general
    heteroskedastic noise models. The noise is a legacy q-exponential random variable that is *added* to the
    legacy Q-EP, and the marginal is again taken to be a legacy q-exponential distribution.
    """

    def expected_log_prob(
        self, target: Tensor, input: MultivariateQExponential, *params: Any, **kwargs: Any
    ) -> Tensor:
        noise = self._shaped_noise_covar(input.mean.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        # Potentially reshape the noise to deal with the multitask case
        noise = noise.view(*noise.shape[:-1], *input.event_shape)

        # Handle NaN values if enabled
        nan_policy = settings.observation_nan_policy.value()
        if nan_policy == "mask":
            observed = settings.observation_nan_policy._get_observed(target, input.event_shape)
            warn_legacy_reduced_data(input.power, observed)
            flat = observed_covariance_mask(input, observed)
            noise = select_observed(noise, input, observed)
            target = select_observed(target, input, observed)
            input = MultivariateQExponential(
                mean=select_observed(input.mean, input, observed),
                covariance_matrix=MaskedLinearOperator(input.lazy_covariance_matrix, flat, flat),
                power=input.power,
            )
        elif nan_policy == "fill":
            missing = torch.isnan(target)
            target = settings.observation_nan_policy._fill_tensor(target)

        mean, variance, power = input.mean, input.variance, self.power
        trace_plus_inv_quad_form = ((target - mean).square() + variance) / noise  # <r>
        res = noise.log() + math.log(2 * math.pi)

        if nan_policy == "fill":
            trace_plus_inv_quad_form = trace_plus_inv_quad_form * ~missing

        # Do appropriate summation for multitask QExponential likelihoods
        num_event_dim = len(input.event_shape)
        if num_event_dim > 1 and self.miu:
            res = res.sum(list(range(-1, -num_event_dim, -1)))
            trace_plus_inv_quad_form = trace_plus_inv_quad_form.sum(list(range(-1, -num_event_dim, -1)))

        res = res + trace_plus_inv_quad_form ** (power / 2.0)
        res = res.mul(-0.5)
        if power != 2:
            # exact value is intractable; only lower bound is provided.
            res += 0.5 * (power / 2.0 - 1) * trace_plus_inv_quad_form.log() * (
                torch.tensor(input.event_shape[-1:-num_event_dim:-1]).prod() if self.miu else 1.0
            ) + torch.log(power / 2.0)

        if num_event_dim > 1 and not self.miu:
            res = res.sum(list(range(-1, -num_event_dim, -1)))

        if "reduction" in kwargs:
            res = getattr(res, kwargs.pop("reduction"))()

        return res

    def forward(self, function_samples: Tensor, *params: Any, **kwargs: Any) -> QExponential:
        noise = self._shaped_noise_covar(function_samples.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        return QExponential(function_samples, noise.sqrt(), self.power)

    def log_marginal(
        self, observations: Tensor, function_dist: MultivariateQExponential, *params: Any, **kwargs: Any
    ) -> Tensor:
        marginal = self.marginal(function_dist, *params, **kwargs)

        # Handle NaN values if enabled
        nan_policy = settings.observation_nan_policy.value()
        if nan_policy == "mask":
            observed = settings.observation_nan_policy._get_observed(observations, marginal.event_shape)
            warn_legacy_reduced_data(marginal.power, observed)
            flat = observed_covariance_mask(marginal, observed)
            observations = select_observed(observations, marginal, observed)
            marginal = MultivariateQExponential(
                mean=select_observed(marginal.mean, marginal, observed),
                covariance_matrix=MaskedLinearOperator(marginal.lazy_covariance_matrix, flat, flat),
                power=marginal.power,
            )
        elif nan_policy == "fill":
            missing = torch.isnan(observations)
            observations = settings.observation_nan_policy._fill_tensor(observations)

        if self.miu:
            if type(marginal) is MultivariateQExponential:
                marginal = marginal.to_data_uncorrelated_dist()
            else:
                marginal.lazy_covariance_matrix = DiagLinearOperator(
                    marginal.lazy_covariance_matrix.diagonal(dim1=-1, dim2=-2)
                )
            res = marginal.log_prob(observations) / marginal.event_shape[0]
        else:
            # We're making everything conditionally independent
            indep_dist = QExponential(marginal.mean, marginal.variance.clamp_min(1e-8).sqrt(), marginal.power)
            res = indep_dist.log_prob(observations)

        if nan_policy == "fill":
            res = res * ~missing

        # Do appropriate summation for multitask QExponential likelihoods
        num_event_dim = len(marginal.event_shape)
        if num_event_dim > 1 and not self.miu:
            res = res.sum(list(range(-1, -num_event_dim, -1)))
        return res

    def marginal(
        self, function_dist: MultivariateQExponential, *params: Any, **kwargs: Any
    ) -> MultivariateQExponential:
        mean, covar = function_dist.mean, function_dist.lazy_covariance_matrix
        noise_covar = self._shaped_noise_covar(mean.shape, *params, **kwargs)
        full_covar = covar + noise_covar
        return _legacy_class(function_dist)(mean, full_covar, self.power)


class QExponentialLikelihood(consistent.QExponentialLikelihood, _QExponentialLikelihoodBase):
    r"""
    The standard likelihood for regression with the **legacy** Q-EP (Li et al., 2023).
    Assumes a standard homoskedastic noise model:

    .. math::
        p(y \mid f) = f + \epsilon, \quad \epsilon \sim \textrm{legacy q-ED} (0, \sigma^2)

    where :math:`\sigma^2` is a noise parameter. The marginal :math:`p(\mathbf y)` is taken to be a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential`, and the expected log-likelihood is the
    lower bound used in QPyTorch v0.2.

    .. note::
        This likelihood can be used for exact or approximate inference.

    .. note::
        With missing targets under :class:`~qpytorch.settings.observation_nan_policy` ``'mask'`` and
        :math:`q \neq 2`, the expected log-likelihood and the marginal log density use the legacy law of the observed
        coordinates, as in QPyTorch v0.2. This is a reduced-data approximation, not the marginal of the legacy law of
        all the targets (the legacy laws are not the marginals of one another), and it comes with a
        :class:`~qpytorch.utils.warnings.QEPInputWarning`. The consistent
        :class:`qpytorch.likelihoods.QExponentialLikelihood` gives the exact likelihood of the observed targets.

    :param noise_prior: Prior for noise parameter :math:`\sigma^2`.
    :param noise_constraint: Constraint for noise parameter :math:`\sigma^2`.
    :param batch_shape: The batch shape of the learned noise parameter (default: []).
    :param kwargs: power (default: 2.0), miu (default: False).

    :ivar torch.Tensor noise: :math:`\sigma^2` parameter (noise)
    """


class QExponentialLikelihoodWithMissingObs(consistent.QExponentialLikelihoodWithMissingObs, _QExponentialLikelihoodBase):
    r"""
    The legacy Q-EP likelihood for regression with support for missing values (deprecated in favor of
    :class:`qpytorch.settings.observation_nan_policy`). See :class:`QExponentialLikelihood`.
    """


class FixedNoiseQExponentialLikelihood(consistent.FixedNoiseQExponentialLikelihood, _QExponentialLikelihoodBase):
    r"""
    A legacy Q-EP likelihood (Li et al., 2023) that assumes fixed heteroscedastic noise.
    See :class:`qpytorch.likelihoods.FixedNoiseQExponentialLikelihood` for the arguments.

    :param noise: Known observation noise (variance) for each training example.
    :param learn_additional_noise: Set to true if you additionally want to learn added diagonal noise.
    :param batch_shape: The batch shape of the learned noise parameter (default []) if
        :obj:`learn_additional_noise=True`.
    """


class QExponentialDirichletClassificationLikelihood(
    consistent.QExponentialDirichletClassificationLikelihood, _QExponentialLikelihoodBase
):
    r"""
    A legacy Q-EP classification likelihood that treats the labels as regression targets with fixed
    heteroscedastic noise (Milios et al., NeurIPS 2018). See
    :class:`qpytorch.likelihoods.QExponentialDirichletClassificationLikelihood` for the arguments.
    """
