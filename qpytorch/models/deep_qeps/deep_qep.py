#!/usr/bin/env python3

from __future__ import annotations

import warnings

import torch
from linear_operator.operators import BlockDiagLinearOperator

from ... import settings
from ...distributions import MultitaskMultivariateNormal, MultitaskMultivariateQExponential, MultivariateQExponential
from ...legacy.distributions import (
    MultitaskMultivariateQExponential as LegacyMultitaskMultivariateQExponential,
    MultivariateQExponential as LegacyMultivariateQExponential,
    QExponential as LegacyQExponential,
)
from ...distributions.multitask_multivariate_qexponential import _tilt_without_dim
from ...likelihoods import Likelihood
from ..approximate_qep import ApproximateQEP
from ..qep import QEP


def _sample_layer_outputs(inputs, rescale: bool = False):
    r"""
    Samples of the outputs of a hidden layer, given its (multitask) output distribution.

    For the consistent Q-EP the layer is a GP given its mixing variable :math:`\xi_\ell`, which is shared by all the
    data and all the outputs of the layer: draw :math:`\xi_\ell\sim q(\xi_\ell)` (one per sample, by inverting the
    quadrature CDF, with implicit reparameterization gradients) and then the conditionally Gaussian marginals
    :math:`h=m+\sqrt{v/\xi_\ell}\,z`. For the legacy Q-EP the marginals are sampled independently from legacy
    univariate q-exponential distributions (as in QPyTorch v0.2).
    """
    if isinstance(inputs, LegacyMultitaskMultivariateQExponential):
        return LegacyQExponential(loc=inputs.mean, scale=inputs.variance.sqrt(), power=inputs.power).rsample(
            rescale=rescale
        )
    mean, variance = inputs.mean, inputs.variance
    eps = torch.randn_like(mean)
    if isinstance(inputs, MultivariateQExponential) and not inputs.is_gaussian:
        xi = inputs.sample_mixing()  # batch_shape: one mixing variable per sample, shared across n x h
        xi = xi.reshape(*xi.shape, *([1] * len(inputs.event_shape)))
        eps = eps / xi.sqrt()
        if rescale:
            eps = eps / inputs.rescalor.reshape(*inputs.rescalor.shape, *([1] * (mean.dim() - inputs.rescalor.dim())))
    return mean + variance.sqrt() * eps


def _to_multitask(output):
    """Turns the `... x h` batch output of a layer with `h` QEPs into an `... x n x h` multitask distribution."""
    mean = output.loc.transpose(-1, -2)
    covar = BlockDiagLinearOperator(output.lazy_covariance_matrix, block_dim=-3)
    if isinstance(output, LegacyMultivariateQExponential):
        return LegacyMultitaskMultivariateQExponential(mean, covar, power=output.power, interleaved=False)
    if isinstance(output, MultivariateQExponential):
        # the outputs of a layer share its mixing variable: the tilt must not vary along the output dimension
        nu, rho = _tilt_without_dim(output, -1)
        return MultitaskMultivariateQExponential(mean, covar, power=output.power, nu=nu, rho=rho, interleaved=False)
    return MultitaskMultivariateNormal(mean, covar, interleaved=False)


class _DeepQEPVariationalStrategy(object):
    def __init__(self, model):
        self.model = model

    @property
    def sub_variational_strategies(self):
        if not hasattr(self, "_sub_variational_strategies_memo"):
            self._sub_variational_strategies_memo = [
                module.variational_strategy for module in self.model.modules() if isinstance(module, ApproximateQEP)
            ]
        return self._sub_variational_strategies_memo

    def kl_divergence(self):
        return sum(strategy.kl_divergence().sum() for strategy in self.sub_variational_strategies)


class DeepQEPLayer(ApproximateQEP):
    r"""
    Represents a layer in a deep QEP where inference is performed via the doubly stochastic method of
    Salimbeni et al., 2017. Upon calling, instead of returning a variational distribution q(f), returns samples
    from the variational distribution.

    For the consistent Q-EP each layer is a multi-output Q-EP whose outputs share one mixing variable
    :math:`\xi_\ell` (use a variational distribution with a scalar mixing tilt, i.e. `mixing_batch_shape=[]`, the
    default); given :math:`\xi_\ell` the layer is a deep GP layer with amplitude :math:`1/\xi_\ell`, and samples of
    :math:`\xi_\ell\sim q(\xi_\ell)` are propagated through the following layers. With a legacy variational
    distribution (e.g. :class:`qpytorch.legacy.variational.CholeskyVariationalDistribution`) the layer is that of the
    legacy deep Q-EP (QPyTorch v0.2).

    See the documentation for __call__ below for more details below. Note that the behavior of __call__
    will change to be much more elegant with multiple batch dimensions; however, the interface doesn't really
    change.

    :param ~qpytorch.variational.VariationalStrategy variational_strategy: Strategy for
        changing q(u) -> q(f) (see other VI docs)
    :param int input_dims`: Dimensionality of input data expected by each QEP
    :param int output_dims: (default None) Number of QEPs in this layer, equivalent to
        output dimensionality. If set to `None`, then the output dimension will be squashed.

    Forward data through this hidden QEP layer. The output is a MultitaskMultivariateQExponential distribution
    (or MultivariateQExponential distribution is output_dims=None).

    If the input is >=2 dimensional Tensor (e.g. `n x d`), we pass the input through each hidden QEP,
    resulting in a `n x h` multitask Q-Exponential distribution (where all of the `h` tasks represent an
    output dimension and are independent from one another).  We then draw `s` samples from these Q-Exponentials,
    resulting in a `s x n x h` MultitaskMultivariateQExponential distribution.

    If the input is a >=3 dimensional Tensor, and the `are_samples=True` kwarg is set, then we assume that
    the outermost batch dimension is a samples dimension. The output will have the same number of samples.
    For example, a `s x b x n x d` input will result in a `s x b x n x h` MultitaskMultivariateQExponential distribution.

    The goal of these last two points is that if you have a tensor `x` that is `n x d`, then

        >>> hidden_qep2(hidden_qep(x))

    will just work, and return a tensor of size `s x n x h2`, where `h2` is the output dimensionality of
    hidden_qep2. In this way, hidden QEP layers are easily composable.
    """

    def __init__(self, variational_strategy, input_dims, output_dims):
        super(DeepQEPLayer, self).__init__(variational_strategy)
        self.input_dims = input_dims
        self.output_dims = output_dims

    def forward(self, x):
        raise NotImplementedError

    def __call__(self, inputs, are_samples=False, **kwargs):
        deterministic_inputs = not are_samples
        if isinstance(
            inputs,
            (MultitaskMultivariateQExponential, LegacyMultitaskMultivariateQExponential, MultitaskMultivariateNormal),
        ):
            inputs = _sample_layer_outputs(inputs, rescale=kwargs.pop("rescale", False))
            deterministic_inputs = False

        if settings.debug.on():
            if not torch.is_tensor(inputs):
                raise ValueError(
                    "`inputs` should either be a MultitaskMultivariateQExponential or a Tensor, got "
                    f"{inputs.__class__.__Name__}"
                )

            if inputs.size(-1) != self.input_dims:
                raise RuntimeError(
                    f"Input shape did not match self.input_dims. Got total feature dims [{inputs.size(-1)}],"
                    f" expected [{self.input_dims}]"
                )

        # Repeat the input for all possible outputs
        if self.output_dims is not None:
            inputs = inputs.unsqueeze(-3)
            inputs = inputs.expand(*inputs.shape[:-3], self.output_dims, *inputs.shape[-2:])

        # Now run samples through the QEP
        output = ApproximateQEP.__call__(self, inputs, **kwargs)
        if self.output_dims is not None:
            output = _to_multitask(output)

        # Maybe expand inputs?
        if deterministic_inputs:
            output = output.expand(torch.Size([settings.num_likelihood_samples.value()]) + output.batch_shape)

        return output


class DeepQEP(QEP):
    """
    A container module to build a DeepQEP.
    This module should contain :obj:`~qpytorch.models.deep_qeps.DeepQEPLayer`
    modules, and can also contain other modules as well.
    """

    def __init__(self):
        super().__init__()
        self.variational_strategy = _DeepQEPVariationalStrategy(self)

    def forward(self, x):
        raise NotImplementedError


class DeepLikelihood(Likelihood):
    """
    A wrapper to make a QPyTorch likelihood compatible with Deep QEPs

    Example:
        >>> deep_qexponential_likelihood = qpytorch.models.deep_qeps.DeepLikelihood(qpytorch.likelihood.QExponentialLikelihood)
    """

    def __init__(self, base_likelihood):
        super().__init__()
        warnings.warn(
            "DeepLikelihood is now deprecated. Use a standard likelihood in conjunction with a "
            "qpytorch.mlls.DeepApproximateMLL. See the DeepQEP example in our documentation.",
            DeprecationWarning,
        )
        self.base_likelihood = base_likelihood

    def expected_log_prob(self, observations, function_dist, *params, **kwargs):
        return self.base_likelihood.expected_log_prob(observations, function_dist, *params, **kwargs).mean(dim=0)

    def log_marginal(self, observations, function_dist, *params, **kwargs):
        return self.base_likelihood.log_marginal(observations, function_dist, *params, **kwargs).mean(dim=0)

    def forward(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self.base_likelihood.__call__(*args, **kwargs)
