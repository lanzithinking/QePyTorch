#!/usr/bin/env python3

from __future__ import annotations

import pyro
import torch



def _marginal_function_dist(function_dist):
    r"""
    The (independent) univariate marginals of `function_dist`, as a Pyro distribution: Normal for a
    MultivariateNormal, :class:`~qpytorch.distributions.QExponential` (with the mixing law, including any tilt, of
    `function_dist`) for a consistent MultivariateQExponential, and
    :class:`qpytorch.legacy.distributions.QExponential` for a legacy one.
    """
    from ...distributions import MultivariateQExponential
    from ...legacy.distributions import (
        MultivariateQExponential as LegacyMultivariateQExponential,
        QExponential as LegacyQExponential,
    )

    num_event_dims = len(function_dist.event_shape) - 1
    if isinstance(function_dist, MultivariateQExponential):
        marginal = function_dist.to_marginal_dist()
    elif isinstance(function_dist, LegacyMultivariateQExponential):
        marginal = LegacyQExponential(
            loc=function_dist.mean, scale=function_dist.stddev, power=function_dist.power
        )
    else:
        marginal = pyro.distributions.Normal(loc=function_dist.mean, scale=function_dist.stddev)
    return marginal.to_event(num_event_dims)


class _PyroMixin:
    def pyro_guide(self, input, beta=1.0, name_prefix=""):
        # Inducing values q(u)
        with pyro.poutine.scale(scale=beta):
            variational_distribution = self.variational_strategy.variational_distribution
            variational_distribution = variational_distribution.to_event(len(variational_distribution.batch_shape))
            pyro.sample(name_prefix + ".u", variational_distribution)

        # Draw samples from q(f)
        function_dist = self(input, prior=False)
        function_dist = _marginal_function_dist(function_dist)
        return function_dist.mask(False)

    def pyro_model(self, input, beta=1.0, name_prefix=""):
        # Inducing values p(u)
        with pyro.poutine.scale(scale=beta):
            prior_distribution = self.variational_strategy.prior_distribution
            prior_distribution = prior_distribution.to_event(len(prior_distribution.batch_shape))
            u_samples = pyro.sample(name_prefix + ".u", prior_distribution)

        # Include term for QPyTorch priors
        log_prior = torch.tensor(0.0, dtype=u_samples.dtype, device=u_samples.device)
        for _, module, prior, closure, _ in self.named_priors():
            log_prior.add_(prior.log_prob(closure(module)).sum())
        pyro.factor(name_prefix + ".log_prior", log_prior)

        # Include factor for added loss terms
        added_loss = torch.tensor(0.0, dtype=u_samples.dtype, device=u_samples.device)
        for added_loss_term in self.added_loss_terms():
            added_loss.add_(added_loss_term.loss())
        pyro.factor(name_prefix + ".added_loss", added_loss)

        # Draw samples from p(f)
        function_dist = self(input, prior=True)
        function_dist = _marginal_function_dist(function_dist)
        return function_dist.mask(False)
