#!/usr/bin/env python3

from __future__ import annotations

from gpytorch.distributions.distribution import Distribution
from gpytorch.distributions.multitask_multivariate_normal import MultitaskMultivariateNormal
from gpytorch.distributions.multivariate_normal import MultivariateNormal

# NOTE: the order matters (qpytorch.priors imports the distributions before Power is defined)
from .qexponential_mixing import LogMTable, QExponentialMixing, qexponential_kappa, sample_qexponential_mixing
from .qexponential import QExponential
from .multivariate_qexponential import MultivariateQExponential
from .multitask_multivariate_qexponential import MultitaskMultivariateQExponential
from .local_qexponential import LocalQExponential
from .legacy_qexponential import LegacyQExponential
from .legacy_multivariate_qexponential import LegacyMultivariateQExponential
from .legacy_multitask_multivariate_qexponential import LegacyMultitaskMultivariateQExponential
from .delta import Delta
from .power import Power

# Get the set of distributions from either PyTorch or Pyro
try:
    # If pyro is installed, use that set of base distributions
    import pyro.distributions as base_distributions
except ImportError:
    # Otherwise, use PyTorch
    import torch.distributions as base_distributions


__all__ = [
    "Delta",
    "QExponential",
    "Distribution",
    "MultivariateNormal",
    "MultitaskMultivariateNormal",
    "MultivariateQExponential",
    "MultitaskMultivariateQExponential",
    "QExponentialMixing",
    "LocalQExponential",
    "LogMTable",
    "LegacyQExponential",
    "LegacyMultivariateQExponential",
    "LegacyMultitaskMultivariateQExponential",
    "Power",
    "base_distributions",
    "qexponential_kappa",
    "sample_qexponential_mixing",
]
