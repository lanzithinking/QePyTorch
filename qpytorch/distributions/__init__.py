#!/usr/bin/env python3

from __future__ import annotations

from ..legacy._namespace import moved_to_legacy

from gpytorch.distributions.distribution import Distribution
from gpytorch.distributions.multitask_multivariate_normal import MultitaskMultivariateNormal
from gpytorch.distributions.multivariate_normal import MultivariateNormal

# NOTE: the order matters (qpytorch.priors imports the distributions before Power is defined)
from .qexponential_mixing import (
    LogMTable,
    QExponentialMixing,
    qexponential_kappa,
    qexponential_mixing_icdf,
    sample_qexponential_mixing,
)
from .qexponential import QExponential
from .multivariate_qexponential import MultivariateQExponential
from .multitask_multivariate_qexponential import MultitaskMultivariateQExponential
from .noisy_multivariate_qexponential import NoisyMultivariateQExponential
from .local_qexponential import LocalQExponential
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
    "NoisyMultivariateQExponential",
    "QExponentialMixing",
    "LocalQExponential",
    "LogMTable",
    "Power",
    "base_distributions",
    "qexponential_kappa",
    "sample_qexponential_mixing",
    "qexponential_mixing_icdf",
]

# The Legacy-prefixed names of the QPyTorch 0.3 development versions; the legacy Q-EP is in qpytorch.legacy.
__getattr__ = moved_to_legacy(
    __name__,
    (
        "LegacyQExponential",
        "LegacyMultivariateQExponential",
        "LegacyMultitaskMultivariateQExponential",
    ),
)
