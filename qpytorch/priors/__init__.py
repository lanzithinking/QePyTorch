#!/usr/bin/env python3

from __future__ import annotations

from ..legacy._namespace import moved_to_legacy

from gpytorch.priors.horseshoe_prior import HorseshoePrior
from gpytorch.priors.lkj_prior import LKJCholeskyFactorPrior, LKJCovariancePrior, LKJPrior
from gpytorch.priors.prior import Prior
from gpytorch.priors.smoothed_box_prior import SmoothedBoxPrior
from gpytorch.priors.torch_priors import (
    GammaPrior,
    HalfCauchyPrior,
    HalfNormalPrior,
    LogNormalPrior,
    MultivariateNormalPrior,
    NormalPrior,
    UniformPrior,
)
from .qep_priors import (
    MultivariateQExponentialPrior,
    QExponentialPrior,
)

# from .wishart_prior import InverseWishartPrior, WishartPrior


__all__ = [
    "Prior",
    "GammaPrior",
    "HalfCauchyPrior",
    "HalfNormalPrior",
    "HorseshoePrior",
    "LKJPrior",
    "LKJCholeskyFactorPrior",
    "LKJCovariancePrior",
    "LogNormalPrior",
    "MultivariateNormalPrior",
    "MultivariateQExponentialPrior",
    "NormalPrior",
    "QExponentialPrior",
    "SmoothedBoxPrior",
    "UniformPrior",
    # "InverseWishartPrior",
    # "WishartPrior",
]

# The Legacy-prefixed names of the QPyTorch 0.3 development versions; the legacy Q-EP is in qpytorch.legacy.
__getattr__ = moved_to_legacy(
    __name__,
    (
        "LegacyQExponentialPrior",
        "LegacyMultivariateQExponentialPrior",
    ),
)
