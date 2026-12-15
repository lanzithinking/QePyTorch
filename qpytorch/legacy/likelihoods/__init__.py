#!/usr/bin/env python3

"""Likelihoods of the legacy Q-EP (QPyTorch v0.2). Other names resolve to :mod:`qpytorch.likelihoods`."""

from __future__ import annotations

from .._namespace import mirror as _mirror
from .qexponential_likelihood import (
    _QExponentialLikelihoodBase,
    FixedNoiseQExponentialLikelihood,
    QExponentialDirichletClassificationLikelihood,
    QExponentialLikelihood,
    QExponentialLikelihoodWithMissingObs,
)
from .hadamard_qexponential_likelihood import HadamardQExponentialLikelihood
from .multitask_qexponential_likelihood import (
    _MultitaskQExponentialLikelihoodBase,
    MultitaskFixedNoiseQExponentialLikelihood,
    MultitaskQExponentialDirichletClassificationLikelihood,
    MultitaskQExponentialLikelihood,
)

__all__ = [
    "_QExponentialLikelihoodBase",
    "_MultitaskQExponentialLikelihoodBase",
    "QExponentialLikelihood",
    "QExponentialLikelihoodWithMissingObs",
    "FixedNoiseQExponentialLikelihood",
    "QExponentialDirichletClassificationLikelihood",
    "HadamardQExponentialLikelihood",
    "MultitaskQExponentialLikelihood",
    "MultitaskFixedNoiseQExponentialLikelihood",
    "MultitaskQExponentialDirichletClassificationLikelihood",
]

__getattr__, __dir__ = _mirror(__name__, "qpytorch.likelihoods")
