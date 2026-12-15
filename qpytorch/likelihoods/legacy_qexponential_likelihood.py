#!/usr/bin/env python3

"""
Deprecated module: the legacy Q-EP moved to :mod:`qpytorch.legacy.likelihoods` in QPyTorch 0.3. This module only
resolves the names it had (with a :class:`DeprecationWarning`), so that objects pickled before the move can still be
loaded.
"""

from ..legacy._namespace import moved_module

__getattr__ = moved_module(
    __name__,
    "qpytorch.legacy.likelihoods.qexponential_likelihood",
    [
        "_LegacyQExponentialLikelihoodBase",
        "LegacyQExponentialLikelihood",
        "LegacyQExponentialLikelihoodWithMissingObs",
        "LegacyFixedNoiseQExponentialLikelihood",
        "LegacyQExponentialDirichletClassificationLikelihood",
    ],
)
