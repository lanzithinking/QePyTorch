#!/usr/bin/env python3

from __future__ import annotations

from linear_operator.utils.warnings import NumericalWarning


class GPInputWarning(UserWarning):
    """
    Warning thrown when a GP model receives an unexpected input.
    For example, when an :obj:`~gpytorch.models.ExactGP` in eval mode receives the training data as input.
    """


class QEPInputWarning(UserWarning):
    """
    Warning thrown when a QEP model receives an unexpected input.
    For example, when an :obj:`~qpytorch.models.ExactQEP` in eval mode receives the training data as input.
    """

    pass


class OldVersionWarning(UserWarning):
    """
    Warning thrown when loading a saved model from an outdated version of GPyTorch/QPyTorch.
    """


__all__ = [
    "GPInputWarning",
    "QEPInputWarning",
    "OldVersionWarning",
    "NumericalWarning",
]
