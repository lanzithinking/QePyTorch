#!/usr/bin/env python3

r"""
Selecting the observed coordinates of a (multitask) distribution under `observation_nan_policy('mask')`.

The mask of the observed values has the event shape (`n` or `n x t`). The covariance of a multitask distribution
is ordered interleaved (`interleaved=True`, row-major in `n x t`) or task-major (`interleaved=False`, row-major in
`t x n`). The mean, the targets and the covariance must be selected in the same order.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor
from torch.distributions import Distribution

from ..utils.warnings import QEPInputWarning


def _task_major(dist: Distribution, observed: Tensor) -> bool:
    return observed.dim() > 1 and not getattr(dist, "_interleaved", True)


def observed_covariance_mask(dist: Distribution, observed: Tensor) -> Tensor:
    r"""The mask of the observed coordinates over the flattened event, in the order of the covariance of `dist`."""
    return (observed.mT if _task_major(dist, observed) else observed).reshape(-1)


def select_observed(values: Tensor, dist: Distribution, observed: Tensor) -> Tensor:
    r"""
    The entries of `values` (`... x event_shape`, e.g. the mean or the targets) at the observed coordinates,
    flattened in the order of the covariance of `dist`.
    """
    if _task_major(dist, observed):
        return values.mT[..., observed.mT]
    return values[..., observed]


def warn_legacy_reduced_data(power: Tensor, observed: Tensor) -> None:
    r"""
    Warn that with missing targets the legacy Q-EP (:math:`q \neq 2`) is evaluated with the legacy law of the observed
    coordinates: a reduced-data approximation, since the legacy laws are not the marginals of one another.
    """
    if bool(observed.all()) or not bool((torch.as_tensor(power) != 2).any()):
        return
    warnings.warn(
        "With missing targets (observation_nan_policy('mask')), the legacy Q-EP with power != 2 evaluates the legacy "
        "law of the observed coordinates: a reduced-data approximation, not the marginal of the legacy law of all "
        "the targets (the legacy laws are not consistent). The consistent Q-EP (qpytorch.distributions) gives the "
        "exact likelihood of the observed targets.",
        QEPInputWarning,
        stacklevel=3,
    )
