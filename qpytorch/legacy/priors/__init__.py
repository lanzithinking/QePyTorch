#!/usr/bin/env python3

"""Priors of the legacy Q-EP (QPyTorch v0.2). Other names resolve to :mod:`qpytorch.priors`."""

from __future__ import annotations

from .._namespace import mirror as _mirror
from .qep_priors import MultivariateQExponentialPrior, QExponentialPrior

__all__ = ["QExponentialPrior", "MultivariateQExponentialPrior"]

__getattr__, __dir__ = _mirror(__name__, "qpytorch.priors")
