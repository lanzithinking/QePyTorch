#!/usr/bin/env python3

"""Distributions of the legacy Q-EP (QPyTorch v0.2). Other names resolve to :mod:`qpytorch.distributions`."""

from __future__ import annotations

from .._namespace import mirror as _mirror
from .qexponential import QExponential
from .multivariate_qexponential import MultivariateQExponential
from .multitask_multivariate_qexponential import MultitaskMultivariateQExponential

__all__ = ["QExponential", "MultivariateQExponential", "MultitaskMultivariateQExponential"]

__getattr__, __dir__ = _mirror(__name__, "qpytorch.distributions")
