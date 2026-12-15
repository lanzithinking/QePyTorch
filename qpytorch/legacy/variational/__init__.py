#!/usr/bin/env python3

"""
Variational distributions of the legacy Q-EP (QPyTorch v0.2). Other names, such as the variational strategies,
resolve to :mod:`qpytorch.variational`.
"""

from __future__ import annotations

from .._namespace import mirror as _mirror
from .variational_distribution import (
    CholeskyVariationalDistribution,
    DeltaVariationalDistribution,
    MeanFieldVariationalDistribution,
    NaturalVariationalDistribution,
    TrilNaturalVariationalDistribution,
)

__all__ = [
    "CholeskyVariationalDistribution",
    "DeltaVariationalDistribution",
    "MeanFieldVariationalDistribution",
    "NaturalVariationalDistribution",
    "TrilNaturalVariationalDistribution",
]

__getattr__, __dir__ = _mirror(__name__, "qpytorch.variational")
