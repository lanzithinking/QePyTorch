#!/usr/bin/env python3

r"""
Variational distributions of the **legacy** Q-exponential process (Li et al., NeurIPS 2023), as in QPyTorch v0.2.

They are the variational distributions without the ``Legacy`` prefix whose :math:`q(\mathbf u)` is a
:class:`~qpytorch.distributions.LegacyMultivariateQExponential` (with the `power` they are given) instead of the
tilted consistent :class:`~qpytorch.distributions.MultivariateQExponential`. With them, the variational strategies
use the legacy prior :math:`p(\mathbf u)` and the legacy KL divergence, and their outputs are legacy
q-exponential distributions.
"""

from __future__ import annotations

from .cholesky_variational_distribution import CholeskyVariationalDistribution
from .mean_field_variational_distribution import MeanFieldVariationalDistribution
from .natural_variational_distribution import NaturalVariationalDistribution
from .tril_natural_variational_distribution import TrilNaturalVariationalDistribution

__all__ = [
    "LegacyCholeskyVariationalDistribution",
    "LegacyMeanFieldVariationalDistribution",
    "LegacyNaturalVariationalDistribution",
    "LegacyTrilNaturalVariationalDistribution",
]


class LegacyCholeskyVariationalDistribution(CholeskyVariationalDistribution):
    r"""
    :class:`~qpytorch.variational.CholeskyVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`~qpytorch.distributions.LegacyMultivariateQExponential` with a full covariance matrix.
    """

    _legacy = True


class LegacyMeanFieldVariationalDistribution(MeanFieldVariationalDistribution):
    r"""
    :class:`~qpytorch.variational.MeanFieldVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`~qpytorch.distributions.LegacyMultivariateQExponential` with a diagonal covariance matrix.
    """

    _legacy = True


class LegacyNaturalVariationalDistribution(NaturalVariationalDistribution):
    r"""
    :class:`~qpytorch.variational.NaturalVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`~qpytorch.distributions.LegacyMultivariateQExponential` parameterized by natural parameters.
    """

    _legacy = True


class LegacyTrilNaturalVariationalDistribution(TrilNaturalVariationalDistribution):
    r"""
    :class:`~qpytorch.variational.TrilNaturalVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`~qpytorch.distributions.LegacyMultivariateQExponential` parameterized by natural parameters.
    """

    _legacy = True
