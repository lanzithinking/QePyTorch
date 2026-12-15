#!/usr/bin/env python3

r"""
Variational distributions of the **legacy** Q-exponential process (Li et al., NeurIPS 2023), as in QPyTorch v0.2.

They are the variational distributions of the same names in :mod:`qpytorch.variational`, except that
:math:`q(\mathbf u)` is a :class:`qpytorch.legacy.distributions.MultivariateQExponential` (with the `power` they are
given) instead of the tilted consistent :class:`qpytorch.distributions.MultivariateQExponential`, with no mixing
variable. With them, the variational strategies use the legacy prior :math:`p(\mathbf u)` and the legacy KL
divergence, and their outputs are legacy q-exponential distributions.
"""

from __future__ import annotations

from ... import variational as consistent

__all__ = [
    "CholeskyVariationalDistribution",
    "DeltaVariationalDistribution",
    "MeanFieldVariationalDistribution",
    "NaturalVariationalDistribution",
    "TrilNaturalVariationalDistribution",
]


class CholeskyVariationalDistribution(consistent.CholeskyVariationalDistribution):
    r"""
    :class:`qpytorch.variational.CholeskyVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential` with a full covariance matrix.
    """

    _legacy = True


class DeltaVariationalDistribution(consistent.DeltaVariationalDistribution):
    r"""
    :class:`qpytorch.variational.DeltaVariationalDistribution` for the legacy Q-EP: a point mass at the variational
    mean (MAP inference), with no mixing variable.
    """

    _legacy = True


class MeanFieldVariationalDistribution(consistent.MeanFieldVariationalDistribution):
    r"""
    :class:`qpytorch.variational.MeanFieldVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential` with a diagonal covariance matrix.
    """

    _legacy = True


class NaturalVariationalDistribution(consistent.NaturalVariationalDistribution):
    r"""
    :class:`qpytorch.variational.NaturalVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential` parameterized by natural parameters.
    """

    _legacy = True


class TrilNaturalVariationalDistribution(consistent.TrilNaturalVariationalDistribution):
    r"""
    :class:`qpytorch.variational.TrilNaturalVariationalDistribution` for the legacy Q-EP: :math:`q(\mathbf u)` is a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential` parameterized by natural parameters.
    """

    _legacy = True
