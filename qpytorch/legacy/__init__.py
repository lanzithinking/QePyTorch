#!/usr/bin/env python3

r"""
The legacy Q-exponential process (Q-EP) of Li et al. (NeurIPS 2023), as implemented in QPyTorch v0.2.

Since v0.3 the Q-EP classes of :mod:`qpytorch` implement the *consistent* Q-EP, a Gaussian scale mixture whose
finite-dimensional distributions fit together into a genuine stochastic process. The legacy Q-EP is kept here, with
no plan to retire it, to reproduce published results and for comparison. :mod:`qpytorch.legacy` mirrors the layout of
:mod:`qpytorch`, and its classes keep the names of their consistent counterparts:

* :mod:`qpytorch.legacy.distributions`: ``QExponential``, ``MultivariateQExponential``,
  ``MultitaskMultivariateQExponential``
* :mod:`qpytorch.legacy.likelihoods`: ``QExponentialLikelihood``, ``FixedNoiseQExponentialLikelihood``,
  ``MultitaskQExponentialLikelihood``, ``HadamardQExponentialLikelihood``, ...
* :mod:`qpytorch.legacy.priors`: ``QExponentialPrior``, ``MultivariateQExponentialPrior``
* :mod:`qpytorch.legacy.variational`: ``CholeskyVariationalDistribution``, ``MeanFieldVariationalDistribution``,
  ``NaturalVariationalDistribution``, ``TrilNaturalVariationalDistribution``, ``DeltaVariationalDistribution``
* :mod:`qpytorch.legacy.kernels`: ``QExponentialSymmetrizedKLKernel``

Any other name resolves to the object of the same name in :mod:`qpytorch` (for example
``qpytorch.legacy.models is qpytorch.models`` and ``qpytorch.legacy.likelihoods.GaussianLikelihood is
qpytorch.likelihoods.GaussianLikelihood``): the models, marginal log likelihoods and variational strategies are shared,
and they act on the legacy or the consistent Q-EP according to the distributions and likelihoods they are given. One
namespace therefore selects the version of a whole model::

    qep = qpytorch.legacy if legacy else qpytorch
    likelihood = qep.likelihoods.QExponentialLikelihood(power=torch.tensor(1.0))
    variational_distribution = qep.variational.CholeskyVariationalDistribution(num_inducing, power=likelihood.power)
"""

from __future__ import annotations

import importlib as _importlib
import typing as _typing

from ._namespace import mirror as _mirror

if _typing.TYPE_CHECKING:  # pragma: no cover
    from . import distributions, kernels, likelihoods, priors, variational

# The subpackages are imported on first use: qpytorch imports qpytorch.legacy.distributions and
# qpytorch.legacy.likelihoods while it is itself being imported.
_SUBPACKAGES = ("distributions", "kernels", "likelihoods", "priors", "variational")
_mirror_getattr, _mirror_dir = _mirror(__name__, "qpytorch")

__all__ = list(_SUBPACKAGES)


def __getattr__(name: str):
    if name in _SUBPACKAGES:
        return _importlib.import_module(f"{__name__}.{name}")
    return _mirror_getattr(name)


def __dir__():
    return sorted(set(_mirror_dir()) | set(_SUBPACKAGES))
