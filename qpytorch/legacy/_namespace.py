#!/usr/bin/env python3

"""Module-level ``__getattr__`` and ``__dir__`` that let :mod:`qpytorch.legacy` mirror :mod:`qpytorch`."""

from __future__ import annotations

import importlib
import sys
import warnings
from typing import Callable, Iterable, Tuple


def mirror(name: str, base: str) -> Tuple[Callable, Callable]:
    """
    ``__getattr__`` and ``__dir__`` for the legacy namespace ``name``: a name that it does not define is looked up in
    the module ``base``, so that, e.g., ``qpytorch.legacy.likelihoods.GaussianLikelihood`` is
    ``qpytorch.likelihoods.GaussianLikelihood``.
    """

    def _mirrored(attr: str) -> bool:
        return not attr.startswith("__") and not attr.startswith("Legacy")

    def __getattr__(attr: str):
        if _mirrored(attr):
            try:
                return getattr(importlib.import_module(base), attr)
            except AttributeError:
                pass
        raise AttributeError(f"module {name!r} has no attribute {attr!r}")

    def __dir__():
        mirrored = {attr for attr in dir(importlib.import_module(base)) if _mirrored(attr)}
        return sorted(set(vars(sys.modules[name])) | mirrored)

    return __getattr__, __dir__


def moved_to_legacy(name: str, old_names: Iterable[str]) -> Callable:
    """
    ``__getattr__`` for the module ``name`` (e.g. ``qpytorch.distributions``) that resolves the ``Legacy``-prefixed
    names of the QPyTorch 0.3 development versions, with a :class:`DeprecationWarning`, to the classes of
    :mod:`qpytorch.legacy` (e.g. ``qpytorch.legacy.distributions.MultivariateQExponential``).
    """
    old_names = frozenset(old_names)
    new_module = "qpytorch.legacy." + name.rsplit(".", 1)[-1]

    def __getattr__(attr: str):
        if attr in old_names:
            new_name = attr[len("Legacy"):]
            warnings.warn(
                f"{name}.{attr} has moved to {new_module}.{new_name}; the old name will be removed in a future "
                "release.",
                DeprecationWarning,
                stacklevel=2,
            )
            return getattr(importlib.import_module(new_module), new_name)
        raise AttributeError(f"module {name!r} has no attribute {attr!r}")

    return __getattr__


def moved_module(name: str, new_module: str, old_names: Iterable[str]) -> Callable:
    """
    ``__getattr__`` for a module ``name`` of the QPyTorch 0.3 development versions that has moved to ``new_module``
    of :mod:`qpytorch.legacy` (e.g. ``qpytorch.distributions.legacy_multivariate_qexponential``): it resolves the
    names the module had (``old_names``), with a :class:`DeprecationWarning`, to the objects of ``new_module`` (a
    ``Legacy`` prefix is dropped), so that objects pickled before the move can still be loaded.
    """
    old_names = frozenset(old_names)

    def __getattr__(attr: str):
        if attr in old_names:
            new_name = attr.replace("Legacy", "", 1)
            warnings.warn(
                f"{name}.{attr} has moved to {new_module}.{new_name}; the old module will be removed in a future "
                "release.",
                DeprecationWarning,
                stacklevel=2,
            )
            return getattr(importlib.import_module(new_module), new_name)
        raise AttributeError(f"module {name!r} has no attribute {attr!r}")

    return __getattr__
