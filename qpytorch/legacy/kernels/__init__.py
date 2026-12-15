#!/usr/bin/env python3

"""Kernels of the legacy Q-EP (QPyTorch v0.2). Other names resolve to :mod:`qpytorch.kernels`."""

from __future__ import annotations

from .._namespace import mirror as _mirror
from .qexponential_symmetrized_kl_kernel import QExponentialSymmetrizedKLKernel

__all__ = ["QExponentialSymmetrizedKLKernel"]

__getattr__, __dir__ = _mirror(__name__, "qpytorch.kernels")
