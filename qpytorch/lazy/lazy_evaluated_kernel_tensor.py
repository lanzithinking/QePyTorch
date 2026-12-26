#!/usr/bin/env python3

from __future__ import annotations

import torch
from gpytorch import settings
from gpytorch.lazy.lazy_evaluated_kernel_tensor import LazyEvaluatedKernelTensor, recall_grad_state
from gpytorch.utils.memoize import cached
from linear_operator import LinearOperator


class _LazyEvaluatedKernelTensor(LazyEvaluatedKernelTensor):
    r"""
    The lazily evaluated kernel matrix that :class:`qpytorch.kernels.Kernel` returns: GPyTorch's
    :class:`~gpytorch.lazy.LazyEvaluatedKernelTensor`, whose diagonal comes from the diagonal mode of the kernel's
    `forward` (GPyTorch's calls it through :class:`gpytorch.kernels.Kernel`, which QPyTorch's kernels do not derive
    from). Test with `isinstance(..., qpytorch.lazy.LazyEvaluatedKernelTensor)`, which also holds for the matrices of
    GPyTorch's kernels.
    """

    @cached(name="kernel_diag")
    @recall_grad_state
    def _diagonal(self) -> torch.Tensor:
        from ..kernels import Kernel

        if not isinstance(self.kernel, Kernel):
            return super()._diagonal()
        res = super(Kernel, self.kernel).__call__(
            self.x1, self.x2, diag=True, last_dim_is_batch=self.last_dim_is_batch, **self.params
        )
        # a kernel that returns the full matrix in diagonal mode: its diagonal (as in Kernel.__call__ with diag=True);
        # a result of the diagonal's shape is the diagonal (also where the batch size equals the number of points)
        if not isinstance(res, LazyEvaluatedKernelTensor) and res.shape != self.shape[:-1] and res.shape == self.shape:
            res = res.diagonal(dim1=-1, dim2=-2)

        # Now we'll make sure that the shape we're getting from diag makes sense
        if settings.debug.on():
            expected_shape = self.shape[:-1]
            if res.shape != expected_shape:
                raise RuntimeError(
                    f"The kernel {self.kernel.__class__.__name__} is not equipped to handle diag. Expected size "
                    f"{expected_shape}. Got size {res.shape}"
                )

        if isinstance(res, LinearOperator):
            res = res.to_dense()
        return res.view(self.shape[:-1]).contiguous()
