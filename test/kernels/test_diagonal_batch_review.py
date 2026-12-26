#!/usr/bin/env python3

import unittest

import torch

from qpytorch.kernels import RQKernel
from qpytorch.test import BaseTestCase


class TestDiagonalWhenBatchEqualsPoints(BaseTestCase, unittest.TestCase):
    seed = 0

    # (kernels of QPyTorch; those taken from GPyTorch, e.g. RBFKernel, keep its diag=True rule)
    def test_batch_size_equals_point_count(self):
        for B, n in ((3, 3), (4, 4), (2, 3)):
            x = torch.arange(float(n))[:, None]
            k = RQKernel(batch_shape=torch.Size([B]))
            K = k(x)
            ref = K.to_dense().diagonal(dim1=-2, dim2=-1)
            self.assertEqual(ref.shape, torch.Size([B, n]))
            torch.testing.assert_close(K.diagonal(dim1=-2, dim2=-1), ref)
            torch.testing.assert_close(k(x, diag=True), ref)

    def test_batched_inputs(self):
        # batches of inputs that broadcast with the kernel batch
        k = RQKernel(batch_shape=torch.Size([3, 1]))
        x = torch.randn(4, 3, 2)
        K = k(x)
        ref = K.to_dense().diagonal(dim1=-2, dim2=-1)
        self.assertEqual(ref.shape, torch.Size([3, 4, 3]))
        torch.testing.assert_close(K.diagonal(dim1=-2, dim2=-1), ref)
        torch.testing.assert_close(k(x, diag=True), ref)


if __name__ == "__main__":
    unittest.main()
