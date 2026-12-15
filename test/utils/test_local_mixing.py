#!/usr/bin/env python3

import unittest

import numpy as np
import torch

from qpytorch.utils.local_mixing import (
    CosineBasis,
    WaveletFrame,
    dct_matrix,
    frequency_groups,
    matern_spectrum,
    window_groups,
)
from qpytorch.test import BaseTestCase


class TestGroupings(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_window_groups(self):
        centers = np.array([[0.1, 0.1], [0.2, 0.9], [0.6, 0.1], [0.9, 0.9], [0.4, 0.4]])
        self.assertEqual(window_groups(centers, 2).tolist(), [0, 1, 2, 3, 0])
        coarse = np.array([True, False, False, False, False])
        self.assertEqual(window_groups(centers, 2, coarse=coarse).tolist(), [0, 2, 3, 4, 1])
        self.assertEqual(window_groups(np.array([0.05, 0.5, 0.95]), 3).tolist(), [0, 1, 2])

    def test_frequency_groups(self):
        f = np.array([0, 1, 1.5, 2, 3, 4, 5, 8, 9])
        self.assertEqual(frequency_groups(f).tolist(), [0, 1, 2, 2, 3, 3, 4, 4, 5])
        self.assertEqual(frequency_groups(f, num_bands=3).tolist(), [0, 0, 0, 0, 1, 1, 1, 2, 2])
        self.assertEqual(frequency_groups(f, edges=[0.5, 4.5]).tolist(), [0, 1, 1, 1, 1, 1, 2, 2, 2])


class TestCosineBasis(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_dct_orthonormal(self):
        D = dct_matrix(16, 16)
        self.assertLess(float((D.T @ D - torch.eye(16, dtype=D.dtype)).abs().max()), 1e-12)

    def test_synth_analysis(self):
        for dim in (1, 2):
            basis = CosineBasis(12, 12, dim=dim)
            theta = torch.randn(basis.L, dtype=torch.float64)
            x = basis.synth(theta)
            self.assertEqual(x.shape, torch.Size([12] * dim))
            self.assertLess(float((basis.analysis(x) - theta).abs().max()), 1e-10)
            self.assertLess(float((basis.matrix() @ theta - x.reshape(-1)).abs().max()), 1e-10)
            g = basis.groups("band")
            self.assertEqual(g.shape, (basis.L,))
            self.assertEqual(int(g[0]), 0)
            self.assertTrue((np.diff(g[np.argsort(basis.frequencies.numpy(), kind="stable")]) >= 0).all())

    def test_matern_spectrum(self):
        basis = CosineBasis(32, 32, dim=1)
        lam = matern_spectrum(basis, 0.1, 1.5)
        self.assertAlmostEqual(float(lam.sum() / 32), 1.0, places=10)
        self.assertTrue(bool((lam[1:] <= lam[:-1] + 1e-15).all()))


class TestWaveletFrame(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_orthogonal_1d(self):
        frame = WaveletFrame(32, dim=1)
        T = frame.T
        self.assertLess(float((T.T @ T - torch.eye(T.shape[1], dtype=T.dtype)).abs().max()), 1e-10)
        theta = torch.randn(32, dtype=torch.float64)
        self.assertLess(float((frame.theta_of_w(frame.w_of_theta(theta)) - theta).abs().max()), 1e-10)
        for spec in ("all", "coef", "level", "pair", "block4", "window4"):
            g = frame.groups(spec)
            self.assertEqual(g.shape, (32,))
        self.assertEqual(int(frame.groups("all").max()), 0)
        self.assertEqual(int(frame.groups("coef").max()), 31)

    def test_orthogonal_2d(self):
        frame = WaveletFrame(16, dim=2)
        T = frame.T
        self.assertEqual(T.shape, torch.Size([256, 256]))
        self.assertLess(float((T.T @ T - torch.eye(256, dtype=T.dtype)).abs().max()), 1e-10)
        theta = torch.randn(256, dtype=torch.float64)
        self.assertLess(float((frame.theta_of_w(frame.w_of_theta(theta)) - theta).abs().max()), 1e-10)
        tri = frame.groups("tri")
        sizes = np.bincount(tri)
        # the approximation block is one group; every other group has the 3 orientations at one position and scale
        self.assertEqual(sorted(set(sizes.tolist()) - {int(sizes[tri[0]])}), [3])
        for spec in ("level", "subband", "tri2", "window4"):
            self.assertEqual(frame.groups(spec).shape, (256,))
        lam = matern_spectrum(CosineBasis(16, 16, dim=2), 0.1, 1.25)
        d = frame.variances(lam)
        self.assertAlmostEqual(float(d.sum()), float(lam.sum()), places=8)
        with self.assertRaises(ValueError):
            frame.groups("pair")


if __name__ == "__main__":
    unittest.main()
