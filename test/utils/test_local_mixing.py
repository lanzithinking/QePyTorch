#!/usr/bin/env python3

import math
import unittest

import numpy as np
import torch

from qpytorch.distributions import LocalQExponential
from qpytorch.models import LocalQEPLinearModel
from qpytorch.utils.local_mixing import (
    CosineBasis,
    CovariancePreservingMap,
    GradientFrame,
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


def _max(x):
    return float(x.abs().max())


class TestGradientFrame(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_tight_frame(self):
        for dim in (1, 2):
            for n, K in ((16, 16), (24, 16)):
                frame = GradientFrame(K, dim=dim, n=n)
                T = frame.T
                size = n if dim == 1 else 2 * n * (n - 1) + 1
                self.assertEqual(T.shape, torch.Size([K**dim, size]))
                self.assertEqual(frame.size, size)
                self.assertLess(_max(T @ T.T - torch.eye(K**dim, dtype=T.dtype)), 1e-12)
                # matrix-free transforms against the matrix, both ways
                w = torch.randn(3, size, dtype=torch.float64)
                theta = torch.randn(3, K**dim, dtype=torch.float64)
                self.assertLess(_max(frame.theta_of_w(w) - w @ T.T), 1e-12)
                self.assertLess(_max(frame.w_of_theta(theta) - theta @ T), 1e-12)
                self.assertLess(_max(frame.theta_of_w(frame.w_of_theta(theta)) - theta), 1e-12)
                lam = matern_spectrum(CosineBasis(n, K, dim=dim), 0.1, 1.0)
                self.assertLess(_max(frame.variances(lam) - (T**2).T @ lam), 1e-12)
        with self.assertRaises(ValueError):
            GradientFrame(16, n=8)
        with self.assertRaises(ValueError):
            GradientFrame(4, dim=3)

    def test_differences_of_the_field(self):
        # for Lambda = (-Laplacian)^(-1) (the mean aside), z is the gradient of the field, up to sign
        n = 16
        for dim in (1, 2):
            frame, basis = GradientFrame(n, dim=dim), CosineBasis(n, n, dim=dim)
            h = 2 * torch.sin(math.pi * torch.arange(n, dtype=torch.float64) / (2 * n))
            r2 = h**2 if dim == 1 else (h[:, None] ** 2 + h[None, :] ** 2).reshape(-1)
            lam = torch.where(r2 > 0, 1 / r2.clamp_min(1e-300), torch.ones_like(r2))
            M = CovariancePreservingMap(lam, frame)
            theta = M.theta_of_z(torch.randn(frame.size, dtype=torch.float64))
            u, zz = basis.synth(theta), M.z_of_theta(theta)
            if dim == 1:
                self.assertLess(_max(u[1:] - u[:-1] + zz[:-1]), 1e-10)
            else:
                nr = (n - 1) * n
                self.assertLess(_max(u[1:, :] - u[:-1, :] + zz[:nr].reshape(n - 1, n)), 1e-10)
                self.assertLess(_max(u[:, 1:] - u[:, :-1] + zz[nr:-1].reshape(n, n - 1)), 1e-10)

    def test_reversal(self):
        # reversing the domain (theta_k -> (-1)^k theta_k) reverses the differences and changes their sign
        K = 16
        sign = (-1.0) ** torch.arange(K, dtype=torch.float64)
        frame = GradientFrame(K)
        theta = torch.randn(K, dtype=torch.float64)
        w1, w2 = frame.w_of_theta(theta), frame.w_of_theta(sign * theta)
        self.assertLess(_max(w2[:-1] + w1[:-1].flip(0)), 1e-12)
        self.assertAlmostEqual(float(w2[-1]), float(w1[-1]), places=14)
        frame = GradientFrame(K, dim=2)
        Th = torch.randn(K, K, dtype=torch.float64)
        w1, w2 = frame.w_of_theta(Th.reshape(-1)), frame.w_of_theta((sign[:, None] * Th).reshape(-1))
        nr = (K - 1) * K
        self.assertLess(_max(w2[:nr].reshape(K - 1, K) + w1[:nr].reshape(K - 1, K).flip(0)), 1e-12)
        self.assertLess(_max(w2[nr:-1].reshape(K, K - 1) - w1[nr:-1].reshape(K, K - 1).flip(0)), 1e-12)

    def test_groups(self):
        K = 8
        frame = GradientFrame(K, dim=2)
        cell = frame.groups("cell")
        self.assertEqual(cell.shape, (frame.size,))
        sizes = np.bincount(cell)
        # both components at a cell share its group; the first row and column have one; the mean its own group
        self.assertEqual(sorted(np.bincount(sizes).nonzero()[0].tolist()), [1, 2])
        self.assertEqual(int((sizes == 2).sum()), (K - 1) ** 2)
        self.assertEqual(int(sizes[cell[-1]]), 1)
        self.assertTrue(np.array_equal(cell, frame.groups(f"window{K}")))
        w2 = frame.groups("window2")
        self.assertEqual(len(np.unique(w2)), 5)
        self.assertEqual(int(frame.groups("all").max()), 0)
        # windows of a fixed width: 4 windows of 4 cells on a grid of 16 (the face of cell 0 is the mean's)
        g = GradientFrame(K, dim=1, n=2 * K).groups("window4")
        self.assertEqual(np.bincount(g).tolist(), [1, 3, 4, 4, 4])
        for spec in ("coef", "tri", "window"):
            with self.assertRaises(ValueError):
                frame.groups(spec)

    def test_one_group_is_the_global_prior(self):
        # 1-D (T orthogonal): the density of theta = M z with one group is the global consistent Q-EP of theta
        K = 16
        lam = matern_spectrum(CosineBasis(K, K), 0.2, 1.0)
        M = CovariancePreservingMap(lam, GradientFrame(K))
        theta = torch.randn(K, dtype=torch.float64) * lam.sqrt()
        for q in (0.5, 1.0, 2.0):
            z_law = LocalQExponential(torch.zeros(K, dtype=torch.float64), 1.0, np.zeros(K, dtype=int), q)
            theta_law = LocalQExponential(torch.zeros(K, dtype=torch.float64), lam.sqrt(), np.zeros(K, dtype=int), q)
            lp_z = z_law.log_prob(M.z_of_theta(theta)) - 0.5 * lam.log().sum()
            self.assertAlmostEqual(float(lp_z), float(theta_law.log_prob(theta)), places=8)

    def test_linear_model(self):
        # more frame coefficients than cosine coefficients and than data (2-D: 113 > 64 > 30)
        K, m = 8, 30
        basis, frame = CosineBasis(K, K, dim=2), GradientFrame(K, dim=2)
        lam = matern_spectrum(basis, 0.2, 1.0)
        M = CovariancePreservingMap(lam, frame)
        F = torch.randn(m, basis.L, dtype=torch.float64)
        y = F @ (lam.sqrt() * torch.randn(basis.L, dtype=torch.float64)) + 0.1 * torch.randn(m, dtype=torch.float64)
        # q = 2, one group: the evidence and the posterior mean of theta are those of the spectral model
        grad = LocalQEPLinearModel.from_data(F @ M.matrix(), y, frame.groups("all"), power=2.0, noise=0.01)
        spec = LocalQEPLinearModel.from_data(F * lam.sqrt(), y, np.zeros(basis.L, dtype=int), power=2.0, noise=0.01)
        a, b = grad.vb(1.0, max_iter=5), spec.vb(1.0, max_iter=5)
        self.assertAlmostEqual(float(a["elbo"]), float(b["elbo"]), places=6)
        self.assertLess(_max(M.theta_of_z(a["m"]) - lam.sqrt() * b["m"]), 1e-8)
        # q = 1 with local groups: every method runs
        model = LocalQEPLinearModel.from_data(F @ M.matrix(), y, frame.groups("window2"), power=1.0, noise=0.01)
        self.assertTrue(math.isfinite(model.map(1.0, max_iter=20)["nlp"]))
        self.assertTrue(math.isfinite(float(model.vb(1.0, max_iter=20)["elbo"])))
        draws = model.gibbs(1.0, num_samples=5, burn=5, generator=torch.Generator().manual_seed(0))
        self.assertEqual(draws.shape, torch.Size([5, frame.size]))


class TestCovariancePreservingMap(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_frames(self):
        K = 8
        lam1 = matern_spectrum(CosineBasis(K, K), 0.2, 1.0)
        lam2 = matern_spectrum(CosineBasis(K, K, dim=2), 0.2, 1.0)
        V = torch.linalg.qr(torch.randn(K, K, dtype=torch.float64))[0]
        for lam, frame in (
            (lam1, None),
            (lam1, WaveletFrame(K, dim=1, coarsest=2)),
            (lam1, GradientFrame(K, n=2 * K)),
            (lam2, WaveletFrame(K, dim=2, levels=0)),
            (lam2, GradientFrame(K, dim=2)),
            (lam1, V.T @ GradientFrame(K).T),
        ):
            M = CovariancePreservingMap(lam, frame)
            A = M.matrix()
            self.assertEqual(A.shape, torch.Size([lam.numel(), M.size]))
            self.assertLess(_max(A @ A.T - torch.diag(lam)), 1e-12)
            z = torch.randn(2, M.size, dtype=torch.float64)
            theta = torch.randn(2, lam.numel(), dtype=torch.float64)
            self.assertLess(_max(M.theta_of_z(z) - z @ A.T), 1e-12)
            self.assertLess(_max(M.theta_of_z(M.z_of_theta(theta)) - theta), 1e-12)
            # the smallest z with M z = theta
            self.assertLess(_max(M.z_of_theta(theta) - theta @ torch.linalg.pinv(A).T), 1e-9)
        with self.assertRaises(ValueError):
            CovariancePreservingMap(lam1, torch.zeros(K + 1, K, dtype=torch.float64))

    def test_dtype_and_gradient(self):
        K = 8
        lam = matern_spectrum(CosineBasis(K, K, dim=2), 0.2, 1.0).requires_grad_(True)
        M = CovariancePreservingMap(lam, GradientFrame(K, dim=2))
        out = M.theta_of_z(torch.randn(M.size, dtype=torch.float32))
        self.assertEqual(out.dtype, torch.float64)
        out.square().sum().backward()
        self.assertTrue(bool(torch.isfinite(lam.grad).all()))

    def test_meta_device(self):
        # every tensor on the device of the frame ("meta" stands for a GPU: mixing it with the CPU raises)
        meta = torch.device("meta")
        for dim in (1, 2):
            frame = GradientFrame(8, dim=dim, device=meta)
            self.assertEqual(frame.T.device, meta)
            lam = matern_spectrum(CosineBasis(8, 8, dim=dim), 0.2, 1.0)  # on the CPU
            self.assertEqual(frame.variances(lam).device, meta)
            M = CovariancePreservingMap(lam, frame)
            theta = M.theta_of_z(torch.randn(3, frame.size, dtype=torch.float64))
            self.assertEqual((theta.device, theta.shape), (meta, torch.Size([3, 8**dim])))
            self.assertEqual(M.z_of_theta(torch.randn(8**dim, dtype=torch.float64)).device, meta)
            self.assertEqual(M.matrix().device, meta)
            self.assertIsInstance(frame.groups("window2"), np.ndarray)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGradientFrameOnGPU(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_on_gpu(self):
        cuda = torch.device("cuda")
        K, m = 8, 20
        for dim in (1, 2):
            lam = matern_spectrum(CosineBasis(K, K, dim=dim), 0.2, 1.0)  # on the CPU
            ref = CovariancePreservingMap(lam, GradientFrame(K, dim=dim))
            frame = GradientFrame(K, dim=dim, device=cuda)
            M = CovariancePreservingMap(lam, frame)
            z = torch.randn(frame.size, dtype=torch.float64)  # on the CPU
            theta = M.theta_of_z(z)
            self.assertEqual(theta.device.type, "cuda")
            self.assertLess(_max(theta.cpu() - ref.theta_of_z(z)), 1e-12)
            self.assertLess(_max(M.z_of_theta(theta.cpu()).cpu() - ref.z_of_theta(theta.cpu())), 1e-12)
            self.assertLess(_max(frame.variances(lam).cpu() - ref.frame.variances(lam)), 1e-12)
            H = torch.randn(m, M.L, dtype=torch.float64, device=cuda) @ M.matrix()
            y = torch.randn(m, dtype=torch.float64, device=cuda)
            model = LocalQEPLinearModel.from_data(H, y, frame.groups("window2"), power=1.0, noise=0.1)
            self.assertEqual(model.map(1.0, max_iter=5)["u"].device.type, "cuda")
            self.assertEqual(model.vb(1.0, max_iter=5)["m"].device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
