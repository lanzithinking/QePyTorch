#!/usr/bin/env python3

import math
import unittest

import numpy as np
import torch

from qpytorch.distributions import LogMTable, MultivariateQExponential, QExponential, QExponentialMixing
from qpytorch.models import LocalQEPLinearModel
from qpytorch.test import BaseTestCase
from qpytorch.utils.local_mixing import (
    CosineBasis,
    CovariancePreservingMap,
    GradientFrame,
    WaveletFrame,
    dct_matrix,
    matern_spectrum,
)
from qpytorch.utils.quadrature import mixing_gauss_rule


def _max(x):
    return float(x.abs().max())


class TestGibbsStart(BaseTestCase, unittest.TestCase):
    seed = 0

    def _model(self):
        # one observation of a 3 x 3 field: most cell groups are at zero at the MAP (r = 0, q = 1, two edges each)
        frame = GradientFrame(3, dim=2)
        M = CovariancePreservingMap(torch.ones(9, dtype=torch.float64), frame)
        H, y = M.matrix()[:1], torch.ones(1, dtype=torch.float64)
        return LocalQEPLinearModel.from_data(H, y, frame.groups("cell"), power=1.0, noise=0.1), frame

    def test_default_start_is_proper(self):
        model, frame = self._model()
        a = model.gibbs(1.0, num_samples=4, burn=0, generator=torch.Generator().manual_seed(7))
        b = model.gibbs(1.0, num_samples=4, burn=0, generator=torch.Generator().manual_seed(7))
        self.assertEqual(a.shape, torch.Size([4, frame.size]))
        self.assertTrue(bool(torch.isfinite(a).all()))
        self.assertTrue(torch.equal(a, b))

    def test_improper_start_is_refused(self):
        model, frame = self._model()
        with self.assertRaisesRegex(ValueError, "groups"):
            model.gibbs(1.0, num_samples=2, burn=0, u0=torch.zeros(frame.size, dtype=torch.float64))

    def test_map_start(self):
        model, frame = self._model()
        r = model.map(1.0, u0=torch.ones(frame.size, dtype=torch.float32), max_iter=5)
        self.assertEqual(r["u"].dtype, torch.float64)
        r = model.map(1.0, u0=[1.0] * frame.size, max_iter=5)
        self.assertTrue(math.isfinite(r["nlp"]))
        with self.assertRaises(ValueError):
            model.map(1.0, u0=torch.ones(frame.size - 1, dtype=torch.float64))


class TestTableNearZero(BaseTestCase, unittest.TestCase):
    def test_tangent_continuation(self):
        T = LogMTable(1.0, 2.0)
        rho = torch.tensor([0.0, 1e-10, 2e-10, 1e-3], dtype=torch.float64, requires_grad=True)
        v = T.log_M(rho)
        (g,) = torch.autograd.grad(v.sum(), rho)
        # below the table log M is its tangent (continuous, convex), with the slope -E[xi] / 2 there
        slope = -0.5 * T.mean(rho.detach())
        self.assertLess(abs(float(v[1] - v[0]) / (1e-10 * float(slope[0])) - 1.0), 1e-6)
        self.assertLess(_max((g - slope) / slope), 1e-6)
        h = 1e-12
        fd = (T.log_M(2e-10 + h) - T.log_M(2e-10 - h)) / (2 * h)
        self.assertLess(abs(fd - float(g[2])) / abs(float(g[2])), 1e-4)

    def test_map_descends(self):
        # a group at almost zero with very little noise: EM was not monotone at the flat end of the table
        H, y = torch.eye(2, dtype=torch.float64), torch.tensor([4e-5, 0.0], dtype=torch.float64)
        model = LocalQEPLinearModel.from_data(H, y, [0, 0], power=1.0, noise=1e-8)
        trace = np.asarray(model.map(1.0)["nlp_trace"])
        self.assertTrue(bool(np.all(np.diff(trace) <= 1e-12 * (1.0 + np.abs(trace[1:])))))

    def test_integer_arguments(self):
        T = LogMTable(1.0, 1.0)
        for method in ("log_M", "log_mean", "mean"):
            ref = float(getattr(T, method)(1.0))
            self.assertAlmostEqual(float(getattr(T, method)(1)), ref, places=12)
            self.assertAlmostEqual(float(getattr(T, method)(np.array([1]))[0]), ref, places=12)
            out = getattr(T, method)(torch.tensor([1]))
            self.assertTrue(out.is_floating_point())
            self.assertAlmostEqual(float(out), ref, places=12)
        self.assertAlmostEqual(float(T.mean(1)), 0.5, places=6)


class TestCovarianceMapSpectrum(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_map_after_optimizer_steps(self):
        lam = torch.nn.Parameter(torch.ones(4, dtype=torch.float64))
        op = CovariancePreservingMap(lam, GradientFrame(4))
        opt = torch.optim.SGD([lam], lr=0.01)
        for _ in range(3):
            opt.zero_grad()
            A = op.matrix()
            torch.testing.assert_close(A @ A.T, lam.detach().diag())
            op.theta_of_z(torch.ones(4)).square().sum().backward()
            opt.step()
        self.assertGreater(_max(lam.detach() - 1.0), 1e-3)

    def test_design(self):
        K, m = 8, 5
        lam = matern_spectrum(CosineBasis(K, K, dim=2), 0.2, 1.0)
        op = CovariancePreservingMap(lam, GradientFrame(K, dim=2))
        F = torch.randn(m, K * K, dtype=torch.float64)
        self.assertLess(_max(op.design(F) - F @ op.matrix()), 1e-12)

    def test_checks(self):
        K = 8
        lam, frame = matern_spectrum(CosineBasis(K, K), 0.2, 1.0), GradientFrame(K)
        with self.assertRaises(ValueError):
            CovariancePreservingMap(lam[:-1], frame)
        with self.assertRaises(ValueError):
            CovariancePreservingMap(torch.cat([lam[:-1], torch.zeros(1, dtype=lam.dtype)]), frame)
        with self.assertRaises(ValueError):
            CovariancePreservingMap(torch.full((K,), math.nan, dtype=torch.float64), frame)
        with self.assertRaises(ValueError):
            CovariancePreservingMap(lam, torch.zeros(K, dtype=torch.float64))
        op = CovariancePreservingMap(lam, frame)
        for bad in (torch.zeros(frame.size + 1), torch.zeros(()), torch.zeros(3, frame.size - 1)):
            with self.assertRaises(ValueError):
                op.theta_of_z(bad)
        with self.assertRaises(ValueError):
            op.z_of_theta(torch.zeros(K + 1))
        with self.assertRaises(ValueError):
            frame.theta_of_w(torch.zeros(frame.size - 1))
        with self.assertRaises(ValueError):
            frame.w_of_theta(torch.zeros(K - 1))
        # an integer frame is a frame of floats
        op = CovariancePreservingMap(lam, torch.eye(K, dtype=torch.int64))
        self.assertEqual(op.matrix().dtype, torch.float64)
        self.assertLess(_max(op.matrix() - torch.diag(lam.sqrt())), 1e-12)


class TestFramePrecision(BaseTestCase, unittest.TestCase):
    def test_half_frame_is_finite_and_tight(self):
        T = GradientFrame(256, dtype=torch.float16).T.double()
        self.assertTrue(bool(torch.isfinite(T).all()))
        self.assertLess(_max(T @ T.T - torch.eye(256, dtype=T.dtype)), 1e-3)

    def test_half_tables(self):
        for dtype in (torch.float16, torch.bfloat16):
            C = dct_matrix(256, 256, dtype=dtype)
            self.assertEqual(C.dtype, dtype)
            self.assertTrue(bool(torch.isfinite(C).all()))
            lam = matern_spectrum(CosineBasis(64, 64, dtype=dtype), 0.1, 1.0)
            self.assertEqual(lam.dtype, dtype)
            self.assertTrue(bool(torch.isfinite(lam).all()))
            frame = GradientFrame(64, dim=2, dtype=dtype)
            self.assertTrue(bool(torch.isfinite(frame.T).all()))


class TestCachesUnderInferenceMode(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_frames_built_in_inference_mode(self):
        K = 8
        with torch.inference_mode():
            frames = [GradientFrame(K, dim=2), WaveletFrame(K, dim=2)]
            basis = CosineBasis(K, K, dim=2)
            for frame in frames:
                frame.T  # (cached)
        lam = matern_spectrum(basis, 0.2, 1.0).requires_grad_(True)
        for frame in frames:
            self.assertFalse(frame.T.is_inference())
            op = CovariancePreservingMap(lam, frame)
            op.theta_of_z(torch.randn(op.size, dtype=torch.float64)).square().sum().backward()
            self.assertTrue(bool(torch.isfinite(lam.grad).all()))
            lam.grad = None

    def test_wavelet_frame_device(self):
        with torch.device("meta"):
            frame = WaveletFrame(8, dim=1)
        self.assertEqual(frame.device, torch.device("meta"))
        self.assertEqual(frame.T.device.type, "meta")


class TestMixingLawDevice(BaseTestCase, unittest.TestCase):
    def test_tilts_move_to_the_location(self):
        from qpytorch.distributions.multivariate_qexponential import _as_tilt as mvn_tilt
        from qpytorch.distributions.qexponential import _as_tilt

        meta = torch.empty(0, device="meta")
        for tilt in (_as_tilt, mvn_tilt):
            out = tilt(torch.tensor(2.0, requires_grad=True), meta)
            self.assertEqual(out.device.type, "meta")
            self.assertEqual(tilt(2.0, meta).device.type, "meta")
            cpu = torch.tensor(2.0)
            self.assertIs(tilt(cpu, torch.zeros(1)), cpu)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestMixingLawOnGPU(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_cpu_law_with_gpu_marginals(self):
        from linear_operator.operators import DiagLinearOperator

        cuda = torch.device("cuda")
        law = QExponentialMixing(1.0, nu=torch.tensor(2.0), rho=torch.tensor(0.5))  # on the CPU
        loc = torch.zeros(3, dtype=torch.float64, device=cuda)
        d = MultivariateQExponential(loc, DiagLinearOperator(torch.ones_like(loc)), mixing=law)
        self.assertEqual(d.sample_mixing(torch.Size([2])).device.type, "cuda")
        self.assertEqual(d.get_base_samples(torch.Size([2])).device.type, "cuda")
        self.assertEqual(d.rsample(torch.Size([2])).device.type, "cuda")
        b = d.get_base_samples(torch.Size([2]), mixing_samples=torch.ones(2, dtype=torch.float64))
        self.assertEqual(b.device.type, "cuda")
        u = QExponential(loc, torch.ones_like(loc), power=1.0, nu=torch.tensor(1.0), rho=torch.tensor(0.5))
        self.assertEqual(u.rsample(torch.Size([2])).device.type, "cuda")
        xi, w = mixing_gauss_rule(u, 8)
        self.assertEqual((xi.device.type, w.device.type), ("cuda", "cuda"))


if __name__ == "__main__":
    unittest.main()
