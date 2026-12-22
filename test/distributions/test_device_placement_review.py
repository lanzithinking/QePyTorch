#!/usr/bin/env python3

# Checks for the review of the device placement (December 21, 2026): devices and precision of the mixing law, caches
# built under inference mode, the entropy at rho = 0, and the warm start of the local Gibbs sampler.

import math
import unittest

import torch

from qpytorch.distributions import MultivariateQExponential, QExponential, QExponentialMixing
from qpytorch.distributions import qexponential_mixing as qm
from qpytorch.distributions import sample_qexponential_mixing
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.likelihoods import poisson_likelihood as pl
from qpytorch.models import LocalQEPLinearModel
from qpytorch.test import BaseTestCase
from qpytorch.utils.quadrature import mixing_gauss_rule

_F64 = torch.float64


class TestEntropyAtRhoZero(BaseTestCase, unittest.TestCase):
    def test_inverse_gamma(self):
        # q = 1, rho = 0: xi is inverse gamma with shape 1 - nu/2 and scale 1 / E[1/xi] of the untilted law; the
        # quadrature reaches log xi > 700 for nu close to q + 1 = 2
        nu = 1.996
        law = QExponentialMixing(torch.tensor(1.0, dtype=_F64), nu=torch.tensor(nu, dtype=_F64), rho=0.0)
        beta = 1.0 / float(QExponentialMixing(torch.tensor(1.0, dtype=_F64)).mean_inverse)
        a = torch.tensor(1.0 - nu / 2, dtype=_F64)
        ref = a + math.log(beta) + torch.lgamma(a) - (1 + a) * torch.digamma(a)
        self.assertAllClose(law.entropy(), ref, rtol=1e-6, atol=0.0)
        batch = QExponentialMixing(
            1.0, nu=torch.tensor([nu, 1.0], dtype=_F64), rho=torch.tensor([0.0, 2.0], dtype=_F64)
        )
        ent = batch.entropy()
        self.assertTrue(bool(torch.isfinite(ent).all()))
        self.assertAllClose(ent[1], QExponentialMixing(1.0, nu=torch.tensor(1.0, dtype=_F64), rho=2.0).entropy())


class TestHalfPrecisionRule(BaseTestCase, unittest.TestCase):
    def test_rounded_once(self):
        h = torch.float16
        law = QExponentialMixing(
            torch.tensor(0.25, dtype=h), nu=torch.tensor(1.0, dtype=h), rho=torch.tensor(2.0, dtype=h)
        )
        ref_x, ref_lw = QExponentialMixing(0.25, nu=torch.tensor(1.0, dtype=_F64), rho=2.0).gauss_rule(16)
        x, lw = law.gauss_rule(16, dtype=torch.float32)
        self.assertEqual(x.dtype, torch.float32)
        self.assertTrue(bool(((x > 0) & torch.isfinite(x)).all()))
        self.assertAllClose(x.double(), ref_x, rtol=1e-6, atol=0.0)
        self.assertAllClose(lw.double(), ref_lw, rtol=1e-5, atol=1e-5)
        self.assertEqual(law.gauss_rule(16)[0].dtype, h)  # the default precision is that of the law
        d = QExponential(torch.zeros(2, dtype=h), torch.ones(2, dtype=h), power=torch.tensor(0.25, dtype=h))
        nodes, w = mixing_gauss_rule(d, 16, dtype=torch.float32)
        self.assertTrue(bool(((nodes > 0) & torch.isfinite(nodes)).all()))
        self.assertAllClose(w.sum(0), torch.ones(w.shape[1:]), rtol=1e-5, atol=0.0)


class TestCachesUnderInferenceMode(BaseTestCase, unittest.TestCase):
    def test_tables_are_normal_tensors(self):
        q = 1.37  # a power the other tests do not use
        for cache in (qm._TABLE_CACHE, qm._UNTILTED_CACHE, qm._V_GRID_CACHE, qm.LogMTable._cache, pl._LAW_CACHE):
            cache.clear()
        y = torch.tensor([0.0, 2.0, 1.0])

        def latent(v):
            return MultivariateQExponential(torch.zeros(3), torch.eye(3) * v, power=torch.tensor(q))

        with torch.inference_mode():
            QExponentialMixing(q).icdf(torch.rand(4))
            QExponentialMixing(q, nu=1.0, rho=2.0).icdf(torch.rand(4), method="grid")
            sample_qexponential_mixing(q, torch.Size([5]))
            table = qm.LogMTable(q, 4)
            PoissonLikelihood(link="exp").expected_log_prob(y, latent(0.5))
        cached = [table.lm, table.lmx]
        cached += [t for law in pl._LAW_CACHE.values() for t in (law.s, law.log_w, law.moments())]
        cached += [t for tab in qm._TABLE_CACHE.values() for t in (tab.s, tab.lp)]
        cached += [t for v in qm._V_GRID_CACHE.values() for t in v]
        self.assertGreater(len(pl._LAW_CACHE), 0)
        self.assertFalse(any(t.is_inference() for t in cached))
        # training after inference, with the same tables
        v = torch.tensor(0.5, requires_grad=True)
        out = PoissonLikelihood(link="exp").expected_log_prob(y, latent(v)).sum()
        self.assertTrue(math.isfinite(float(torch.autograd.grad(out, v)[0])))


class TestLocalGibbsWarmStart(BaseTestCase, unittest.TestCase):
    def test_u0_takes_the_model_dtype(self):
        g = torch.Generator().manual_seed(0)
        H = torch.randn(30, 8, generator=g, dtype=_F64)
        y = H @ torch.randn(8, generator=g, dtype=_F64)
        model = LocalQEPLinearModel.from_data(H, y, [j // 2 for j in range(8)], power=1.0, noise=0.1)
        u0 = model.map(1.0)["u"]
        a = model.gibbs(1.0, num_samples=5, burn=0, u0=u0, generator=torch.Generator().manual_seed(1))
        b = model.gibbs(1.0, num_samples=5, burn=0, u0=u0.float(), generator=torch.Generator().manual_seed(1))
        self.assertEqual(b.dtype, _F64)
        self.assertAllClose(a, b, rtol=1e-4, atol=1e-6)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestDevicesOnGPU(BaseTestCase, unittest.TestCase):
    def test_untilted_law(self):
        cuda = torch.device("cuda")
        for power in (1.5, torch.tensor(1.5), torch.tensor(1.5, device=cuda)):
            law = QExponentialMixing(power, rho=torch.zeros(3, device=cuda))
            ref = QExponentialMixing(1.5, rho=torch.zeros(3))
            for name in ("mean", "mean_inverse", "variance"):
                out = getattr(law, name)
                self.assertEqual(out.device.type, "cuda")
                self.assertAllClose(out.cpu(), getattr(ref, name))
            self.assertEqual(law.log_normalizer().device.type, "cuda")
        law = QExponentialMixing(torch.tensor(1.5, device=cuda), nu=torch.ones(3), rho=torch.ones(3))
        self.assertEqual(law.mean.device.type, "cuda")

    def test_values_on_the_law_device(self):
        cuda = torch.device("cuda")
        rho = torch.tensor([0.5, 1.0, 2.0], dtype=_F64)
        law, ref = QExponentialMixing(1.3, nu=1.0, rho=rho.to(cuda)), QExponentialMixing(1.3, nu=1.0, rho=rho)
        u = torch.tensor([0.2, 0.5, 0.9], dtype=_F64, requires_grad=True)
        for method in ("quadrature", "grid"):
            out = law.icdf(u, method=method)
            self.assertEqual(out.device.type, "cuda")
            self.assertAllClose(out.cpu(), ref.icdf(u, method=method))
        out = law.rsample(base_samples=u)
        self.assertEqual(out.device.type, "cuda")
        self.assertEqual(torch.autograd.grad(out.sum(), u)[0].device.type, "cpu")
        xi = torch.tensor([0.5, 1.0, 3.0], dtype=_F64)
        for name in ("cdf", "log_prob"):
            out = getattr(law, name)(xi)
            self.assertEqual(out.device.type, "cuda")
            self.assertAllClose(out.cpu(), getattr(ref, name)(xi))
        self.assertAllClose(law.expect_power(torch.tensor([0.5])).cpu(), ref.expect_power(torch.tensor([0.5])))

    def test_sampler_device(self):
        cuda = torch.device("cuda")
        gen = torch.Generator(device=cuda).manual_seed(0)
        for q in (2.0, 1.5):
            out = sample_qexponential_mixing(
                q, torch.Size([4]), method="grid", generator=gen, nu=torch.zeros(3), rho=torch.ones(3, device=cuda)
            )
            self.assertEqual(out.device.type, "cuda")

    def test_local_gibbs_u0_on_cpu(self):
        g = torch.Generator().manual_seed(0)
        H = torch.randn(30, 8, generator=g, dtype=_F64)
        y = H @ torch.randn(8, generator=g, dtype=_F64)
        model = LocalQEPLinearModel.from_data(H.cuda(), y.cuda(), [j // 2 for j in range(8)], power=1.0, noise=0.1)
        draws = model.gibbs(1.0, num_samples=3, burn=0, u0=torch.zeros(8))
        self.assertEqual(draws.device.type, "cuda")


if __name__ == "__main__":
    unittest.main()
