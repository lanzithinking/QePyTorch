#!/usr/bin/env python3

import math
import unittest

import torch

from qpytorch.distributions import LogMTable, QExponentialMixing, qexponential_kappa, sample_qexponential_mixing
from qpytorch.distributions.qexponential_mixing import _rational_index, log_M
from qpytorch.test import BaseTestCase


class TestQExponentialMixingSamplers(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_rational_index(self):
        self.assertEqual(_rational_index(1.0), (1, 2))
        self.assertEqual(_rational_index(2.0 / 3.0), (1, 3))
        self.assertEqual(_rational_index(4.0 / 3.0), (2, 3))
        self.assertEqual(_rational_index(1.5), (3, 4))
        self.assertIsNone(_rational_index(math.pi / 3))

    def test_inverse_moments(self):
        # E[1/xi] = kappa_q (8 for q = 1, 105 for q = 2/3) and E[1/xi^2] for q = 1 (1/xi ~ Exp with mean 8)
        n = 200000
        for q, methods in ((1.0, ("auto", "kanter", "product")), (2.0 / 3.0, ("product", "kanter")), (1.5, ("auto",))):
            kappa = float(qexponential_kappa(q))
            for method in methods:
                gen = torch.Generator().manual_seed(1)
                xi = sample_qexponential_mixing(q, (n,), method=method, generator=gen)
                self.assertEqual(xi.shape, torch.Size([n]))
                self.assertEqual(xi.dtype, torch.float64)
                self.assertTrue(bool((xi > 0).all()))
                rel = abs(float((1 / xi).mean()) - kappa) / kappa
                self.assertLess(rel, 0.03, msg=f"q={q} method={method}")
        gen = torch.Generator().manual_seed(2)
        xi = sample_qexponential_mixing(1.0, (n,), method="product", generator=gen)
        self.assertLess(abs(float((xi**-2).mean()) - 128.0) / 128.0, 0.05)

    def test_product_matches_kanter(self):
        # the two exact samplers have the same law: compare quantiles of log xi
        n = 100000
        probs = torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64)
        for q in (0.5, 4.0 / 3.0):
            a = sample_qexponential_mixing(q, (n,), method="product", generator=torch.Generator().manual_seed(3))
            b = sample_qexponential_mixing(q, (n,), method="kanter", generator=torch.Generator().manual_seed(4))
            qa, qb = torch.quantile(a.log(), probs), torch.quantile(b.log(), probs)
            self.assertLess(float((qa - qb).abs().max()), 0.05, msg=f"q={q}")

    def test_sampler_options(self):
        self.assertTrue(bool((sample_qexponential_mixing(2.0, (5,)) == 1).all()))
        with self.assertRaises(ValueError):
            sample_qexponential_mixing(math.sqrt(2), (5,), method="product")
        with self.assertRaises(ValueError):
            sample_qexponential_mixing(1.0, (5,), method="other")
        self.assertEqual(sample_qexponential_mixing(1.0, (4, 3)).shape, torch.Size([4, 3]))
        for q in (1.0, 1.3):  # the generator makes the draws reproducible
            a = sample_qexponential_mixing(q, (10,), generator=torch.Generator().manual_seed(5))
            b = sample_qexponential_mixing(q, (10,), generator=torch.Generator().manual_seed(5))
            self.assertTrue(torch.equal(a, b))

    def test_mixing_mean_inverse(self):
        for q in (0.5, 1.0, 1.5):
            mixing = QExponentialMixing(q)
            self.assertAllClose(mixing.mean_inverse, qexponential_kappa(q).to(mixing.mean_inverse), rtol=1e-6)


class TestQExponentialMixingQuadrature(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_icdf_cdf_batched(self):
        nu = torch.tensor([[1.0], [7.0], [30.0]], dtype=torch.float64).expand(3, 4)
        rho = torch.tensor([0.5, 5.0, 30.0, 200.0], dtype=torch.float64).expand(3, 4)
        mixing = QExponentialMixing(1.0, nu=nu, rho=rho)
        u = torch.rand(50, 3, 4, dtype=torch.float64)
        xi = mixing.icdf(u)
        self.assertEqual(xi.shape, torch.Size([50, 3, 4]))
        self.assertLess(float((mixing.cdf(xi) - u).abs().max()), 1e-8)
        # each batch element against its own (unbatched) law
        for i, j in ((0, 0), (1, 2), (2, 3)):
            single = QExponentialMixing(1.0, nu=nu[i, j], rho=rho[i, j])
            self.assertAllClose(single.icdf(u[:, i, j]), xi[:, i, j], rtol=1e-10, atol=1e-12)

    def test_icdf_memory(self):
        # many draws of a large batch: the quadrature grid must not be copied for every draw
        mixing = QExponentialMixing(1.0, nu=torch.full((8, 100), 5.0), rho=torch.linspace(1, 50, 100).expand(8, 100))
        xi = mixing.rsample(torch.Size([2000]))
        self.assertEqual(xi.shape, torch.Size([2000, 8, 100]))
        self.assertTrue(bool(torch.isfinite(xi).all()))

    def test_rsample_gradient(self):
        nu = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
        mixing = QExponentialMixing(1.0, nu=nu, rho=torch.tensor(3.0, dtype=torch.float64))
        xi = mixing.rsample(torch.Size([20000]))
        xi.mean().backward()
        # d E[xi] / d nu by finite differences of the quadrature mean
        eps = 1e-4
        hi = float(QExponentialMixing(1.0, nu=5.0 + eps, rho=3.0).mean)
        lo = float(QExponentialMixing(1.0, nu=5.0 - eps, rho=3.0).mean)
        fd = (hi - lo) / (2 * eps)
        self.assertLess(abs(float(nu.grad) - fd) / abs(fd), 0.05)

    def test_learned_power_tables(self):
        # a learned power reuses the placement tables of nearby powers
        from qpytorch.distributions import qexponential_mixing as qm

        before = len(qm._TABLE_CACHE)
        for k in range(5):
            q = torch.tensor(1.0 + 0.0003 * k, dtype=torch.float64, requires_grad=True)
            ln = QExponentialMixing(q, nu=torch.full((3,), 4.0), rho=torch.tensor([1.0, 5.0, 20.0])).log_normalizer()
            ln.sum().backward()
            self.assertTrue(torch.isfinite(q.grad))
        self.assertLessEqual(len(qm._TABLE_CACHE) - before, 2)


class TestLogMTable(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_log_M_and_mean(self):
        rho = torch.tensor([1e-3, 0.3, 2.0, 17.0, 150.0, 3000.0], dtype=torch.float64)
        for q, nu in ((1.0, 1.0), (1.0, 4.0), (0.7, 9.0)):
            table = LogMTable(q, nu)
            exact = log_M(q, nu, rho)
            self.assertLess(float((table.log_M(rho) - exact).abs().max()), 1e-7)
            mean = QExponentialMixing(q, nu=nu, rho=rho).mean
            self.assertLess(float(((table.mean(rho) - mean) / mean).abs().max()), 1e-4)

    def test_gradient(self):
        table = LogMTable(1.0, 3.0)
        rho = torch.tensor([0.5, 4.0, 40.0], dtype=torch.float64, requires_grad=True)
        table.log_M(rho).sum().backward()
        # d log M / d rho = -E[xi] / 2
        self.assertAllClose(rho.grad, -0.5 * table.mean(rho.detach()), rtol=1e-6)

    def test_gaussian(self):
        table = LogMTable(2.0, 5.0)
        rho = torch.tensor([0.5, 4.0], dtype=torch.float64)
        self.assertAllClose(table.log_M(rho), -rho / 2)
        self.assertAllClose(table.mean(rho), torch.ones(2, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
