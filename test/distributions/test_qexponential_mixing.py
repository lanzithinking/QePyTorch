#!/usr/bin/env python3

import math
import unittest

import numpy as np
import torch

from qpytorch.distributions import (
    LogMTable,
    QExponentialMixing,
    qexponential_kappa,
    qexponential_mixing_icdf,
    sample_qexponential_mixing,
)
from qpytorch.distributions.qexponential_mixing import (
    _draw_log_xi,
    _log_density_table,
    _rational_index,
    _TiltedQuadrature,
    _untilted_grid,
    _white_noise_map,
    log_M,
    log_qexponential_mixing_density,
)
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


def _reference_cdf(q, nu, rho, n=200001):
    """The CDF of log xi by the trapezoid rule on n nodes over the window of the adaptive quadrature."""
    dtype = torch.float64
    quad = _TiltedQuadrature(
        torch.tensor(q, dtype=dtype), torch.tensor([nu], dtype=dtype), torch.tensor([rho], dtype=dtype)
    )
    s = torch.linspace(float(quad.nodes.min()), float(quad.nodes.max()), n, dtype=dtype)
    psi = 0.5 * nu * s - 0.5 * rho * s.exp() + log_qexponential_mixing_density(s, torch.tensor(q, dtype=dtype))
    psi = torch.nan_to_num(psi, nan=-math.inf)
    w = torch.exp(psi - psi.max())
    cdf = torch.cat([torch.zeros(1, dtype=dtype), torch.cumsum(0.5 * (w[1:] + w[:-1]) * (s[1:] - s[:-1]), 0)])
    cdf = cdf / cdf[-1]

    def at(log_xi):
        j = torch.searchsorted(s, log_xi).clamp(1, n - 1)
        t = (log_xi - s[j - 1]) / (s[j] - s[j - 1])
        return cdf[j - 1] + t.clamp(0, 1) * (cdf[j] - cdf[j - 1])

    return at


class TestQExponentialMixingFastDraws(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_grid_icdf_accuracy(self):
        u = torch.tensor([1e-6, 1e-3, 0.05, 0.3, 0.5, 0.7, 0.95, 1 - 1e-3, 1 - 1e-6], dtype=torch.float64)
        for q, nu, rho in (
            (0.3, 5.0, 3.0),
            (1.0, 0.0, 0.0),
            (1.0, 69.0, 30.0),
            (1.5, 1.0, 0.0),
            (1.9, 100.0, 80.0),
            (0.7, 1e5, 1e5),
            (1.2, -3.0, 2.0),
        ):
            cdf = _reference_cdf(q, nu, rho)
            one = qexponential_mixing_icdf(q, u, nu=nu, rho=rho)  # one law
            # in a batch with another law (proper also at rho = 0: nu < q + 1)
            batch = qexponential_mixing_icdf(q, u.unsqueeze(-1), nu=torch.tensor([nu, 0.5 * q]), rho=rho)[:, 0]
            for xi in (one, batch):
                self.assertEqual(xi.dtype, torch.float64)
                self.assertLess(float((cdf(xi.log()) - u).abs().max()), 1e-4, msg=f"q={q} nu={nu} rho={rho}")

    def test_grid_icdf_shapes_and_gradient(self):
        nu = torch.tensor([[1.0], [7.0], [30.0]], dtype=torch.float64)
        rho = torch.tensor([0.5, 5.0, 30.0, 200.0], dtype=torch.float64)
        u = torch.rand(6, 3, 4, dtype=torch.float64)
        xi = qexponential_mixing_icdf(1.3, u, nu=nu, rho=rho)
        self.assertEqual(xi.shape, torch.Size([6, 3, 4]))
        for i, j in ((0, 0), (1, 2), (2, 3)):  # each law against its own grid
            single = qexponential_mixing_icdf(1.3, u[:, i, j], nu=float(nu[i, 0]), rho=float(rho[j]))
            self.assertAllClose(single, xi[:, i, j], rtol=1e-3)
        mixing = QExponentialMixing(1.3, nu=nu.expand(3, 4), rho=rho.expand(3, 4))
        self.assertAllClose(mixing.icdf(u, method="grid"), xi, rtol=0, atol=0)
        # the white-noise map xi = F^{-1}(Phi(w)) of the untilted law, differentiable in w
        w = torch.randn(5, dtype=torch.float64, requires_grad=True)
        xi = qexponential_mixing_icdf(1.2, torch.special.ndtr(w))
        xi.sum().backward()
        eps = 1e-6
        fd = (
            qexponential_mixing_icdf(1.2, torch.special.ndtr(w.detach() + eps))
            - qexponential_mixing_icdf(1.2, torch.special.ndtr(w.detach() - eps))
        ) / (2 * eps)
        self.assertAllClose(w.grad, fd, rtol=1e-4)
        self.assertAllClose(xi.detach(), qexponential_mixing_icdf(1.2, torch.special.ndtr(w.detach())), rtol=1e-12)
        self.assertTrue(bool((qexponential_mixing_icdf(2.0, u) == 1).all()))

    def test_untilted_cache(self):
        # the cached untilted quadrature gives the values of a fresh one
        u = torch.rand(7, 3, dtype=torch.float64)
        for q in (0.5, 1.0, 1.7):
            cached = QExponentialMixing(q, nu=torch.zeros(3), rho=torch.zeros(3))
            # a tilt that needs gradients is not shared: its quadrature is built for the batch
            fresh = QExponentialMixing(q, nu=torch.zeros(3, requires_grad=True), rho=torch.zeros(3))
            self.assertTrue(torch.equal(cached.icdf(u), fresh.icdf(u).detach()))
            for moment in (
                "mean_inverse",
                "mean_log",
            ):  # up to rounding (autograd may order the operations differently)
                self.assertAllClose(getattr(cached, moment), getattr(fresh, moment).detach(), rtol=1e-13, atol=0)
        # the entropy of the untilted law for q = 1: 1/xi ~ Exp with mean 8
        euler = 0.5772156649015329
        self.assertAllClose(
            QExponentialMixing(1.0).entropy(), torch.tensor(1 - math.log(8) + 2 * euler, dtype=torch.float64), rtol=1e-6
        )

    def test_sample_methods(self):
        nu = torch.tensor([3.0, 70.0], dtype=torch.float64)
        rho = torch.tensor([1.0, 35.0], dtype=torch.float64)
        for q in (1.0, 1.4):
            mixing = QExponentialMixing(q, nu=nu, rho=rho)
            for method in ("auto", "grid", "quadrature") + (("exact",) if q == 1.0 else ()):
                a = mixing.sample(torch.Size([5]), method=method, generator=torch.Generator().manual_seed(3))
                b = mixing.sample(torch.Size([5]), method=method, generator=torch.Generator().manual_seed(3))
                self.assertEqual(a.shape, torch.Size([5, 2]))
                self.assertFalse(a.requires_grad)
                self.assertTrue(torch.equal(a, b))
                c = sample_qexponential_mixing(
                    q,
                    (5,),
                    method=method if method != "quadrature" else "grid",
                    nu=nu,
                    rho=rho,
                    generator=torch.Generator().manual_seed(3),
                )
                if method != "quadrature":
                    self.assertTrue(torch.equal(a, c))
            torch.manual_seed(4)
            a = mixing.sample(torch.Size([3]), method="quadrature")
            torch.manual_seed(4)
            self.assertTrue(torch.equal(a, mixing.rsample(torch.Size([3]))))
        self.assertEqual(
            sample_qexponential_mixing(1.0, (4,), nu=2.0, rho=torch.ones(3, 1)).shape, torch.Size([4, 3, 1])
        )
        self.assertEqual(sample_qexponential_mixing(1.2, (), nu=2.0, rho=1.0).shape, torch.Size([]))
        self.assertTrue(bool((sample_qexponential_mixing(2.0, (4,), nu=3.0, rho=1.0) == 1).all()))
        with self.assertRaises(ValueError):
            QExponentialMixing(1.2, nu=3.0, rho=1.0).sample(method="exact")
        with self.assertRaises(ValueError):
            sample_qexponential_mixing(1.0, (3,), method="kanter", nu=3.0, rho=1.0)
        with self.assertRaises(ValueError):
            QExponentialMixing(1.0).sample(method="other")

    def test_tilted_draws_moments(self):
        # draws (exact for q = 1, on the grid otherwise) against the quadrature moments of log xi
        n = 40000
        gen = torch.Generator().manual_seed(5)
        for q, nu, rho in (
            (1.0, 69.0, 35.0),
            (1.0, 1.0, 1.0),
            (1.0, 0.5, 0.0),
            (1.0, -3.0, 2.0),
            (0.6, 5.0, 3.0),
            (1.7, 100.0, 60.0),
            (1.3, 1e6, 1e6),
        ):
            mixing = QExponentialMixing(q, nu=nu, rho=rho)
            nodes, log_w = mixing.gauss_rule(16)
            mean = float((log_w.exp() * nodes.log()).sum())
            sd = math.sqrt(float((log_w.exp() * (nodes.log() - mean) ** 2).sum()))
            for draw in (
                lambda: mixing.sample(torch.Size([n]), generator=gen),
                lambda: torch.stack([mixing.sample(generator=gen) for _ in range(500)]),  # one draw at a time
            ):
                log_xi = draw().log()
                m = log_xi.numel()
                self.assertLess(abs(float(log_xi.mean()) - mean), 5 * sd / math.sqrt(m), msg=f"q={q} nu={nu} rho={rho}")
                self.assertLess(abs(float(log_xi.std()) / sd - 1), 6 * math.sqrt(2 / m) + 0.01, msg=f"q={q} nu={nu}")

    def test_sampler_helpers(self):
        # the float helpers of the MCMC samplers: one draw of log xi, the log density, the white-noise map
        cpu = torch.device("cpu")
        for q in (0.4, 1.0, 1.6):
            table = _log_density_table(q, cpu)
            s = torch.linspace(float(table.s[100]), float(table.s[-100]), 7, dtype=torch.float64)
            floats = torch.tensor([table.log_density_float(float(v)) for v in s], dtype=torch.float64)
            self.assertAllClose(floats, table(s), rtol=1e-12)
            # beyond the table: the far-left form, equal to the direct density
            direct = float(log_qexponential_mixing_density(torch.tensor([table.s_lo - 1.0], dtype=torch.float64), q))
            self.assertLess(abs(table.log_density_float(table.s_lo - 1.0) / direct - 1.0), 1e-12)
            self.assertEqual(table.log_density_float(-math.inf), -math.inf)
            gen = torch.Generator().manual_seed(6)
            draws = torch.tensor([_draw_log_xi(q, 30.0, 12.0, gen) for _ in range(4000)], dtype=torch.float64)
            nodes, log_w = QExponentialMixing(q, nu=30.0, rho=12.0).gauss_rule(16)
            mean = float((log_w.exp() * nodes.log()).sum())
            sd = math.sqrt(float((log_w.exp() * (nodes.log() - mean) ** 2).sum()))
            self.assertLess(abs(float(draws.mean()) - mean), 5 * sd / math.sqrt(4000), msg=f"q={q}")
            self.assertLess(abs(float(draws.std()) / sd - 1), 0.07, msg=f"q={q}")
            # s = log F^{-1}(Phi(w)) by the table against the inverse CDF itself
            law, table = _untilted_grid(q, cpu, True), _white_noise_map(q, cpu)
            w = torch.cat([torch.linspace(-6, 6, 2001, dtype=torch.float64), torch.tensor([-9.0, -20.0])])
            direct = torch.from_numpy(law.icdf(torch.special.ndtr(w).numpy()))
            self.assertLess(float((table(w) - direct).abs().max()), 1e-6, msg=f"q={q}")
            self.assertLess(float((torch.from_numpy(table.numpy(w.numpy())) - direct).abs().max()), 1e-6)
            self.assertTrue(torch.equal(table(w[-2:]), direct[-2:]))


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

    def test_numbers_and_arrays(self):
        # numbers and NumPy arrays (for scalar loops): the interpolation of the tensor path, to rounding
        rho = np.concatenate([np.exp(np.linspace(-25.0, 65.0, 301)), [0.0, 1.0, 16384.0]])
        for q, nu in ((1.0, 16384), (0.5, 3), (2.0, 7)):
            table = LogMTable(q, nu)
            ref = torch.as_tensor(rho, dtype=torch.float64)
            for name in ("log_M", "log_mean", "mean"):
                method = getattr(table, name)
                expected = method(ref).numpy()
                arr = method(rho)
                self.assertIsInstance(arr, np.ndarray)
                np.testing.assert_allclose(arr, expected, rtol=1e-14, atol=1e-300)
                scalars = np.array([method(float(r)) for r in rho])
                self.assertIsInstance(method(1.5), float)
                np.testing.assert_allclose(scalars, expected, rtol=1e-14, atol=1e-300)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestMixedDevices(BaseTestCase, unittest.TestCase):
    # numbers (CPU tensors) or CPU tensors with tensors on a GPU: all on the GPU, values as on the CPU
    def test_mixed_devices(self):
        cuda = torch.device("cuda")
        rho = torch.logspace(-2, 2, 7, dtype=torch.float64)
        ref = log_M(1.0, 4.0, rho)
        for args in (
            (1.0, 4.0, rho.to(cuda)),
            (1.0, torch.tensor(4.0), rho.to(cuda)),
            (torch.tensor(1.0, device=cuda), 4.0, rho),
        ):
            out = log_M(*args)
            self.assertEqual(out.device.type, "cuda")
            self.assertAllClose(out.cpu(), ref)
        law = QExponentialMixing(1.0, nu=3.0, rho=rho.to(cuda))
        self.assertEqual(law.mean.device.type, "cuda")
        self.assertAllClose(law.mean.cpu(), QExponentialMixing(1.0, nu=3.0, rho=rho).mean)
        self.assertEqual(law.sample().device.type, "cuda")
        table = LogMTable(1.0, 4, device=cuda)
        self.assertAllClose(table.log_M(rho.to(cuda)).cpu(), LogMTable(1.0, 4).log_M(rho))
        # numbers and NumPy arrays with a table on the GPU: host values
        self.assertIsInstance(table.mean(1.5), float)
        self.assertAlmostEqual(table.log_M(1.5), LogMTable(1.0, 4).log_M(1.5), places=12)
        self.assertTrue(np.allclose(table.mean(rho.numpy()), LogMTable(1.0, 4).mean(rho).numpy()))


if __name__ == "__main__":
    unittest.main()
