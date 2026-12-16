#!/usr/bin/env python3
"""
Distributions: task-major multitask events, broadcast batches, scalar mixing laws, inference mode, rho = 0, and
(follow-up review) untilted laws whose tilt requires a gradient.
"""

import math
import unittest

import torch
from linear_operator.operators import DenseLinearOperator, LowRankRootLinearOperator

from qpytorch.distributions import (
    MultitaskMultivariateQExponential,
    MultivariateQExponential,
    QExponential,
    QExponentialMixing,
)
from qpytorch.distributions.qexponential_mixing import log_M
from qpytorch.legacy.distributions import MultitaskMultivariateQExponential as LegacyMultitaskMultivariateQExponential
from qpytorch.legacy.distributions import MultivariateQExponential as LegacyMultivariateQExponential
from qpytorch.test import BaseTestCase


class TestTaskMajorEvent(BaseTestCase, unittest.TestCase):
    """`interleaved=False` means a task-major flattened event (review P2)."""

    seed = 0

    def setUp(self):
        super().setUp()
        n, t = 3, 2
        a = torch.randn(n * t, n * t, dtype=torch.float64)
        self.covar = a @ a.T + torch.eye(n * t, dtype=torch.float64)  # task-major
        self.mean = torch.randn(n, t, dtype=torch.float64)
        self.value = torch.randn(n, t, dtype=torch.float64)
        self.perm = torch.arange(n * t).view(t, n).t().reshape(-1)  # interleaved position -> task-major index

    def test_log_prob(self):
        for q in [2.0, 1.0]:
            power = torch.tensor(q, dtype=torch.float64)
            task_major = MultitaskMultivariateQExponential(self.mean, self.covar, power=power, interleaved=False)
            interleaved = MultitaskMultivariateQExponential(
                self.mean, self.covar[self.perm][:, self.perm], power=power, interleaved=True
            )
            flat = MultivariateQExponential(self.mean.T.reshape(-1), self.covar, power=power)
            reference = flat.log_prob(self.value.T.reshape(-1))
            self.assertAllClose(task_major.log_prob(self.value), reference)
            self.assertAllClose(interleaved.log_prob(self.value), reference)
            self.assertAllClose(task_major.to_interleaved().covariance_matrix, interleaved.covariance_matrix)
        legacy = LegacyMultitaskMultivariateQExponential(
            self.mean, self.covar, power=torch.tensor(1.0, dtype=torch.float64), interleaved=False
        )
        flat = LegacyMultivariateQExponential(
            self.mean.T.reshape(-1), self.covar, power=torch.tensor(1.0, dtype=torch.float64)
        )
        self.assertAllClose(legacy.log_prob(self.value), flat.log_prob(self.value.T.reshape(-1)))

    def test_base_samples_round_trip(self):
        for cls in [MultitaskMultivariateQExponential, LegacyMultitaskMultivariateQExponential]:
            dist = cls(self.mean, self.covar, power=torch.tensor(1.0, dtype=torch.float64), interleaved=False)
            base = dist.get_base_samples(torch.Size([4]))
            samples = dist.rsample(base_samples=base)
            self.assertEqual(samples.shape, torch.Size([4, 3, 2]))
            # the samples are the reparameterization of the same (task-major) base samples
            root = torch.linalg.cholesky(dist.lazy_covariance_matrix.to_dense())
            flat_base = base.transpose(-1, -2).reshape(4, -1)
            if cls is LegacyMultitaskMultivariateQExponential:
                root = dist.lazy_covariance_matrix.root_decomposition().root.to_dense()
            expected = (self.mean.T.reshape(-1) + flat_base @ root.mT).view(4, 2, 3).transpose(-1, -2)
            self.assertAllClose(samples, expected, rtol=1e-6, atol=1e-6)


class TestBroadcastBatch(BaseTestCase, unittest.TestCase):
    """Sampling a batch of covariances with one shared mean (review P10)."""

    seed = 0

    def test_rsample_shapes(self):
        a = torch.randn(2, 3, 3)
        covar = a @ a.mT + torch.eye(3)
        for q in [2.0, 1.0]:
            for c in [covar, DenseLinearOperator(covar)]:
                dist = MultivariateQExponential(torch.zeros(3), c, power=torch.tensor(q))
                self.assertEqual(dist.rsample().shape, torch.Size([2, 3]))
                self.assertEqual(dist.rsample(torch.Size([4])).shape, torch.Size([4, 2, 3]))
                base = dist.get_base_samples(torch.Size([5]))
                self.assertEqual(dist.rsample(base_samples=base).shape, torch.Size([5, 2, 3]))
                self.assertEqual(dist.expand(torch.Size([3, 2])).rsample().shape, torch.Size([3, 2, 3]))
        low_rank = MultivariateQExponential(
            torch.zeros(5), LowRankRootLinearOperator(torch.randn(2, 5, 2)), power=torch.tensor(1.0)
        )
        self.assertEqual(low_rank.rsample(base_samples=torch.randn(7, 2, 2)).shape, torch.Size([7, 2, 5]))

    def test_multitask_expand(self):
        for covar in [torch.eye(6), DenseLinearOperator(torch.eye(6))]:
            dist = MultitaskMultivariateQExponential(torch.zeros(3, 2), covar, power=torch.tensor(1.0))
            self.assertEqual(dist.expand(torch.Size([4])).rsample().shape, torch.Size([4, 3, 2]))


class TestMixingLaw(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_scalar_shapes(self):
        # review P8: a scalar mixing law gives scalar draws and quantiles
        mixing = QExponentialMixing(torch.tensor(1.0))
        self.assertEqual(mixing.sample().shape, torch.Size([]))
        self.assertEqual(mixing.rsample().shape, torch.Size([]))
        self.assertEqual(mixing.sample(torch.Size([4])).shape, torch.Size([4]))
        u = torch.tensor(0.3)
        self.assertEqual(mixing.icdf(u).shape, torch.Size([]))
        self.assertEqual(mixing.cdf(mixing.icdf(u)).shape, torch.Size([]))
        batched = QExponentialMixing(torch.tensor(1.0), nu=torch.tensor([2.0]), rho=torch.tensor([1.0]))
        self.assertEqual(batched.sample(torch.Size([4])).shape, torch.Size([4, 1]))

    def test_inference_mode(self):
        # review P6: the quadrature tables build their own autograd graphs
        dist = MultivariateQExponential(
            torch.zeros(3), torch.eye(3), power=torch.tensor(1.0), nu=torch.tensor(2.0), rho=torch.tensor(3.0)
        )
        value = torch.tensor([0.3, -0.2, 0.5])
        with torch.no_grad():
            expected = dist.log_prob(value)
        with torch.inference_mode():
            self.assertAllClose(dist.log_prob(value), expected)
            mixing = QExponentialMixing(torch.tensor(0.7), nu=torch.tensor(1.5), rho=torch.tensor(2.5))
            self.assertTrue(bool(torch.isfinite(mixing.mean)))
        nu = torch.tensor(2.0, requires_grad=True)
        QExponentialMixing(torch.tensor(1.0), nu=nu, rho=torch.tensor(3.0)).mean.backward()
        self.assertTrue(bool(torch.isfinite(nu.grad)))

    def test_rho_zero_boundary(self):
        # review P7: at rho = 0, M_nu(0) = E[xi^(nu/2)], finite iff nu < q + 1
        q = torch.tensor(1.0, dtype=torch.float64)
        self.assertTrue(math.isinf(float(log_M(q, torch.tensor(2.0, dtype=torch.float64), torch.tensor(0.0)))))
        # log M_{1/2}(0) = log E[xi^(1/4)]: continuous in rho at 0
        nu = torch.tensor(0.5, dtype=torch.float64)
        self.assertAllClose(
            log_M(q, nu, torch.tensor(0.0, dtype=torch.float64)),
            log_M(q, nu, torch.tensor(1e-9, dtype=torch.float64)),
            rtol=1e-6,
            atol=1e-6,
        )
        with self.assertRaises(ValueError):
            QExponentialMixing(q, nu=torch.tensor(2.0), rho=torch.tensor(0.0), validate_args=True)
        mixing = QExponentialMixing(q, nu=torch.tensor(-1.0), rho=torch.tensor(0.0))
        nearby = QExponentialMixing(q, nu=torch.tensor(-1.0), rho=torch.tensor(1e-9))
        self.assertAllClose(mixing.mean, nearby.mean, rtol=1e-4, atol=1e-6)
        self.assertAllClose(mixing.mean_log, nearby.mean_log, rtol=1e-4, atol=1e-6)


class TestMixingAtRhoZero(BaseTestCase, unittest.TestCase):
    """The KL divergence and the derivative of log M at the boundary rho = 0 (review R7)."""

    seed = 0

    def test_kl_divergence(self):
        q = torch.tensor(1.0, dtype=torch.float64)
        zero = torch.tensor(0.0, dtype=torch.float64)
        p = QExponentialMixing(q, nu=zero, rho=zero)
        # E_p[xi] is infinite for q = 1: KL(p || F^(0, 2)) is infinite, KL(p || p) is 0
        self.assertEqual(float(torch.distributions.kl_divergence(p, QExponentialMixing(q, nu=zero, rho=zero + 2))),
                         math.inf)
        self.assertAllClose(torch.distributions.kl_divergence(p, p), zero, atol=1e-10, rtol=0)
        # q = 1.5, nu = 0: E_p[xi] is finite; KL(p || F^(0, rho)) = rho E_p[xi] / 2 + log M_0(rho)
        q = torch.tensor(1.5, dtype=torch.float64)
        p = QExponentialMixing(q, nu=zero, rho=zero)
        rho = torch.tensor(2.0, dtype=torch.float64)
        expected = 0.5 * rho * p.mean + log_M(q, zero, rho)
        self.assertAllClose(torch.distributions.kl_divergence(p, QExponentialMixing(q, nu=zero, rho=rho)), expected,
                            rtol=1e-6, atol=1e-8)

    def test_kl_gradient_at_equal_rho(self):
        q = torch.tensor(1.3, dtype=torch.float64)

        def kl(nu1, rho1):
            return torch.distributions.kl_divergence(
                QExponentialMixing(q, nu=nu1, rho=rho1),
                QExponentialMixing(q, nu=torch.tensor(1.0, dtype=torch.float64), rho=torch.tensor(2.0).double()),
            )

        nu1 = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
        rho1 = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)  # rho_1 = rho_2
        kl(nu1, rho1).backward()
        h = 1e-5
        with torch.no_grad():
            fd_rho = (kl(nu1, rho1 + h) - kl(nu1, rho1 - h)) / (2 * h)
            fd_nu = (kl(nu1 + h, rho1) - kl(nu1 - h, rho1)) / (2 * h)
        self.assertAllClose(rho1.grad, fd_rho, rtol=1e-5, atol=1e-7)
        self.assertAllClose(nu1.grad, fd_nu, rtol=1e-5, atol=1e-7)

    def test_log_M_right_derivative(self):
        q = torch.tensor(1.5, dtype=torch.float64)
        zero = torch.tensor(0.0, dtype=torch.float64)
        rho = zero.clone().requires_grad_(True)
        log_M(q, zero, rho).backward()
        # d log M_0 / d rho at 0 = -E[xi] / 2 under the untilted law
        self.assertAllClose(rho.grad, -0.5 * QExponentialMixing(q).mean, rtol=1e-8, atol=1e-10)
        # a zero residual at the mode keeps finite gradients (E[xi] infinite for nu >= q - 1)
        loc = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
        for power in [1.0, 1.5]:
            lp = QExponential(loc, torch.tensor(1.0, dtype=torch.float64), torch.tensor(power).double()).log_prob(
                torch.tensor(0.3, dtype=torch.float64)
            )
            lp.backward()
            self.assertTrue(bool(torch.isfinite(loc.grad)))
            loc.grad = None


class TestDifferentiableZeroTilt(BaseTestCase, unittest.TestCase):
    """An untilted law whose tilt requires a gradient keeps the derivatives at nu = rho = 0 (follow-up review)."""

    seed = 0

    def _zero(self, requires_grad=False):
        return torch.tensor(0.0, dtype=torch.float64, requires_grad=requires_grad)

    def test_log_normalizer(self):
        q = torch.tensor(1.5, dtype=torch.float64)
        nu, rho = self._zero(True), self._zero(True)
        mixing = QExponentialMixing(q, nu=nu, rho=rho)
        value = mixing.log_normalizer()
        d_nu, d_rho = torch.autograd.grad(value, [nu, rho])
        untilted = QExponentialMixing(q)
        self.assertAlmostEqual(value.item(), 0.0, places=12)
        # d log M / d nu = E[log xi] / 2, d log M / d rho = -E[xi] / 2 under the untilted law
        self.assertAllClose(d_nu, 0.5 * untilted.mean_log, rtol=1e-8, atol=1e-10)
        self.assertAllClose(d_rho, -0.5 * untilted.mean, rtol=1e-8, atol=1e-10)
        h = 1e-6  # a positive-side finite difference in nu
        fd_nu = QExponentialMixing(q, nu=self._zero() + h, rho=self._zero()).log_normalizer() / h
        self.assertAllClose(d_nu, fd_nu, rtol=1e-4, atol=1e-6)
        # without a gradient, the constant fast path
        self.assertEqual(untilted.log_normalizer().item(), 0.0)

    def test_kl_divergence(self):
        for power in [0.8, 1.0, 1.5]:
            q = torch.tensor(power, dtype=torch.float64)
            params = [self._zero(True) for _ in range(4)]
            kl = torch.distributions.kl_divergence(
                QExponentialMixing(q, nu=params[0], rho=params[1]), QExponentialMixing(q, nu=params[2], rho=params[3])
            )
            self.assertAlmostEqual(kl.item(), 0.0, places=10)
            grads = torch.autograd.grad(kl, params)
            for grad in grads:  # the KL is minimal (zero) at equal laws: zero right derivatives, and no NaN at q <= 1
                self.assertTrue(bool(torch.isfinite(grad)))
                self.assertAlmostEqual(grad.item(), 0.0, places=8)
            h = 1e-6  # a positive-side finite difference in the second law's nu
            with torch.no_grad():
                fd_nu = torch.distributions.kl_divergence(
                    QExponentialMixing(q, nu=self._zero(), rho=self._zero()),
                    QExponentialMixing(q, nu=self._zero() + h, rho=self._zero()),
                ) / h
            self.assertLess(abs(fd_nu.item()), 1e-4)

    def test_distribution_values(self):
        x = torch.tensor([-1.3, 0.0, 0.4], dtype=torch.float64)
        loc, scale = torch.zeros(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64)
        for power in [0.8, 1.0, 1.5]:
            q = torch.tensor(power, dtype=torch.float64)
            nu, rho = self._zero(True), self._zero(True)
            constant = QExponential(loc, scale, q)
            differentiable = QExponential(loc, scale, q, nu=nu, rho=rho)
            for name in ["log_prob", "cdf"]:
                self.assertAllClose(getattr(differentiable, name)(x), getattr(constant, name)(x), rtol=1e-6, atol=1e-8)
            # the entropy keeps its closed form; the gradient comes from the tilted computation
            entropy = differentiable.entropy()
            self.assertAllClose(entropy, constant.entropy(), rtol=1e-12, atol=1e-12)
            self.assertAllClose(differentiable.rescalor, constant.rescalor, rtol=1e-8, atol=1e-10)
            grads = torch.autograd.grad(entropy.sum() + differentiable.log_prob(x).sum(), [nu, rho], allow_unused=True)
            self.assertIsNotNone(grads[0])
            self.assertTrue(bool(torch.isfinite(grads[0])))


if __name__ == "__main__":
    unittest.main()
