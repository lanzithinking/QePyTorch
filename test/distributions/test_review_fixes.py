#!/usr/bin/env python3
"""Distributions: task-major multitask events, broadcast batches, scalar mixing laws, inference mode, rho = 0."""

import math
import unittest

import torch
from linear_operator.operators import DenseLinearOperator, LowRankRootLinearOperator

from qpytorch.distributions import (
    MultitaskMultivariateQExponential,
    MultivariateQExponential,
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


if __name__ == "__main__":
    unittest.main()
