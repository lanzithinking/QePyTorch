#!/usr/bin/env python3

import unittest

import torch

from qpytorch.distributions import LocalQExponential, MultivariateQExponential, QExponentialMixing, qexponential_kappa
from qpytorch.test import BaseTestCase


class TestLocalQExponential(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.groups = [0, 0, 1, 2, 2, 2, 1]
        self.loc = torch.linspace(-1, 1, 7, dtype=torch.float64)
        self.scale = torch.linspace(0.5, 2.0, 7, dtype=torch.float64)

    def test_log_prob_is_sum_over_groups(self):
        for q in (0.8, 1.0, 2.0):
            dist = LocalQExponential(self.loc, self.scale, self.groups, power=q)
            x = torch.randn(4, 7, dtype=torch.float64)
            expected = torch.zeros(4, dtype=torch.float64)
            for g in (0, 1, 2):
                idx = [j for j, gj in enumerate(self.groups) if gj == g]
                mvq = MultivariateQExponential(
                    self.loc[idx], torch.diag(self.scale[idx] ** 2), power=torch.tensor(q, dtype=torch.float64)
                )
                expected = expected + mvq.log_prob(x[:, idx])
            self.assertAllClose(dist.log_prob(x), expected, rtol=1e-7, atol=1e-8)
            self.assertEqual(dist.num_groups, 3)
            self.assertEqual(dist.group_sizes.tolist(), [2, 2, 3])

    def test_moments_and_samples(self):
        dist = LocalQExponential(self.loc, self.scale, self.groups, power=1.0)
        self.assertAllClose(dist.mean, self.loc)
        self.assertAllClose(dist.variance, 8.0 * self.scale**2)
        x = dist.rsample(torch.Size([100000]))
        self.assertEqual(x.shape, torch.Size([100000, 7]))
        self.assertLess(float(((x.var(0) / dist.variance) - 1).abs().max()), 0.1)
        # coefficients of one group share their mixing variable: |x_0| and |x_1| are dependent, |x_0| and |x_2| not
        z = ((x - self.loc) / self.scale).abs().log()
        c01 = torch.corrcoef(z[:, [0, 1]].T)[0, 1]
        c02 = torch.corrcoef(z[:, [0, 2]].T)[0, 1]
        self.assertGreater(float(c01), 0.2)
        self.assertLess(abs(float(c02)), 0.02)
        self.assertAllClose(dist.rescalor, qexponential_kappa(1.0).sqrt().to(dist.rescalor))

    def test_posterior_mixing_and_weights(self):
        dist = LocalQExponential(self.loc, self.scale, self.groups, power=1.0)
        x = torch.randn(7, dtype=torch.float64)
        post = dist.posterior_mixing(x)
        self.assertIsInstance(post, QExponentialMixing)
        r = dist.mahalanobis(x)
        self.assertAllClose(post.rho, r)
        self.assertAllClose(post.nu, dist.group_sizes.to(post.nu))
        self.assertAllClose(dist.mixing_weights(x), post.mean, rtol=1e-4)
        self.assertAllClose(dist.mixing_weights(r=r), post.mean, rtol=1e-4)
        # group_sum and expand_groups
        v = torch.arange(7, dtype=torch.float64)
        self.assertEqual(dist.group_sum(v).tolist(), [1.0, 8.0, 12.0])
        self.assertEqual(dist.expand_groups(torch.tensor([1.0, 2.0, 3.0])).tolist(), [1, 1, 2, 3, 3, 3, 2])

    def test_learned_power(self):
        q = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        dist = LocalQExponential(self.loc, self.scale, self.groups, power=q)
        x = torch.randn(3, 7, dtype=torch.float64)
        dist.log_prob(x).sum().backward()
        self.assertTrue(torch.isfinite(q.grad))

    def test_batch(self):
        loc = torch.zeros(2, 7, dtype=torch.float64)
        dist = LocalQExponential(loc, 1.0, self.groups, power=1.0)
        self.assertEqual(dist.batch_shape, torch.Size([2]))
        self.assertEqual(dist.rsample(torch.Size([3])).shape, torch.Size([3, 2, 7]))
        self.assertEqual(dist.log_prob(torch.zeros(5, 2, 7, dtype=torch.float64)).shape, torch.Size([5, 2]))


if __name__ == "__main__":
    unittest.main()
