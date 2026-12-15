#!/usr/bin/env python3
# Mostly copied from https://raw.githubusercontent.com/pyro-ppl/pyro/dev/tests/distributions/test_delta.py

import math
import unittest

import numpy as np
import torch

from qpytorch.distributions import QExponential
from qpytorch.test import BaseTestCase


class TestQExponential(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.m = torch.tensor([3.0])
        self.ms = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
        self.ms_expanded = self.ms.expand(4, 3)
        self.v = torch.tensor([1.0])
        self.vs = torch.tensor([[1.0], [1.0], [1.0], [1.0]])
        self.vs_expanded = self.vs.expand(4, 3)
        self.q = torch.tensor(1.0)
        self.test_data = torch.tensor([[3.0], [3.0], [3.0]])
        self.batch_test_data_1 = torch.arange(0.0, 4.0).unsqueeze(1).expand(4, 3)
        self.batch_test_data_2 = torch.arange(4.0, 8.0).unsqueeze(1).expand(4, 3)
        self.batch_test_data_3 = torch.Tensor([[3.0], [3.0], [3.0], [3.0]])
        self.expected_support = [[[0.0], [1.0], [2.0], [3.0]]]
        self.expected_support_non_vec = [[3.0]]
        self.analytic_mean = 3.0
        self.analytic_var = 1.0
        self.n_samples = 100000

    def test_log_prob_sum(self):
        # q = 1: the consistent univariate q-ED is Laplace with scale 2*sigma, density exp(-|x-mu|/(2 sigma))/(4 sigma)
        log_px_torch = QExponential(self.m, self.v, self.q).log_prob(self.test_data).sum()
        self.assertAlmostEqual(log_px_torch.item(), -3 * math.log(4.0), places=5)

    def test_batch_log_prob(self):
        log_px_torch = QExponential(self.ms_expanded, self.vs_expanded, self.q).log_prob(self.batch_test_data_1).data
        self.assertAlmostEqual(log_px_torch.sum().item(), -12 * math.log(4.0), places=4)
        log_px_torch = QExponential(self.ms_expanded, self.vs_expanded, self.q).log_prob(self.batch_test_data_2).data
        self.assertAlmostEqual(log_px_torch.sum().item(), -12 * (math.log(4.0) + 2.0), places=4)

    def test_log_prob_generalized_normal(self):
        # exponential power density for any q: exp(-|z|^q / 2) / (2^(1+1/q) Gamma(1+1/q) sigma)
        x = torch.linspace(-4, 4, 17, dtype=torch.double)
        for q in (0.5, 1.0, 1.5, 2.0):
            dist = QExponential(torch.tensor(0.3, dtype=torch.double), torch.tensor(1.7, dtype=torch.double), q)
            z = (x - 0.3) / 1.7
            expected = -0.5 * z.abs().pow(q) - (1 + 1 / q) * math.log(2) - math.lgamma(1 + 1 / q) - math.log(1.7)
            self.assertAllClose(dist.log_prob(x), expected, rtol=1e-6, atol=1e-6)

    def test_batch_log_prob_shape(self):
        assert QExponential(self.ms, self.vs, self.q).log_prob(self.batch_test_data_3).size() == (4, 1)
        assert QExponential(self.m, self.v, self.q).log_prob(self.batch_test_data_3).size() == (4, 1)

    def test_mean_and_var(self):
        # q = 1: Laplace with scale 2, whose variance is 8 = kappa_1 (the rescalor squared)
        torch.manual_seed(0)  # Monte Carlo check
        dist = QExponential(self.m, self.v, self.q)
        self.assertAlmostEqual(dist.rescalor.square().item(), 8.0, places=5)
        torch_samples = dist.rsample(torch.Size([self.n_samples])).detach().cpu().numpy()
        torch_mean = np.mean(torch_samples)
        torch_var = np.var(torch_samples)
        self.assertLess(abs(torch_mean - self.analytic_mean), 5e-2)
        self.assertLess(abs(torch_var / (8 * self.analytic_var) - 1), 3e-2)
        # rescaled samples have variance sigma^2
        rescaled = dist.rsample(torch.Size([self.n_samples]), rescale=True).detach().cpu().numpy()
        self.assertLess(abs(np.var(rescaled) / self.analytic_var - 1), 3e-2)

    def test_cdf_icdf(self):
        dist = QExponential(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 2.0]), torch.tensor(1.0))
        x = torch.tensor([0.5, -1.0])
        z = ((x - dist.loc) / dist.scale).abs()
        laplace_cdf = torch.where(x >= dist.loc, 1 - 0.5 * torch.exp(-z / 2), 0.5 * torch.exp(-z / 2))
        self.assertAllClose(dist.cdf(x), laplace_cdf, rtol=1e-4, atol=1e-4)
        self.assertAllClose(dist.icdf(dist.cdf(x)), x, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    unittest.main()