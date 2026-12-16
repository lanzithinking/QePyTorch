#!/usr/bin/env python3
"""
The Gaussian likelihood with a consistent Q-EP input (expected log-likelihood with E[1/xi] S_ii, predictive density
as a mixture over xi) and the Poisson likelihood with the log link.
"""

import math
import unittest

import torch

import qpytorch
import qpytorch.legacy as legacy
from qpytorch.distributions import MultitaskMultivariateQExponential, MultivariateQExponential, QExponentialMixing
from qpytorch.test import BaseTestCase


def _dist(power, nu=0.0, rho=0.0, batch=2, n=5):
    a = torch.randn(batch, n, n, dtype=torch.float64)
    scale = a @ a.mT / n + 0.1 * torch.eye(n, dtype=torch.float64)
    mean = torch.randn(batch, n, dtype=torch.float64)
    return MultivariateQExponential(mean, scale, power=power, nu=nu, rho=rho)


class TestGaussianLikelihoodQEPInput(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.likelihood = qpytorch.likelihoods.GaussianLikelihood().double()
        self.likelihood.noise = 0.3

    def test_expected_log_prob(self):
        nu, rho = torch.tensor([3.0, 40.0], dtype=torch.float64), torch.tensor([2.0, 30.0], dtype=torch.float64)
        for power in (0.7, 1.0, 1.6, 2.0):
            dist = _dist(power, nu, rho)
            y = torch.randn(2, 5, dtype=torch.float64)
            res = self.likelihood.expected_log_prob(y, dist)
            # Var f_i = E[1/xi] S_ii
            e_inv = QExponentialMixing(power, nu, rho).mean_inverse.unsqueeze(-1) if power < 2 else 1.0
            var = dist.variance * e_inv
            expected = -0.5 * (((y - dist.mean) ** 2 + var) / 0.3 + math.log(0.3) + math.log(2 * math.pi))
            self.assertAllClose(res, expected, rtol=1e-10)
        # the legacy Q-EP: the variance is S_ii
        mean, scale = torch.zeros(4, dtype=torch.float64), 2.0 * torch.eye(4, dtype=torch.float64)
        dist = legacy.distributions.MultivariateQExponential(mean, scale, power=torch.tensor(1.0))
        res = self.likelihood.expected_log_prob(torch.ones(4, dtype=torch.float64), dist)
        self.assertAllClose(res, -0.5 * (3.0 / 0.3 + math.log(0.3) + math.log(2 * math.pi)) * torch.ones(4).double())

    def test_log_marginal(self):
        # the predictive density E N(y; m, S_ii / xi + sigma^2), against a fine Gauss rule over xi
        for power, nu, rho in ((1.0, 0.0, 0.0), (1.4, 6.0, 4.0), (0.8, 50.0, 45.0)):
            dist = _dist(power, nu, rho)
            y = torch.randn(2, 5, dtype=torch.float64)
            res = self.likelihood.log_marginal(y, dist)
            xi, log_w = QExponentialMixing(power, nu, rho).gauss_rule(64)
            xi, w = xi.reshape(-1, 1, 1), log_w.exp().reshape(-1, 1, 1)
            var = dist.variance / xi + 0.3
            dens = (w * torch.exp(-0.5 * (y - dist.mean) ** 2 / var) / torch.sqrt(2 * math.pi * var)).sum(0)
            self.assertAllClose(res, dens.log(), rtol=1e-4)  # 32 against 64 nodes
        dist = _dist(2.0)
        y = torch.randn(2, 5, dtype=torch.float64)
        var = dist.variance + 0.3
        expected = -0.5 * ((y - dist.mean) ** 2 / var + var.log() + math.log(2 * math.pi))
        self.assertAllClose(self.likelihood.log_marginal(y, dist), expected)

    def test_missing_targets(self):
        dist = _dist(1.3, torch.tensor([3.0, 10.0]), torch.tensor([2.0, 7.0]))
        y = torch.randn(2, 5, dtype=torch.float64)
        y[:, 1] = float("nan")
        observed = torch.tensor([True, False, True, True, True])
        sub = MultivariateQExponential(
            dist.mean[:, observed], dist.covariance_matrix[:, observed][:, :, observed], **dist.mixing_kwargs
        )
        for method in ("expected_log_prob", "log_marginal"):
            direct = getattr(self.likelihood, method)(y[:, observed], sub)
            with qpytorch.settings.observation_nan_policy("mask"):
                self.assertAllClose(getattr(self.likelihood, method)(y, dist), direct, rtol=1e-10)
            with qpytorch.settings.observation_nan_policy("fill"):
                filled = getattr(self.likelihood, method)(y, dist)
            self.assertAllClose(filled[:, observed], direct, rtol=1e-10)
            self.assertTrue(bool((filled[:, ~observed] == 0).all()))

    def test_multitask(self):
        n, t = 4, 3
        a = torch.randn(n * t, n * t, dtype=torch.float64)
        dist = MultitaskMultivariateQExponential(
            torch.randn(n, t, dtype=torch.float64), a @ a.mT + 0.1 * torch.eye(n * t), power=1.2, nu=3.0, rho=2.0
        )
        likelihood = qpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=t, rank=0).double()
        y = torch.randn(n, t, dtype=torch.float64)
        noise = (likelihood.task_noises + likelihood.noise).expand(n, t)
        var = dist.variance * QExponentialMixing(1.2, 3.0, 2.0).mean_inverse
        expected = -0.5 * (((y - dist.mean) ** 2 + var) / noise + noise.log() + math.log(2 * math.pi))
        self.assertAllClose(likelihood.expected_log_prob(y, dist), expected.sum(-1), rtol=1e-10)
        self.assertEqual(likelihood.log_marginal(y, dist).shape, torch.Size([n]))

    def test_gradient(self):
        nu = torch.tensor([3.0, 10.0], dtype=torch.float64, requires_grad=True)
        dist = _dist(1.3, nu, torch.tensor([2.0, 7.0]))
        y = torch.randn(2, 5, dtype=torch.float64)
        (self.likelihood.expected_log_prob(y, dist).sum() + self.likelihood.log_marginal(y, dist).sum()).backward()
        self.assertTrue(bool(torch.isfinite(nu.grad).all()))
        self.assertTrue(bool((nu.grad != 0).all()))


class TestPoissonLogLink(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_forward(self):
        f = torch.tensor([-2.0, 0.0, 3.0, 100.0], dtype=torch.float64)
        likelihood = qpytorch.likelihoods.PoissonLikelihood(link="exp")
        self.assertAllClose(likelihood(f).rate, torch.exp(f.clamp_max(60.0)))
        y = torch.tensor([1.0, 0.0, 4.0, 2.0], dtype=torch.float64)
        self.assertAllClose(likelihood(f).log_prob(y), torch.distributions.Poisson(f.clamp_max(60).exp()).log_prob(y))
        # the log density stays finite when the rate underflows
        self.assertTrue(bool(torch.isfinite(likelihood(torch.tensor([-1e4])).log_prob(torch.tensor([3.0]))).all()))
        self.assertAllClose(qpytorch.likelihoods.PoissonLikelihood()(f).rate, torch.nn.functional.softplus(f))
        with self.assertRaises(ValueError):
            qpytorch.likelihoods.PoissonLikelihood(link="probit")

    def test_expected_log_prob(self):
        likelihood = qpytorch.likelihoods.PoissonLikelihood(link="exp")
        y = torch.tensor([[0.0, 2.0, 5.0, 1.0, 3.0], [4.0, 0.0, 1.0, 2.0, 6.0]], dtype=torch.float64)
        # Gaussian f: E[y f - e^f] - log y! = y m - e^{m + v/2} - log y!
        dist = _dist(2.0)
        m, v = dist.mean, dist.variance
        expected = y * m - torch.exp(m + v / 2) - torch.lgamma(y + 1)
        self.assertAllClose(likelihood.expected_log_prob(y, dist), expected, rtol=1e-6)
        # consistent Q-EP f: E[e^f | xi] = e^{m + S_ii / (2 xi)}, then a fine Gauss rule over xi
        dist = _dist(1.3, torch.tensor([30.0, 60.0]), torch.tensor([25.0, 70.0]))
        xi, log_w = dist.mixing.gauss_rule(64)
        xi, w = xi.mT.unsqueeze(-1), log_w.exp().mT.unsqueeze(-1)
        m, v = dist.mean, dist.variance
        expected = y * m - (w * torch.exp(m + v / (2 * xi))).sum(0) - torch.lgamma(y + 1)
        self.assertAllClose(likelihood.expected_log_prob(y, dist), expected, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
