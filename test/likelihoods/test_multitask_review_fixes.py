#!/usr/bin/env python3
"""Multitask likelihoods: cross-task noise blocks (review P4) and fixed noise (review P5)."""

import math
import unittest
import warnings

import torch

import qpytorch
from qpytorch.distributions import (
    MultitaskMultivariateNormal,
    MultitaskMultivariateQExponential,
    MultivariateQExponential,
)
from qpytorch.test import BaseTestCase


class TestCrossTaskBlocks(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.n, self.t = 4, 3
        a = torch.randn(self.n * self.t, self.n * self.t, dtype=torch.float64) * 0.3
        self.S = a @ a.T + 0.2 * torch.eye(self.n * self.t, dtype=torch.float64)
        self.m = torch.randn(self.n, self.t, dtype=torch.float64)
        self.y = self.m + torch.randn(self.n, self.t, dtype=torch.float64)

    def _setup(self, q):
        power = torch.tensor(q, dtype=torch.float64)
        kwargs = dict(power=power) if q == 2 else dict(power=power, nu=6.0, rho=4.0)
        f = MultitaskMultivariateQExponential(self.m, self.S, **kwargs)
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=self.t, rank=2, power=power)
        likelihood = likelihood.double()
        with torch.no_grad():
            likelihood.task_noise_covar_factor.copy_(torch.randn(self.t, 2, dtype=torch.float64) * 0.5)
            likelihood.noise = 0.1
        return f, likelihood, kwargs

    def test_expected_log_prob(self):
        # exact formula with the full t x t noise block of each row, against Monte Carlo
        for q in [2.0, 1.0]:
            f, likelihood, _ = self._setup(q)
            with torch.no_grad():
                ell = likelihood.expected_log_prob(self.y, f)
                sigma = likelihood._shaped_noise_covar(torch.Size([self.n, self.t])).to_dense()[: self.t, : self.t]
                num = 200000
                gen = torch.Generator().manual_seed(1)
                xi = f.mixing.sample(torch.Size([num])) if q != 2 else torch.ones(num, dtype=torch.float64)
                z = torch.randn(num, self.n * self.t, generator=gen, dtype=torch.float64)
                fs = (self.m.reshape(-1) + z @ torch.linalg.cholesky(self.S).T / xi.sqrt().unsqueeze(-1))
                res = self.y - fs.view(num, self.n, self.t)
                chol = torch.linalg.cholesky(sigma)
                quad = (res * torch.cholesky_solve(res.unsqueeze(-1), chol).squeeze(-1)).sum(-1)
                logdet = 2 * chol.diagonal().log().sum()
                lp = -0.5 * (
                    logdet + self.t * math.log(2 * math.pi) - self.t * xi.log().unsqueeze(-1) + xi.unsqueeze(-1) * quad
                )
            self.assertEqual(ell.shape, torch.Size([self.n]))
            self.assertAllClose(ell, lp.mean(0), rtol=0, atol=6 * float(lp.std(0).max()) / math.sqrt(num))

    def test_log_marginal(self):
        # each row of tasks has the density of its t-dimensional marginal; missing tasks drop out
        for q in [2.0, 1.0]:
            f, likelihood, kwargs = self._setup(q)
            with torch.no_grad():
                lm = likelihood.log_marginal(self.y, f)
                V = likelihood.marginal(f).covariance_matrix
                for i in range(self.n):
                    idx = torch.arange(i * self.t, (i + 1) * self.t)
                    ref = MultivariateQExponential(self.m[i], V[idx][:, idx], **kwargs).log_prob(self.y[i])
                    self.assertAllClose(lm[i], ref, rtol=1e-6, atol=1e-6)
                y_nan = self.y.clone()
                y_nan[2, 1] = float("nan")
                with qpytorch.settings.observation_nan_policy("fill"):
                    lm_fill = likelihood.log_marginal(y_nan, f)
                keep, idx = torch.tensor([0, 2]), torch.tensor([2 * self.t, 2 * self.t + 2])
                ref = MultivariateQExponential(self.m[2, keep], V[idx][:, idx], **kwargs).log_prob(self.y[2, keep])
                self.assertAllClose(lm_fill[2], ref, rtol=1e-6, atol=1e-6)
                self.assertAllClose(lm_fill[[0, 1, 3]], lm[[0, 1, 3]])


class TestFixedNoiseMultitask(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.n, self.t = 4, 3
        a = torch.randn(self.n * self.t, self.n * self.t, dtype=torch.float64) * 0.3
        self.S = a @ a.T + 0.2 * torch.eye(self.n * self.t, dtype=torch.float64)
        self.m = torch.randn(self.n, self.t, dtype=torch.float64)
        self.noise = torch.rand(self.n, self.t, dtype=torch.float64) + 0.1  # (data point, task)
        self.perm = torch.arange(self.n * self.t).view(self.t, self.n).t().reshape(-1)

    def _cases(self):
        power = torch.tensor(1.0, dtype=torch.float64)
        yield (
            qpytorch.likelihoods.MultitaskFixedNoiseQExponentialLikelihood,
            MultitaskMultivariateQExponential,
            dict(power=power, nu=3.0, rho=2.0),
            dict(power=power),
        )
        yield qpytorch.likelihoods.MultitaskFixedNoiseGaussianLikelihood, MultitaskMultivariateNormal, {}, {}

    def test_noise_order(self):
        for Lik, Dist, dist_kwargs, lik_kwargs in self._cases():
            for per_task in [True, False]:
                noise = self.noise.T.contiguous() if per_task else self.noise[:, 0].contiguous()
                expected = self.noise if per_task else self.noise[:, :1].expand(self.n, self.t)
                likelihood = Lik(num_tasks=self.t, noise=noise, **lik_kwargs)
                for interleaved in [True, False]:
                    S = self.S if interleaved else self.S[self.perm.argsort()][:, self.perm.argsort()]
                    f = Dist(self.m, S, interleaved=interleaved, **dist_kwargs)
                    added = (likelihood.marginal(f).covariance_matrix - S).diagonal()
                    target = expected.reshape(-1) if interleaved else expected.T.reshape(-1)
                    self.assertAllClose(added, target)
                out = likelihood(torch.zeros(self.n, self.t, dtype=torch.float64))
                variance = out.variance if Dist is MultitaskMultivariateNormal else out.base_dist.scale.square()
                self.assertAllClose(variance, expected)

    def test_test_noise_and_additional_noise(self):
        for Lik, Dist, dist_kwargs, lik_kwargs in self._cases():
            likelihood = Lik(num_tasks=self.t, noise=self.noise.T.contiguous(), **lik_kwargs)
            eye = torch.eye(2 * self.t, dtype=torch.float64)
            f_test = Dist(torch.zeros(2, self.t, dtype=torch.float64), eye, **dist_kwargs)
            out = likelihood.marginal(f_test, noise=torch.full((2,), 0.5, dtype=torch.float64))
            self.assertAllClose(out.covariance_matrix.diagonal() - 1.0, 0.5 * torch.ones(2 * self.t, dtype=torch.float64))
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                likelihood.marginal(f_test)
            self.assertTrue(any("did not match the size" in str(x.message) for x in w))
            noise = self.noise.T.contiguous()
            likelihood = Lik(num_tasks=self.t, noise=noise, learn_additional_noise=True, **lik_kwargs)
            likelihood = likelihood.double()
            likelihood.second_noise = torch.tensor([0.25], dtype=torch.float64)
            f = Dist(self.m, self.S, **dist_kwargs)
            added = (likelihood.marginal(f).covariance_matrix - self.S).diagonal()
            self.assertAllClose(added, self.noise.reshape(-1) + 0.25)

    def test_dirichlet(self):
        labels = torch.tensor([0, 2, 1, 2, 0])
        alpha = torch.full((5, 3), 0.01)
        alpha[torch.arange(5), labels] += 1
        sigma2 = torch.log(1 / alpha + 1)
        for Lik, Dist, dist_kwargs, lik_kwargs in [
            (
                qpytorch.likelihoods.MultitaskQExponentialDirichletClassificationLikelihood,
                MultitaskMultivariateQExponential,
                dict(power=torch.tensor(1.0), nu=3.0, rho=2.0),
                dict(power=torch.tensor(1.0)),
            ),
            (qpytorch.likelihoods.MultitaskDirichletClassificationLikelihood, MultitaskMultivariateNormal, {}, {}),
        ]:
            likelihood = Lik(labels, learn_additional_noise=True, **lik_kwargs)
            f = Dist(torch.zeros(5, 3), torch.eye(15), **dist_kwargs)
            added = (likelihood.marginal(f).covariance_matrix - torch.eye(15)).diagonal()
            second = likelihood.second_noise_covar.noise.reshape(1, 3).expand(5, 3)
            self.assertAllClose(added, (sigma2 + second).reshape(-1))
            # test labels need not contain every class
            out = likelihood(Dist(torch.zeros(2, 3), torch.eye(6), **dist_kwargs), targets=torch.tensor([0, 0]))
            self.assertEqual(out.mean.shape, torch.Size([2, 3]))


if __name__ == "__main__":
    unittest.main()
