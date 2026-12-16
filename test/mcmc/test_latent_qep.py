#!/usr/bin/env python3
"""The exact posterior and the MCMC samplers of qpytorch.mcmc.LatentQEP on a small problem."""

import math
import unittest

import torch

import qpytorch
from qpytorch.distributions import QExponentialMixing
from qpytorch.mcmc import elliptical_slice, LatentQEP, robbins_monro
from qpytorch.mcmc.latent import _likelihood_function
from qpytorch.test import BaseTestCase

N, SIGMA = 8, 0.3
INDEX = torch.tensor([0, 2, 3, 5, 7])


def _problem(power, likelihood=None):
    t = torch.linspace(0, 1, N, dtype=torch.float64)
    K = torch.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * 0.3**2)) + 1e-6 * torch.eye(N, dtype=torch.float64)
    y = torch.tensor([0.5, 1.2, 0.9, -0.3, 0.1], dtype=torch.float64)
    if isinstance(likelihood, qpytorch.likelihoods.PoissonLikelihood):
        y = torch.tensor([1.0, 3.0, 2.0, 0.0, 1.0], dtype=torch.float64)  # counts
    if likelihood is None:
        likelihood = qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((5,), SIGMA**2))
    return LatentQEP(K, 0.2, power, y, likelihood, index=INDEX), K, y


def _reference(power, K, y, num_nodes=96):
    """The posterior mean, sd and E[1/xi | y] by a Gauss rule over xi and dense Gaussian algebra."""
    H = torch.eye(N, dtype=torch.float64)[INDEX]
    if power == 2:
        xi, w = torch.ones(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64)
    else:
        xi, log_w = QExponentialMixing(power).gauss_rule(num_nodes)
        w = log_w.exp()
    res = y - 0.2
    log_post, means, variances = [], [], []
    for x in xi:
        S = H @ K @ H.T / x + SIGMA**2 * torch.eye(5, dtype=torch.float64)
        log_post.append(torch.distributions.MultivariateNormal(torch.zeros(5, dtype=torch.float64), S).log_prob(res))
        gain = K @ H.T / x @ torch.linalg.inv(S)
        means.append(0.2 + gain @ res)
        variances.append((K / x - gain @ H @ K / x).diagonal())
    post = torch.stack(log_post) + w.log()
    W = torch.exp(post - torch.logsumexp(post, 0))
    means, variances = torch.stack(means), torch.stack(variances)
    mean = W @ means
    sd = (W @ (variances + means**2) - mean**2).sqrt()
    return mean, sd, float(W @ (1 / xi))


class TestLatentQEP(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_exact(self):
        for power in (0.8, 1.0, 1.5, 2.0):
            model, K, y = _problem(power)
            res = model.exact(num_draws=20000, generator=torch.Generator().manual_seed(1))
            mean, sd, inv_xi = _reference(power, K, y)
            self.assertAllClose(res["mean"], mean, rtol=1e-6, atol=1e-8)
            self.assertAllClose(res["sd"], sd, rtol=1e-6)
            self.assertLess(abs(res["inv_xi"] - inv_xi) / inv_xi, 1e-6)
            self.assertEqual(res["draws"].shape, torch.Size([20000, N]))
            self.assertLess(float(((res["draws"].mean(0) - mean) / sd).abs().max()), 0.05)
            self.assertLess(float((res["draws"].std(0) / sd - 1).abs().max()), 0.05)
            self.assertTrue(bool((res["lower"] < res["mean"]).all() and (res["mean"] < res["upper"]).all()))
            marginal = model.exact(num_draws=20000, generator=torch.Generator().manual_seed(2), joint=False)["draws"]
            self.assertLess(float(((marginal.mean(0) - mean) / sd).abs().max()), 0.05)
            self.assertLess(float((marginal.std(0) / sd - 1).abs().max()), 0.05)
        with self.assertRaises(ValueError):
            _problem(1.0, qpytorch.likelihoods.PoissonLikelihood(link="exp"))[0].exact()

    def _check_draws(self, u, inv_xi, power, tol_mean=0.15, tol_sd=0.15, tol_inv=0.1):
        model, K, y = _problem(power)
        mean, sd, ref_inv = _reference(power, K, y)
        self.assertLess(float(((u.mean(0) - mean) / sd).abs().max()), tol_mean, msg=f"q={power}")
        self.assertLess(float((u.std(0) / sd - 1).abs().max()), tol_sd, msg=f"q={power}")
        self.assertLess(abs(float(inv_xi.mean()) - ref_inv) / ref_inv, tol_inv, msg=f"q={power}")

    def test_gibbs_gaussian(self):
        for power in (1.0, 1.4, 2.0):
            model = _problem(power)[0]
            res = model.gibbs(12000, 1000, 2, torch.Generator().manual_seed(2))
            self.assertEqual(res["u"].shape, torch.Size([5500, N]))
            self.assertEqual(res["inv_xi"].shape, torch.Size([5500]))
            self._check_draws(res["u"], res["inv_xi"], power)
            if power < 2:
                self.assertTrue(0.0 < res["acc_mh"] < 1.0)
            else:
                self.assertTrue(math.isnan(res["acc_mh"]) and bool((res["inv_xi"] == 1).all()))
        # reproducible with a generator
        model = _problem(1.2)[0]
        a = model.gibbs(50, 10, 1, torch.Generator().manual_seed(3))
        b = model.gibbs(50, 10, 1, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a["u"], b["u"]) and torch.equal(a["inv_xi"], b["inv_xi"]))

    def test_gibbs_elliptical_slice(self):
        # the same Gaussian likelihood as a function of f: elliptical slice sampling for u | xi
        y = torch.tensor([0.5, 1.2, 0.9, -0.3, 0.1], dtype=torch.float64)
        model = _problem(1.0, lambda f: -0.5 * ((y - f) ** 2).sum(-1) / SIGMA**2)[0]
        self.assertFalse(model.gaussian)
        res = model.gibbs(20000, 2000, 2, torch.Generator().manual_seed(4))
        self._check_draws(res["u"], res["inv_xi"], 1.0, tol_mean=0.2, tol_sd=0.2, tol_inv=0.15)

    def test_wn_pcn(self):
        for power in (1.0, 2.0):
            model = _problem(power)[0]
            res = model.wn_pcn(30000, 5000, 5, torch.Generator().manual_seed(5), num_chains=8, beta=0.1)
            self.assertEqual(res["u"].shape, torch.Size([8, 5000, N]))
            self.assertEqual(res["inv_xi"].shape, torch.Size([8, 5000]))
            self.assertTrue(0.1 < res["acceptance"] < 0.45)
            self._check_draws(res["u"].reshape(-1, N), res["inv_xi"], power, tol_mean=0.2, tol_sd=0.2, tol_inv=0.15)

    def test_likelihoods(self):
        y = torch.tensor([0.0, 2.0, 1.0, 4.0, 0.0], dtype=torch.float64)
        f = torch.randn(3, 5, dtype=torch.float64)
        fast = _problem(1.0, qpytorch.likelihoods.PoissonLikelihood(link="exp"))[0]
        fast.targets = y
        fast._log_likelihood = _likelihood_function(qpytorch.likelihoods.PoissonLikelihood(link="exp"), y)
        generic = torch.distributions.Poisson(f.exp()).log_prob(y).sum(-1)
        self.assertAllClose(fast.log_likelihood(f), generic + torch.lgamma(y + 1).sum())
        bernoulli = _problem(1.0, qpytorch.likelihoods.BernoulliLikelihood())[0]
        bernoulli.targets = (y > 0).double()
        bernoulli._log_likelihood = _likelihood_function(qpytorch.likelihoods.BernoulliLikelihood(), bernoulli.targets)
        expected = torch.distributions.Bernoulli(probs=torch.special.ndtr(f)).log_prob(bernoulli.targets).sum(-1)
        self.assertAllClose(bernoulli.log_likelihood(f), expected)
        gaussian = _problem(1.0)[0]
        ref = -0.5 * ((gaussian.targets - f) ** 2).sum(-1) / SIGMA**2
        self.assertAllClose(gaussian.log_likelihood(f), ref)
        res = _problem(1.0, qpytorch.likelihoods.PoissonLikelihood(link="exp"))[0].gibbs(200, 50, 1)
        self.assertTrue(bool(torch.isfinite(res["u"]).all()))
        with self.assertRaises(TypeError):
            _problem(1.0, "gaussian")
        with self.assertRaises(ValueError):
            LatentQEP(torch.eye(3), 0.0, 1.0, None, lambda f: f.sum(-1), index=[0], operator=torch.eye(3))

    def test_operator(self):
        # a dense operator equal to the selection gives the same exact posterior
        model, K, y = _problem(1.0)
        H = torch.eye(N, dtype=torch.float64)[INDEX]
        dense = LatentQEP(
            K, 0.2, 1.0, y, qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((5,), 0.09)), operator=H
        )
        a, b = model.exact(num_draws=10), dense.exact(num_draws=10)
        self.assertAllClose(a["mean"], b["mean"], rtol=1e-10, atol=1e-12)
        self.assertAllClose(a["sd"], b["sd"], rtol=1e-10)

    def test_moves(self):
        self.assertEqual(robbins_monro(math.log(0.1), 0.25, 0.25, 10), math.log(0.1))
        self.assertGreater(robbins_monro(-2.0, 0.5, 0.25, 0), -2.0)
        self.assertEqual(robbins_monro(-0.01, 1.0, 0.25, 0), 0.0)
        gen = torch.Generator().manual_seed(6)

        def uniform():
            return float(torch.rand((), dtype=torch.float64, generator=gen))

        # elliptical slice sampling of N(0, 1) prior x N(1, 1) likelihood: the posterior is N(1/2, 1/2)
        x, ll, draws = torch.zeros(1, dtype=torch.float64), -0.5, []
        for _ in range(20000):
            x, ll = elliptical_slice(
                x, torch.randn(1, dtype=torch.float64, generator=gen), lambda v: float(-0.5 * (v - 1) ** 2), ll, uniform
            )
            draws.append(float(x))
        draws = torch.tensor(draws)
        self.assertLess(abs(float(draws.mean()) - 0.5), 0.05)
        self.assertLess(abs(float(draws.var()) - 0.5), 0.05)


if __name__ == "__main__":
    unittest.main()
