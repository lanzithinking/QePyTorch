#!/usr/bin/env python3

import math
import unittest

import torch

from qpytorch.models import LocalQEPLinearModel
from qpytorch.test import BaseTestCase


class TestLocalQEPLinearModel(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        g = torch.Generator().manual_seed(0)
        self.m, self.L = 60, 24
        self.H = torch.randn(self.m, self.L, generator=g, dtype=torch.float64) / math.sqrt(self.m)
        w = torch.zeros(self.L, dtype=torch.float64)
        w[[2, 3, 11]] = torch.tensor([3.0, -2.0, 4.0], dtype=torch.float64)
        self.w = w
        self.noise = 0.01
        self.y = self.H @ w + math.sqrt(self.noise) * torch.randn(self.m, generator=g, dtype=torch.float64)
        self.d = torch.linspace(2.0, 0.5, self.L, dtype=torch.float64)

    def test_gaussian_is_exact(self):
        # q = 2: q(u) is the exact posterior and the ELBO is the log evidence
        s = 0.7
        model = LocalQEPLinearModel.from_data(
            self.H, self.y, [0] * self.L, power=2.0, variances=self.d, noise=self.noise
        )
        res = model.vb(s)
        K = s * self.H @ torch.diag(self.d) @ self.H.T + self.noise * torch.eye(self.m, dtype=torch.float64)
        log_ev = torch.distributions.MultivariateNormal(torch.zeros(self.m, dtype=torch.float64), K).log_prob(self.y)
        self.assertAlmostEqual(res["elbo"], float(log_ev), places=6)
        w_post = s * torch.diag(self.d) @ self.H.T @ torch.linalg.solve(K, self.y)
        self.assertAllClose(res["w"], w_post, rtol=1e-6, atol=1e-8)
        self.assertAllClose(model.map(s)["w"], w_post, rtol=1e-6, atol=1e-8)

    def test_local_map_sparse(self):
        groups = list(range(self.L))  # one coefficient per group: q = 1 is a weighted l1 fit
        ridge = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=2.0, noise=self.noise).map(1.0)
        local = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=1.0, noise=self.noise)
        fit = local.map(0.1)
        self.assertLess(float((fit["w"] - self.w).norm()), float((ridge["w"] - self.w).norm()))
        # EM never increases the negative log posterior
        self.assertTrue(bool((torch.as_tensor(fit["nlp_trace"]).diff() <= 1e-8).all()))
        self.assertEqual(fit["weights"].shape, torch.Size([self.L]))

    def test_vb_learn_and_samples(self):
        groups = [j // 4 for j in range(self.L)]
        model = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=1.0, variances=self.d)
        res = model.vb(1.0, noise=0.1, learn=True, max_iter=300, tol=1e-6)
        self.assertTrue(res["converged"])
        self.assertTrue(bool((torch.as_tensor(res["elbo_trace"]).diff() >= -1e-6).all()))
        self.assertLess(abs(math.log(res["noise"] / self.noise)), 1.0)
        draws = model.vb_samples(res, 4000, generator=torch.Generator().manual_seed(1))
        self.assertEqual(draws.shape, torch.Size([4000, self.L]))
        self.assertAllClose(draws.mean(0), res["w"], rtol=0.0, atol=0.05)
        with self.assertRaises(ValueError):
            model.vb(1.0)

    def test_vb_state_at_iteration_limit(self):
        # with learn=True the returned scale, noise, q(u), rbar, E[xi] and ELBO belong to one iterate
        groups = [j // 4 for j in range(self.L)]
        model = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=1.0, variances=self.d)
        res = model.vb(1.0, noise=0.1, learn=True, max_iter=3)
        self.assertFalse(res["converged"])
        self.assertEqual(res["iterations"], 3)
        prior = model.prior(res["s"])
        rbar = prior.group_sum(res["m"] * res["m"] + res["S"]) / res["s"]
        self.assertAllClose(rbar, res["rbar"])
        self.assertAllClose(prior.mixing_weights(r=rbar), res["Exi"])
        self.assertEqual(res["elbo"], float(res["elbo_trace"][-1]))
        with self.assertRaises(ValueError):
            model.vb(1.0, noise=0.1, max_iter=0)

    def test_gibbs(self):
        groups = [j // 4 for j in range(self.L)]
        model = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=1.0, variances=self.d, noise=self.noise)
        draws = model.gibbs(1.0, num_samples=300, burn=100)
        self.assertEqual(draws.shape, torch.Size([300, self.L]))
        self.assertLess(float((draws.mean(0) - self.w).norm() / self.w.norm()), 0.2)
        kept = []
        self.assertIsNone(model.gibbs(1.0, num_samples=5, burn=0, on_sample=kept.append))
        self.assertEqual(len(kept), 5)

    def test_gibbs_generator(self):
        groups = [j // 4 for j in range(self.L)]
        for power in (1.0, 2.0):
            model = LocalQEPLinearModel.from_data(
                self.H, self.y, groups, power=power, variances=self.d, noise=self.noise
            )
            a = model.gibbs(1.0, num_samples=20, burn=5, generator=torch.Generator().manual_seed(3))
            b = model.gibbs(1.0, num_samples=20, burn=5, generator=torch.Generator().manual_seed(3))
            c = model.gibbs(1.0, num_samples=20, burn=5, generator=torch.Generator().manual_seed(4))
            self.assertTrue(torch.equal(a, b))
            self.assertFalse(torch.equal(a, c))

    def test_gibbs_gaussian_exact_draws(self):
        # q = 2: independent exact draws from the Gaussian posterior, the law of vb_samples
        groups = [j // 4 for j in range(self.L)]
        model = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=2.0, variances=self.d, noise=self.noise)
        res = model.vb(0.7)
        draws = model.gibbs(0.7, num_samples=20000, burn=10**9, thin=10**9)  # burn and thin have no effect
        self.assertEqual(draws.shape, torch.Size([20000, self.L]))
        ref = model.vb_samples(res, 20000, generator=torch.Generator().manual_seed(1))
        sd = ref.std(0)
        self.assertLess(float(((draws.mean(0) - res["w"]) / sd).abs().max()), 0.05)
        self.assertAllClose(draws.std(0), sd, rtol=0.05, atol=0.0)
        kept = []
        self.assertIsNone(model.gibbs(0.7, num_samples=70, on_sample=kept.append))
        self.assertEqual(len(kept), 70)
        self.assertEqual(kept[0].shape, torch.Size([self.L]))

    def test_vb_starting_weights(self):
        groups = [j // 4 for j in range(self.L)]
        model = LocalQEPLinearModel.from_data(self.H, self.y, groups, power=1.0, variances=self.d, noise=self.noise)
        a = model.vb(1.0, max_iter=50)
        b = model.vb(1.0, max_iter=50, Exi=torch.ones(6, dtype=torch.float64))
        self.assertEqual(a["elbo_trace"].tolist(), b["elbo_trace"].tolist())
        self.assertTrue(torch.equal(a["m"], b["m"]))
        # one step from the weights of a result continues it
        one = model.vb(1.0, max_iter=1, Exi=a["Exi"])
        self.assertGreaterEqual(one["elbo"], a["elbo"] - 1e-6)
        with self.assertRaises(ValueError):
            model.vb(1.0, Exi=torch.ones(5, dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
