#!/usr/bin/env python3
"""The samplers of qpytorch.mcmc.DeepLatentQEP on a small problem."""

import math
import unittest

import torch

import qpytorch
from qpytorch.mcmc import DeepLatentQEP, LatentQEP
from qpytorch.mcmc.deep_latent import _kernel_function
from qpytorch.test import BaseTestCase

N, SIGMA = 12, 0.3
INDEX = torch.tensor([0, 2, 3, 5, 6, 8, 9, 11])


def _kernel(ell, scale, nu=1.5):
    k = qpytorch.kernels.ScaleKernel(qpytorch.kernels.MaternKernel(nu=nu))
    k.base_kernel.lengthscale = ell
    k.outputscale = scale
    return k


def _problem(power, likelihood=None, warp=0.05):
    t = torch.linspace(0, 1, N, dtype=torch.float64)
    y = torch.tensor([0.5, 1.2, 0.9, -0.3, 0.1, 0.4, 0.8, 0.2], dtype=torch.float64)
    if isinstance(likelihood, qpytorch.likelihoods.PoissonLikelihood):
        y = torch.tensor([1.0, 3.0, 2.0, 0.0, 1.0, 1.0, 2.0, 1.0], dtype=torch.float64)  # counts
    if likelihood is None:
        likelihood = qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((8,), SIGMA**2))
    return DeepLatentQEP(t, 0.2, power, y, likelihood, INDEX, _kernel(0.5, warp**2), _kernel(0.3, 1.0))


class TestDeepLatentQEP(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_kernel_function(self):
        a, b = torch.rand(2, 7, dtype=torch.float64), torch.rand(2, 5, dtype=torch.float64)
        kernels = [_kernel(0.4, 1.7, nu) for nu in (0.5, 1.5, 2.5)] + [
            qpytorch.kernels.RBFKernel(),
            qpytorch.kernels.PeriodicKernel(),
        ]
        for kernel in kernels:
            with torch.no_grad():
                expected = kernel(a.unsqueeze(-1), b.unsqueeze(-1)).to_dense()
            self.assertAllClose(_kernel_function(kernel)(a, b), expected, rtol=1e-6, atol=1e-7)
        self.assertIs(_kernel_function(math.hypot), math.hypot)
        with self.assertRaises(TypeError):
            _kernel_function(1.0)

    def test_output_layer(self):
        # given h, the marginal likelihood and the output draws are those of the one-layer model at the warped inputs
        for power in (1.0, 2.0):
            model = _problem(power)
            h = model.t + 0.03 * torch.sin(6 * model.t)
            K = model.k2(h, h) + model.jitter2 * torch.eye(N, dtype=torch.float64)
            noise = qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((8,), SIGMA**2))
            one = LatentQEP(K, 0.2, power, model.targets, noise, index=INDEX)
            # log p(y | h) - log p(y | t) against the one-layer exact rule
            K0 = model.k2(model.t, model.t) + model.jitter2 * torch.eye(N, dtype=torch.float64)
            one0 = LatentQEP(K0, 0.2, power, model.targets, noise, index=INDEX)

            def log_ml(m):
                if power == 2:
                    return float(m._log_lik_xi(torch.zeros(1, dtype=torch.float64)))
                from qpytorch.distributions.qexponential_mixing import _log_density_table

                table = _log_density_table(power, torch.device("cpu"))
                s = torch.linspace(-12, 25, 200001, dtype=torch.float64)
                return float(torch.logsumexp(table(s) + m._log_lik_xi(s), 0) + math.log(s[1] - s[0]))

            self.assertAlmostEqual(
                model.log_marginal(h) - model.log_marginal(model.t), log_ml(one) - log_ml(one0), places=8
            )
            exact = one.exact(num_draws=10)
            gen = torch.Generator().manual_seed(1)
            draws = [model.draw_output(h, gen) for _ in range(4000)]
            u = torch.stack([d[0] for d in draws])
            inv_xi = torch.tensor([1 / d[1] for d in draws], dtype=torch.float64)
            self.assertLess(float(((u.mean(0) - exact["mean"]) / exact["sd"]).abs().max()), 0.1)
            self.assertLess(float((u.std(0) / exact["sd"] - 1).abs().max()), 0.1)
            self.assertLess(abs(float(inv_xi.mean()) / exact["inv_xi"] - 1), 0.1)
            # the fill-in of the unobserved sites is the Gaussian conditional law
            ux = u[:2000, INDEX]
            filled = model.fill(ux, h.expand(2000, N), torch.full((2000,), 1.0, dtype=torch.float64), gen)
            self.assertTrue(torch.equal(filled[:, INDEX], ux))

    def test_gibbs(self):
        for power, likelihood in ((1.0, None), (2.0, None), (1.0, qpytorch.likelihoods.PoissonLikelihood(link="exp"))):
            model = _problem(power, likelihood)
            if likelihood is not None:
                model.targets = torch.tensor([1.0, 3, 2, 0, 1, 1, 2, 1], dtype=torch.float64)
                model._log_likelihood = qpytorch.mcmc.latent._likelihood_function(likelihood, model.targets)
            res = model.gibbs(300, 100, 2, torch.Generator().manual_seed(2))
            self.assertEqual(res["u"].shape, torch.Size([100, N]))
            self.assertEqual(res["h"].shape, torch.Size([100, N]))
            self.assertEqual(res["inv_xi1"].shape, torch.Size([100]))
            self.assertTrue(bool(torch.isfinite(res["u"]).all() and torch.isfinite(res["h"]).all()))
            if power == 2:
                self.assertTrue(bool((res["inv_xi1"] == 1).all() and (res["inv_xi2"] == 1).all()))
                self.assertTrue(all(math.isnan(a) for a in res["acc_mh"]))
            else:
                self.assertTrue(0 < res["acc_mh"][0] < 1)
                self.assertEqual(math.isnan(res["acc_mh"][1]), likelihood is None)
        a = _problem(1.0).gibbs(30, 10, 1, torch.Generator().manual_seed(3))
        b = _problem(1.0).gibbs(30, 10, 1, torch.Generator().manual_seed(3))
        self.assertTrue(torch.equal(a["u"], b["u"]) and torch.equal(a["inv_xi2"], b["inv_xi2"]))

    def test_samplers_agree(self):
        # with a tiny warp the two-layer model is the one-layer one at h = t: both samplers recover its posterior
        model = _problem(1.0, warp=1e-4)
        K = model.k2(model.t, model.t) + model.jitter2 * torch.eye(N, dtype=torch.float64)
        noise = qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((8,), SIGMA**2))
        exact = LatentQEP(K, 0.2, 1.0, model.targets, noise, index=INDEX).exact(num_draws=10)
        gibbs = model.gibbs(3000, 300, 1, torch.Generator().manual_seed(4))
        pcn = model.wn_pcn(20000, 4000, 4, torch.Generator().manual_seed(5), num_chains=8, beta=0.2)
        self.assertEqual(pcn["u"].shape, torch.Size([8, 4000, N]))
        self.assertTrue(0.1 < pcn["acceptance"] < 0.45)
        for u, inv_xi2, tol in ((gibbs["u"], gibbs["inv_xi2"], 0.12), (pcn["u"].reshape(-1, N), pcn["inv_xi2"], 0.2)):
            self.assertLess(float(((u.mean(0) - exact["mean"]) / exact["sd"]).abs().max()), tol)
            self.assertLess(float((u.std(0) / exact["sd"] - 1).abs().max()), tol)
            self.assertLess(abs(float(inv_xi2.mean()) / exact["inv_xi"] - 1), tol)

    def test_errors(self):
        with self.assertRaises(ValueError):
            _problem(2.5)
        with self.assertRaises(ValueError):
            DeepLatentQEP(
                torch.rand(4, 2), 0.0, 1.0, torch.zeros(4), lambda f: f.sum(-1), None, _kernel(1, 1), _kernel(1, 1)
            )


if __name__ == "__main__":
    unittest.main()
