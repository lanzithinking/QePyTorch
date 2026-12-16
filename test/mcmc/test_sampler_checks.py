#!/usr/bin/env python3
"""
Review of 2026-12-15 (MCMC and Poisson): the samplers of qpytorch.mcmc with badly scaled data, the pCN step size,
missing and invalid targets, non-finite log-likelihoods, linear warp kernels and repeated observation indices.
"""

import math
import unittest

import torch

import qpytorch
from qpytorch.distributions.qexponential_mixing import log_qexponential_mixing_density
from qpytorch.mcmc import DeepLatentQEP, elliptical_slice, LatentQEP
from qpytorch.mcmc.deep_latent import _kernel_function
from qpytorch.test import BaseTestCase

NAN = float("nan")


def _gaussian(m, sigma2=0.09):
    return qpytorch.likelihoods.FixedNoiseGaussianLikelihood(noise=torch.full((m,), sigma2, dtype=torch.float64))


def _poisson():
    return qpytorch.likelihoods.PoissonLikelihood(link="exp")


def _kernel(ell, scale, nu=1.5):
    k = qpytorch.kernels.ScaleKernel(qpytorch.kernels.MaternKernel(nu=nu))
    k.base_kernel.lengthscale = ell
    k.outputscale = scale
    return k


def _covariance(n):
    t = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * 0.3**2)) + 1e-6 * torch.eye(n, dtype=torch.float64)


def _deep(targets, likelihood, index, power=1.0, warp=None):
    t = torch.linspace(0, 1, 10, dtype=torch.float64)
    warp = _kernel(0.5, 0.05**2) if warp is None else warp
    return DeepLatentQEP(t, 0.2, power, targets, likelihood, index, warp, _kernel(0.3, 1.0))


class TestBadlyScaledData(BaseTestCase, unittest.TestCase):
    """The posterior grids of xi reach beyond the tabulated range for badly scaled data (issue 1)."""

    seed = 0

    def test_one_layer(self):
        out = LatentQEP(torch.ones(1, 1, dtype=torch.float64), 0.0, 1.0, torch.tensor([1e5]), _gaussian(1, 1.0)).exact(
            num_draws=10, generator=torch.Generator().manual_seed(0)
        )
        # reference: the mixture over a fine grid in s = log xi of the Gaussian posterior means
        s = torch.linspace(-40.0, 5.0, 450001, dtype=torch.float64)
        v = torch.exp(-s) + 1.0
        log_w = log_qexponential_mixing_density(s, 1.0) - 0.5 * v.log() - 0.5 * 1e10 / v
        w = torch.softmax(log_w, 0)
        self.assertAlmostEqual(float(out["mean"]), float((w * torch.exp(-s) / v).sum()) * 1e5, places=3)
        self.assertAlmostEqual(float(out["inv_xi"]) / float((w * torch.exp(-s)).sum()), 1.0, places=5)

    def test_two_layer(self):
        # the log marginal likelihood p(y | h) of badly scaled data against a fine grid in s = log xi_2
        t = torch.linspace(0, 1, 10, dtype=torch.float64)
        y = 1e4 * torch.sin(6 * t)
        model = _deep(y, _gaussian(10, 1.0), None)
        # the grid is extended to the left of the table's range (which starts at -6.09 for q = 1)
        self.assertLess(float(model._s[0]), float(_deep(y / 1e4, _gaussian(10, 1.0), None)._s[0]) - 5.0)
        s = torch.linspace(-45.0, 10.0, 110001, dtype=torch.float64)

        def reference(h):
            K = model.k2(h, h) + model.jitter2 * torch.eye(10, dtype=torch.float64)
            lam, V = torch.linalg.eigh(K)
            r2 = (V.mT @ (y - 0.2)) ** 2
            var = lam * torch.exp(-s).unsqueeze(-1) + 1.0
            vals = log_qexponential_mixing_density(s, 1.0) - 0.5 * (var.log() + r2 / var).sum(-1)
            return float(vals.max() + torch.log(torch.trapz(torch.exp(vals - vals.max()), s)))

        h = t + 0.03 * torch.sin(6 * t)
        self.assertAlmostEqual(model.log_marginal(h) - model.log_marginal(t), reference(h) - reference(t), places=4)
        u, _ = model.draw_output(t, torch.Generator().manual_seed(0))
        self.assertLess(float((u - y).abs().max()), 50.0)


class TestPcnStepSize(BaseTestCase, unittest.TestCase):
    """The pCN step size may adapt up to 1 (independence proposals) and is validated (issue 2)."""

    seed = 0

    def test_flat_likelihood(self):
        flat = lambda f: torch.zeros(f.shape[:-1], dtype=f.dtype)  # noqa: E731
        res = LatentQEP(torch.eye(2, dtype=torch.float64), 0.0, 1.0, None, flat).wn_pcn(
            60, 40, 1, torch.Generator().manual_seed(0), num_chains=2, beta=0.5
        )
        self.assertEqual(res["beta"], 1.0)
        self.assertTrue(bool(torch.isfinite(res["u"]).all()))
        res = _deep(None, flat, None).wn_pcn(60, 40, 1, torch.Generator().manual_seed(0), num_chains=2, beta=0.5)
        self.assertEqual(res["beta"], 1.0)
        self.assertTrue(bool(torch.isfinite(res["u"]).all()))

    def test_validation(self):
        model = LatentQEP(_covariance(5), 0.2, 1.0, torch.ones(5), _gaussian(5))
        deep = _deep(torch.ones(10), _gaussian(10), None)
        for kwargs in (dict(beta=0.0), dict(beta=1.5), dict(beta=NAN), dict(target=0.0), dict(target=1.0)):
            for m in (model, deep):
                with self.assertRaises(ValueError):
                    m.wn_pcn(5, 0, 1, num_chains=2, **kwargs)


class TestPcnStart(BaseTestCase, unittest.TestCase):
    """The starting states of the white-noise pCN chains: given, or the identity warp of the two-layer model."""

    seed = 0

    def test_identity_warp(self):
        # the identity start is a prior draw with z1 and w1 set to 0 (then the chains run on the same random stream)
        y = torch.sin(6 * torch.linspace(0, 1, 10, dtype=torch.float64))
        for power, likelihood in ((1.0, _gaussian(10)), (1.0, _poisson()), (2.0, _gaussian(10))):
            targets = y if likelihood.__class__.__name__ != "PoissonLikelihood" else torch.round(y.exp())
            model = _deep(targets, likelihood, None, power=power)
            n, m = model.n, targets.numel()
            dim = n + m + (2 if power < 2 else 0)
            a = model.wn_pcn(30, 10, 1, torch.Generator().manual_seed(7), num_chains=3, start="identity")
            g = torch.Generator().manual_seed(7)
            state = torch.randn(3, dim, dtype=torch.float64, generator=g)
            state[:, :n] = 0.0
            if power < 2:
                state[:, n + m] = 0.0
            b = model.wn_pcn(30, 10, 1, g, num_chains=3, init=state)
            self.assertTrue(torch.equal(a["u"], b["u"]) and torch.equal(a["h"], b["h"]))
            self.assertTrue(torch.equal(a["inv_xi1"], b["inv_xi1"]))
            # with a step size of 1e-300 the chains stay at the start: the identity warp, xi1 at its median
            stay = model.wn_pcn(3, 0, 1, num_chains=2, beta=1e-300, start="identity")
            self.assertAllClose(stay["h"], model.t.expand_as(stay["h"]), rtol=0, atol=1e-12)
            if power < 2:
                median = qpytorch.distributions.QExponentialMixing(torch.tensor(power)).icdf(torch.tensor(0.5))
                self.assertAllClose(stay["inv_xi1"], torch.full((2, 3), 1.0 / float(median), dtype=torch.float64))

    def test_given_start(self):
        model = LatentQEP(_covariance(5), 0.2, 1.0, torch.ones(5), _gaussian(5))
        g = torch.Generator().manual_seed(3)
        x0 = torch.randn(4, 6, dtype=torch.float64, generator=g)
        a = model.wn_pcn(40, 10, 1, torch.Generator().manual_seed(3), num_chains=4)
        b = model.wn_pcn(40, 10, 1, g, num_chains=4, init=x0)
        self.assertTrue(torch.equal(a["u"], b["u"]) and torch.equal(a["inv_xi"], b["inv_xi"]))
        one = model.wn_pcn(5, 0, 1, num_chains=3, init=torch.zeros(6))  # one state for all chains
        self.assertEqual(one["u"].shape, torch.Size([3, 5, 5]))
        for bad in (torch.zeros(5), torch.zeros(2, 6), torch.full((6,), NAN)):
            with self.assertRaises(ValueError):
                model.wn_pcn(5, num_chains=3, init=bad)
        deep = _deep(torch.ones(10), _gaussian(10), None)
        for kwargs in (dict(start="median"), dict(start="identity", init=torch.zeros(22)), dict(init=torch.zeros(21))):
            with self.assertRaises(ValueError):
                deep.wn_pcn(5, num_chains=2, **kwargs)


class TestTargets(BaseTestCase, unittest.TestCase):
    """Missing targets are left out; invalid targets and non-finite log-likelihoods raise (issue 3)."""

    seed = 0

    def test_missing_targets_one_layer(self):
        K = _covariance(6)
        index = torch.tensor([0, 1, 3, 4, 5])
        y = torch.tensor([0.5, NAN, 0.9, -0.3, 0.1], dtype=torch.float64)
        keep = torch.tensor([0, 2, 3, 4])
        full = LatentQEP(K, 0.2, 1.0, y, _gaussian(5), index=index).exact(num_draws=5)
        ref = LatentQEP(K, 0.2, 1.0, y[keep], _gaussian(4), index=index[keep]).exact(num_draws=5)
        self.assertAllClose(full["mean"], ref["mean"], rtol=0, atol=1e-10)
        self.assertAllClose(full["sd"], ref["sd"], rtol=0, atol=1e-10)
        counts = torch.tensor([1.0, NAN, 2.0, 0.0, 4.0], dtype=torch.float64)
        a = LatentQEP(K, 0.2, 1.0, counts, _poisson(), index=index).gibbs(20, 5, 1, torch.Generator().manual_seed(1))
        b = LatentQEP(K, 0.2, 1.0, counts[keep], _poisson(), index=index[keep]).gibbs(
            20, 5, 1, torch.Generator().manual_seed(1)
        )
        self.assertTrue(torch.equal(a["u"], b["u"]))
        # an operator: its rows of the missing targets are left out
        H = torch.rand(5, 6, dtype=torch.float64)
        a = LatentQEP(K, 0.2, 1.0, y, _gaussian(5), operator=H).exact(num_draws=5)
        b = LatentQEP(K, 0.2, 1.0, y[keep], _gaussian(4), operator=H[keep]).exact(num_draws=5)
        self.assertAllClose(a["mean"], b["mean"], rtol=0, atol=1e-10)

    def test_missing_targets_two_layer(self):
        index = torch.tensor([0, 2, 3, 5, 7, 9])
        keep = torch.tensor([0, 1, 3, 4, 5])
        for y, likelihood, likelihood_kept in (
            (torch.tensor([0.5, 1.2, NAN, -0.3, 0.1, 0.4], dtype=torch.float64), _gaussian(6), _gaussian(5)),
            (torch.tensor([1.0, 3.0, NAN, 0.0, 1.0, 2.0], dtype=torch.float64), _poisson(), _poisson()),
        ):
            a = _deep(y, likelihood, index).gibbs(20, 5, 1, torch.Generator().manual_seed(1))
            b = _deep(y[keep], likelihood_kept, index[keep]).gibbs(20, 5, 1, torch.Generator().manual_seed(1))
            self.assertTrue(torch.equal(a["u"], b["u"]) and torch.equal(a["h"], b["h"]))

    def test_invalid_targets(self):
        K = _covariance(4)
        cases = (
            (torch.full((4,), NAN), _gaussian(4)),  # all missing
            (torch.full((4,), NAN), _poisson()),
            (torch.tensor([1.0, -1.0, 2.0, 0.0]), _poisson()),  # not counts
            (torch.tensor([1.0, 0.5, 2.0, 0.0]), _poisson()),
            (torch.tensor([1.0, math.inf, 2.0, 0.0]), _gaussian(4)),  # infinite
            (torch.ones(3), _gaussian(4)),  # one target per observation
            (torch.ones(5), _poisson()),
        )
        for targets, likelihood in cases:
            with self.assertRaises(ValueError):
                LatentQEP(K, 0.0, 1.0, targets, likelihood)
            # the two-layer model with 4 observed sites
            with self.assertRaises(ValueError):
                _deep(targets, likelihood, torch.tensor([0, 3, 6, 9]))
        # the checks above fail for the reasons given: the same calls with valid targets succeed
        LatentQEP(K, 0.0, 1.0, torch.tensor([1.0, NAN, 2.0, 0.0]), _poisson())
        _deep(torch.tensor([1.0, NAN, 2.0, 0.0]), _poisson(), torch.tensor([0, 3, 6, 9]))
        _deep(torch.tensor([1.0, NAN, 2.0, 0.0]), _gaussian(4), torch.tensor([0, 3, 6, 9]))

    def test_non_finite_log_likelihood(self):
        x = torch.zeros(3, dtype=torch.float64)
        draw = torch.ones(3, dtype=torch.float64)
        uniform = lambda: 0.5  # noqa: E731
        with self.assertRaises(ValueError):  # NaN at a proposal
            elliptical_slice(x, draw, lambda v: NAN, 0.0, uniform)
        with self.assertRaises(ValueError):  # NaN at the current state
            elliptical_slice(x, draw, lambda v: 0.0, NAN, uniform)
        with self.assertRaises(RuntimeError):  # no proposal has positive likelihood: the bracket collapses
            elliptical_slice(x, draw, lambda v: -math.inf, 0.0, uniform)
        # proposals outside the support (-inf) are rejected
        half = lambda v: 0.0 if float(v[0]) >= 0 else -math.inf  # noqa: E731
        new, value = elliptical_slice(x, draw, half, 0.0, uniform)
        self.assertTrue(float(new[0]) >= 0 and value == 0.0)
        # a chain cannot start where the log-likelihood is not finite
        bad = lambda f: torch.full(f.shape[:-1], -math.inf, dtype=f.dtype)  # noqa: E731
        nan = lambda f: torch.full(f.shape[:-1], NAN, dtype=f.dtype)  # noqa: E731
        for likelihood in (bad, nan):
            model = LatentQEP(torch.eye(2, dtype=torch.float64), 0.0, 1.0, None, likelihood)
            with self.assertRaises(ValueError):
                model.gibbs(5)
            with self.assertRaises(ValueError):
                _deep(None, likelihood, None).gibbs(5)
        for m in (LatentQEP(torch.eye(2, dtype=torch.float64), 0.0, 1.0, None, nan), _deep(None, nan, None)):
            with self.assertRaises(ValueError):
                m.wn_pcn(5, num_chains=2)


class TestDeepInputs(BaseTestCase, unittest.TestCase):
    """Linear warp kernels (issue 5) and the observation indices of the two-layer model (issue 6)."""

    seed = 0

    def test_linear_kernel(self):
        a, b = torch.rand(2, 7, dtype=torch.float64), torch.rand(2, 5, dtype=torch.float64)
        linear = qpytorch.kernels.LinearKernel()
        linear.variance = 0.7
        for kernel in (linear, qpytorch.kernels.ScaleKernel(qpytorch.kernels.LinearKernel())):
            with torch.no_grad():
                expected = kernel(a.unsqueeze(-1), b.unsqueeze(-1)).to_dense()
            self.assertAllClose(_kernel_function(kernel)(a, b), expected, rtol=1e-6, atol=1e-7)
        # a linear warp (zero variance at t = 0): the jitter is relative to the mean variance
        y = torch.tensor([0.5, 1.2, 0.9, -0.3, 0.1, 0.4, 0.8, 0.2, 0.0, 0.3], dtype=torch.float64)
        model = _deep(y, _gaussian(10), None, warp=qpytorch.kernels.LinearKernel())
        res = model.gibbs(20, 5, 1, torch.Generator().manual_seed(0))
        self.assertTrue(bool(torch.isfinite(res["u"]).all() and torch.isfinite(res["h"]).all()))

    def test_index(self):
        y = torch.tensor([0.5, 1.2, 0.9], dtype=torch.float64)
        with self.assertRaises(ValueError):
            _deep(y, _gaussian(3), torch.tensor([1, 4, 1]))
        with self.assertRaises(ValueError):
            _deep(y, _gaussian(3), torch.tensor([1, 4, -9]))  # -9 is site 1
        with self.assertRaises(IndexError):
            _deep(y, _gaussian(3), torch.tensor([1, 4, 10]))
        a = _deep(y, _gaussian(3), torch.tensor([1, 4, -1]))
        b = _deep(y, _gaussian(3), torch.tensor([1, 4, 9]))
        self.assertTrue(torch.equal(a.index, b.index))
        h = torch.linspace(0, 1, 10, dtype=torch.float64) ** 2
        self.assertEqual(a.log_marginal(h), b.log_marginal(h))


if __name__ == "__main__":
    unittest.main()
