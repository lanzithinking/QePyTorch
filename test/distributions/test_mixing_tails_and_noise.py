#!/usr/bin/env python3
"""
Review of 2026-12-15 (MCMC and Poisson): mixing laws with mass beyond the tabulated range, validation of the tilts,
the law of a consistent Q-EP plus Gaussian noise, the entropy of a scaled Q-EP and empty (fully masked) events.
"""

import math
import unittest
import warnings

import torch

import qpytorch
from qpytorch.distributions import (
    MultivariateQExponential,
    NoisyMultivariateQExponential,
    QExponential,
    QExponentialMixing,
    qexponential_mixing_icdf,
    sample_qexponential_mixing,
)
from qpytorch.distributions.noisy_multivariate_qexponential import _NodeGaussianLogDensity
from qpytorch.distributions.qexponential_mixing import _TiltedQuadrature, log_qexponential_mixing_density
from qpytorch.legacy.distributions import MultivariateQExponential as LegacyMultivariateQExponential
from qpytorch.test import BaseTestCase


def _log_M_q1(nu, rho):
    r"""
    :math:`\log E[\xi^{\nu/2}e^{-\rho\xi/2}]` for :math:`q=1` (:math:`1/\xi=8E`, :math:`E\sim\mathrm{Exp}(1)`), with
    :math:`v=1-\nu/2\in\{-1,0,1\}`: :math:`-\frac\nu2\log8+\log2+\frac v2\log c+\log K_v(2\sqrt c)`, :math:`c=\rho/16`.
    """
    v, c = 1 - nu / 2, rho / 16
    z = torch.tensor(2 * math.sqrt(c), dtype=torch.float64)
    scaled = torch.special.scaled_modified_bessel_k0(z) if v == 0 else torch.special.scaled_modified_bessel_k1(z)
    return -(nu / 2) * math.log(8) + math.log(2) + (v / 2) * math.log(c) + float(scaled.log()) - float(z)


def _log_xi_quantile_q1(nu, p):
    r"""
    The log of the p-quantile of :math:`\xi` for :math:`q=1` at :math:`\rho=0`: :math:`1/\xi=8G`,
    :math:`G\sim\Gamma(a)`, :math:`a=1-\nu/2`, where :math:`P(G\le g)=g^a/\Gamma(a+1)` up to a relative
    :math:`O(g)` (tiny here).
    """
    a = 1 - nu / 2
    return -math.log(8) - (math.log(1 - p) + math.lgamma(a + 1)) / a


class TestMixingBeyondTable(BaseTestCase, unittest.TestCase):
    """Grid draws, quantiles and the tilted quadrature reach mass beyond the tabulated range of log xi (issue 1)."""

    seed = 0

    def test_heavy_left_tail_at_zero_tilt(self):
        # q = 1, rho = 0, nu = 1.996: 1/xi = 8 G with G ~ Gamma(0.002), so log xi spreads over hundreds of units
        # (xi itself overflows beyond the 0.75 quantile)
        p = torch.tensor([0.1, 0.5, 0.7], dtype=torch.float64)
        exact = torch.tensor([_log_xi_quantile_q1(1.996, float(u)) for u in p], dtype=torch.float64)
        self.assertGreater(float(exact[1]), 300.0)
        icdf = qexponential_mixing_icdf(1.0, p, nu=1.996, rho=0.0).log()
        self.assertAllClose(icdf, exact, rtol=1e-3, atol=0.5)
        quad = QExponentialMixing(1.0, nu=1.996, rho=0.0).icdf(p).log()
        self.assertAllClose(quad, exact, rtol=1e-3, atol=0.5)
        draws = sample_qexponential_mixing(
            1.0, (4000,), method="grid", nu=1.996, rho=0.0, generator=torch.Generator().manual_seed(1)
        ).log()
        below = (draws < exact.unsqueeze(-1)).double().mean(-1)
        self.assertAllClose(below, p, rtol=0, atol=0.03)
        # the exact gamma draws do not underflow either
        exact_draws = sample_qexponential_mixing(
            1.0, (4000,), nu=1.996, rho=0.0, generator=torch.Generator().manual_seed(2)
        ).log()
        self.assertAllClose((exact_draws < exact.unsqueeze(-1)).double().mean(-1), p, rtol=0, atol=0.03)
        # the mean of 1/xi = 8 E[G] = 0.016
        tq = _TiltedQuadrature(*(torch.tensor(a, dtype=torch.float64) for a in (1.0, [1.996], [0.0])))
        self.assertLess(abs(float(tq.expect(lambda s: torch.exp(-s))) / 0.016 - 1), 2e-3)

    def test_huge_tilt(self):
        # rho = 1e12 moves the tilted law to the left of the table: the normalizer is the closed form for q = 1
        for nu, rho in ((4.0, 1e12), (2.0, 1e8), (0.0, 3.0)):
            tq = _TiltedQuadrature(*(torch.tensor(a, dtype=torch.float64) for a in (1.0, [nu], [rho])))
            self.assertAlmostEqual(float(tq.log_M[0]), _log_M_q1(nu, rho), places=9)
        p = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)
        quad = QExponentialMixing(1.0, nu=4.0, rho=1e12).icdf(p).log()
        grid = qexponential_mixing_icdf(1.0, p, nu=4.0, rho=1e12).log()
        self.assertAllClose(grid, quad, rtol=0, atol=1e-3)
        for method in ("grid", "auto"):
            draws = sample_qexponential_mixing(
                1.0, (4000,), method=method, nu=4.0, rho=1e12, generator=torch.Generator().manual_seed(3)
            ).log()
            self.assertAllClose((draws < quad.unsqueeze(-1)).double().mean(-1), p, rtol=0, atol=0.03)
        # q != 1 with a huge tilt: the grid law and the quadrature agree
        for q in (0.5, 1.5):
            quad = QExponentialMixing(q, nu=4.0, rho=1e12).icdf(p).log()
            grid = qexponential_mixing_icdf(q, p, nu=4.0, rho=1e12).log()
            self.assertAllClose(grid, quad, rtol=0, atol=2e-3)

    def test_direct_density_outside_table(self):
        # the table evaluates the density directly beyond its range (it used to return -inf)
        from qpytorch.distributions.qexponential_mixing import _log_density_table

        for q in (0.5, 1.0, 1.5):
            table = _log_density_table(q, torch.device("cpu"))
            s = torch.tensor([float(table.s[0]) - 5.0, float(table.s[-1]) + 1.0], dtype=torch.float64)
            self.assertAllClose(table(s), log_qexponential_mixing_density(s, q), rtol=1e-10, atol=1e-10)


class TestTiltValidation(BaseTestCase, unittest.TestCase):
    """The free mixing helpers reject invalid or improper tilts and probabilities outside [0, 1] (issue 4)."""

    seed = 0

    def test_errors(self):
        g = torch.Generator().manual_seed(0)
        for kwargs in (
            dict(nu=1.0, rho=-1.0),  # negative tilt
            dict(nu=2.0, rho=0.0),  # improper at rho = 0: nu < q + 1 = 2 needed
            dict(nu=torch.tensor([1.0, 2.0]), rho=torch.tensor([1.0, 0.0])),  # one improper law of a batch
            dict(nu=float("nan"), rho=1.0),
            dict(nu=1.0, rho=float("inf")),
        ):
            for method in ("auto", "grid"):
                with self.assertRaises(ValueError):
                    sample_qexponential_mixing(1.0, (3,), method=method, generator=g, **kwargs)
            with self.assertRaises(ValueError):
                qexponential_mixing_icdf(1.0, torch.tensor([0.5]), **kwargs)
        for p in (1.5, -0.1, float("nan")):
            with self.assertRaises(ValueError):
                qexponential_mixing_icdf(1.0, torch.tensor([p]))
        # a proper mixed batch is accepted
        draws = sample_qexponential_mixing(
            1.0, (3, 2), method="grid", nu=torch.tensor([1.0, 2.0]), rho=torch.tensor([0.0, 1.0]), generator=g
        )
        self.assertTrue(bool(torch.isfinite(draws).all() and (draws > 0).all()))
        ends = qexponential_mixing_icdf(1.0, torch.tensor([0.0, 1.0], dtype=torch.float64))  # the grid's ends
        self.assertTrue(bool(torch.isfinite(ends).all() and (ends > 0).all() and ends[0] < ends[1]))


class TestNoisyMultivariateQExponential(BaseTestCase, unittest.TestCase):
    """The law of f + noise for a consistent Q-EP f: the mixing variable does not scale the noise (issue 7)."""

    seed = 0

    def test_review_example(self):
        f = MultivariateQExponential(
            torch.zeros(1, dtype=torch.float64),
            torch.eye(1, dtype=torch.float64),
            power=torch.tensor(1.0, dtype=torch.float64),
            nu=torch.tensor(0.5, dtype=torch.float64),
            rho=torch.tensor(3.0, dtype=torch.float64),
        )
        likelihood = qpytorch.likelihoods.GaussianLikelihood().double()
        likelihood.noise = 0.2
        y = torch.tensor([0.25], dtype=torch.float64)
        marginal = likelihood(f)
        self.assertIsInstance(marginal, NoisyMultivariateQExponential)
        # reference: the GIG law of xi (q = 1), xi^{nu/2 - 2} exp(-(rho xi + 1 / (4 xi)) / 2), on a fine grid in s
        s = torch.linspace(-30.0, 20.0, 400001, dtype=torch.float64)
        log_w = (0.5 * 0.5 - 1) * s - 0.5 * (3.0 * s.exp() + 0.25 * torch.exp(-s))
        v = torch.exp(-s) + 0.2
        log_g = log_w - 0.5 * (v.log() + math.log(2 * math.pi) + 0.25**2 / v)
        ref = float(torch.logsumexp(log_g, 0) - torch.logsumexp(log_w, 0))
        self.assertAlmostEqual(ref, -1.78297, places=5)
        self.assertAlmostEqual(float(marginal.log_prob(y)), ref, places=8)
        self.assertAlmostEqual(float(likelihood.log_marginal(y, f).sum()), ref, places=8)
        # moments: E[1/xi] + noise
        inv_xi = float(torch.exp(torch.logsumexp(log_w - s, 0) - torch.logsumexp(log_w, 0)))
        self.assertAllClose(marginal.variance, torch.tensor([inv_xi + 0.2], dtype=torch.float64), rtol=1e-6)
        draws = marginal.sample(torch.Size([40000]))
        self.assertAllClose(draws.var(), torch.tensor(inv_xi + 0.2, dtype=torch.float64), rtol=0.05)

    def test_joint_density(self):
        n = 30
        x = torch.linspace(0, 1, n, dtype=torch.float64)
        K = torch.exp(-0.5 * (x[:, None] - x[None]) ** 2 / 0.2**2) + 1e-6 * torch.eye(n, dtype=torch.float64)
        y = 3 * torch.sin(5 * x) + 0.3 * torch.randn(n, dtype=torch.float64)
        lam, V = torch.linalg.eigh(K / 0.1)
        t2 = (V.mT @ (y / math.sqrt(0.1))) ** 2
        s = torch.linspace(-15.0, 15.0, 100001, dtype=torch.float64)
        for q in (0.5, 1.0, 1.5):
            f = MultivariateQExponential(torch.zeros(n, dtype=torch.float64), K, power=torch.tensor(q))
            out = NoisyMultivariateQExponential(f, torch.full((n,), 0.1, dtype=torch.float64)).log_prob(y)
            a = lam * torch.exp(-s).unsqueeze(-1) + 1
            ll = -0.5 * (a.log() + t2 / a).sum(-1) - 0.5 * n * math.log(2 * math.pi * 0.1)
            vals = log_qexponential_mixing_density(s, q) + ll
            ref = vals.max() + torch.log(torch.trapz(torch.exp(vals - vals.max()), s))
            self.assertAllClose(out, ref, rtol=0, atol=1e-6)

    def test_gradients(self):
        # the Gaussian log density at the nodes, also with repeated eigenvalues (C = I)
        xi = torch.tensor([0.5, 1.0, 3.0], dtype=torch.float64)
        for C0 in (
            torch.eye(3, dtype=torch.float64),
            torch.tensor([[2.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 0.7]], dtype=torch.float64),
        ):
            diff = torch.randn(3, dtype=torch.float64, requires_grad=True)
            C = C0.clone().requires_grad_(True)
            D = torch.tensor([0.3, 0.5, 0.2], dtype=torch.float64, requires_grad=True)
            func = lambda a, b, c: _NodeGaussianLogDensity.apply(a, 0.5 * (b + b.mT), c, xi)  # noqa: E731
            self.assertTrue(torch.autograd.gradcheck(func, (diff, C, D)))
        # through a batch of laws, the tilt, the power and the likelihood's noise, against finite differences
        mean = torch.zeros(2, 4, dtype=torch.float64, requires_grad=True)
        cov = torch.eye(4, dtype=torch.float64).expand(2, 4, 4).clone().requires_grad_(True)
        rho = torch.tensor([1.0, 0.5], dtype=torch.float64, requires_grad=True)
        q = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        nu = torch.tensor([0.3, 0.0], dtype=torch.float64)
        likelihood = qpytorch.likelihoods.GaussianLikelihood(batch_shape=torch.Size([2])).double()
        y = torch.randn(3, 2, 4, dtype=torch.float64)
        out = likelihood(MultivariateQExponential(mean, cov, power=q, nu=nu, rho=rho)).log_prob(y)
        self.assertEqual(out.shape, torch.Size([3, 2]))
        out.sum().backward()
        for t in (mean, cov, likelihood.raw_noise):
            self.assertTrue(bool(torch.isfinite(t.grad).all()))

        def value(r0=1.0, power=1.2):
            with torch.no_grad():
                f = MultivariateQExponential(
                    torch.zeros(2, 4, dtype=torch.float64),
                    torch.eye(4, dtype=torch.float64).expand(2, 4, 4),
                    power=torch.tensor(power, dtype=torch.float64),
                    nu=nu,
                    rho=torch.tensor([r0, 0.5], dtype=torch.float64),
                )
                return float(likelihood(f).log_prob(y).sum())

        e = 1e-5
        self.assertAlmostEqual(float(rho.grad[0]), (value(1 + e) - value(1 - e)) / (2 * e), places=6)
        self.assertAlmostEqual(float(q.grad), (value(power=1.2 + e) - value(power=1.2 - e)) / (2 * e), places=6)

    def test_gaussian_input_and_errors(self):
        # a Gaussian input (and q = 2) keeps the Gaussian marginal
        likelihood = qpytorch.likelihoods.GaussianLikelihood().double()
        likelihood.noise = 0.2
        f = MultivariateQExponential(
            torch.zeros(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64), power=torch.tensor(2.0)
        )
        self.assertNotIsInstance(likelihood(f), NoisyMultivariateQExponential)
        f = MultivariateQExponential(
            torch.zeros(1, dtype=torch.float64), torch.eye(1, dtype=torch.float64), power=torch.tensor(1.0)
        )
        marginal = likelihood(f)
        y = torch.tensor([0.3], dtype=torch.float64)
        self.assertAllClose(marginal.log_prob(y), likelihood.log_marginal(y, f).sum(), rtol=0, atol=1e-6)
        with self.assertRaises(TypeError):
            marginal.mixing_kwargs
        multitask = qpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=2).double()
        mf = qpytorch.distributions.MultitaskMultivariateQExponential.from_batch_qep(
            MultivariateQExponential(
                torch.zeros(2, 3, dtype=torch.float64),
                torch.eye(3, dtype=torch.float64).expand(2, 3, 3),
                power=torch.tensor(1.0),
            ),
            task_dim=-1,
        )
        with self.assertRaises(NotImplementedError):
            multitask(mf)


class TestEntropy(BaseTestCase, unittest.TestCase):
    """The entropy of a scaled Q-EP counts log(scale) once; its tilt derivatives are finite at zero tilt (issue 11)."""

    seed = 0

    def _entropy(self, scale, q, nu, rho):
        return QExponential(torch.tensor(0.0, dtype=torch.float64), scale, power=q, nu=nu, rho=rho).entropy()

    def test_scale_and_zero_tilt(self):
        e = 1e-5
        for nu0, rho0 in ((0.0, 0.0), (0.5, 0.3)):
            scale = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
            q = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
            nu = torch.tensor(nu0, dtype=torch.float64, requires_grad=True)
            rho = torch.tensor(rho0, dtype=torch.float64, requires_grad=True)
            h = self._entropy(scale, q, nu, rho)
            h.backward()
            self.assertAlmostEqual(float(scale.grad), 0.5, places=8)  # d log(scale) / d scale

            def value(sc=2.0, power=1.5, r=rho0):
                with torch.no_grad():
                    args = [torch.tensor(a, dtype=torch.float64) for a in (sc, power, nu0, r)]
                    return float(self._entropy(*args))

            self.assertAlmostEqual(float(h), value(), places=10)
            self.assertAlmostEqual(value(sc=4.0) - value(), math.log(2.0), places=8)
            self.assertAlmostEqual(float(q.grad), (value(power=1.5 + e) - value(power=1.5 - e)) / (2 * e), places=5)
            if rho0 > 0:
                self.assertAlmostEqual(float(rho.grad), (value(r=rho0 + e) - value(r=rho0 - e)) / (2 * e), places=5)
            else:
                # the slope just above zero tilt (the value at zero tilt is the exact untilted entropy, not the
                # quadrature: compare with a slope between positive tilts, which approaches the derivative slowly)
                self.assertLess(abs(float(rho.grad) - (value(r=2e-7) - value(r=1e-7)) / 1e-7), 3e-3)

    def test_multivariate_zero_tilt(self):
        rho = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        cov = torch.tensor([[1.0, 0.3], [0.3, 2.0]], dtype=torch.float64)
        f = MultivariateQExponential(torch.zeros(2, dtype=torch.float64), cov, power=torch.tensor(1.5), rho=rho)
        f.entropy().backward()
        self.assertTrue(math.isfinite(float(rho.grad)))

        def value(r):
            with torch.no_grad():
                return float(
                    MultivariateQExponential(
                        torch.zeros(2, dtype=torch.float64), cov, power=torch.tensor(1.5), rho=torch.tensor(r)
                    ).entropy()
                )

        self.assertLess(abs(float(rho.grad) - (value(2e-7) - value(1e-7)) / 1e-7), 1e-2)


class _Model(qpytorch.models.ExactQEP):
    def __init__(self, x, y, likelihood, power, legacy):
        super().__init__(x, y, likelihood)
        self.power, self.legacy = power, legacy
        self.mean_module = qpytorch.means.ConstantMean()
        self.covar_module = qpytorch.kernels.ScaleKernel(qpytorch.kernels.RBFKernel())

    def forward(self, x):
        cls = LegacyMultivariateQExponential if self.legacy else MultivariateQExponential
        return cls(self.mean_module(x), self.covar_module(x), power=self.power)


class TestEmptyEvent(BaseTestCase, unittest.TestCase):
    """With every target missing the exact loss has a zero data term, for the legacy Q-EP too (issue 13)."""

    seed = 0

    def test_all_missing_targets(self):
        x = torch.linspace(0, 1, 5, dtype=torch.float64)
        for legacy in (True, False):
            for q in (2.0, 1.5):
                for missing in ("all", "some"):
                    y = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=torch.float64)
                    y[[1, 3]] = float("nan")
                    if missing == "all":
                        y[:] = float("nan")
                    power = torch.tensor(q, dtype=torch.float64)
                    likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=power).double()
                    model = _Model(x, y, likelihood, power, legacy).double()
                    mll = qpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
                    with warnings.catch_warnings(), qpytorch.settings.observation_nan_policy("mask"):
                        warnings.simplefilter("ignore")
                        loss = mll(model(x), y)
                        loss.backward()
                    self.assertTrue(math.isfinite(float(loss)))
                    for p in model.parameters():
                        if p.grad is not None:
                            self.assertTrue(bool(torch.isfinite(p.grad).all()))
                    if missing == "all":
                        self.assertEqual(float(loss), 0.0)
        # the distributions themselves: an empty event has log density 0, with the batch shape
        for cls in (LegacyMultivariateQExponential, MultivariateQExponential):
            d = cls(
                torch.zeros(3, 0, dtype=torch.float64),
                torch.zeros(3, 0, 0, dtype=torch.float64),
                power=torch.tensor(1.5, dtype=torch.float64),
            )
            self.assertAllClose(
                d.log_prob(torch.zeros(2, 3, 0, dtype=torch.float64)), torch.zeros(2, 3, dtype=torch.float64)
            )


if __name__ == "__main__":
    unittest.main()
