#!/usr/bin/env python3
"""
Review of 2026-12-15 (MCMC and Poisson): the Poisson likelihood with the log link on the backend distributions
(Pyro, expansion), its support checks, zero rates and half precision, and its log marginal for large counts.
"""

import math
import unittest

import torch

import qpytorch
from qpytorch.distributions import base_distributions, MultivariateNormal, MultivariateQExponential
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.mcmc.latent import _likelihood_function
from qpytorch.test import BaseTestCase

try:
    import pyro
except ImportError:  # pragma: no cover
    pyro = None


def _reference(y, m, v):
    r"""
    :math:`\log\int\mathrm{Poisson}(y;e^f)\,\mathcal N(f;m,v)\,df` by the trapezoid rule on a fine grid around the
    peak of the integrand (in the log domain).
    """
    sd = math.sqrt(v)
    f = torch.linspace(m - 12 * sd, m + 12 * sd, 400001, dtype=torch.float64)
    if y > 0:  # the integrand peaks near log(y) for large counts
        f = torch.cat([f, torch.linspace(math.log(y) - 2.0, math.log(y) + 2.0, 400001, dtype=torch.float64)])
        f = f.unique()
    lg = y * f - f.exp() - math.lgamma(y + 1) - 0.5 * (f - m) ** 2 / v - 0.5 * math.log(2 * math.pi * v)
    top = lg.max()
    return float(top + torch.log(torch.trapz(torch.exp(lg - top), f)))


class TestLogLinkDistribution(BaseTestCase, unittest.TestCase):
    """The log-link Poisson distribution with Pyro and batch expansion (issue 8), support and precision (issue 9)."""

    seed = 0

    def test_backend_and_expand(self):
        likelihood = PoissonLikelihood(link="exp")
        d = likelihood(torch.zeros(2))
        self.assertIsInstance(d, base_distributions.Poisson)
        e = d.expand(torch.Size([3, 2]))
        self.assertEqual(e.batch_shape, torch.Size([3, 2]))
        self.assertEqual(e.log_rate.shape, torch.Size([3, 2]))
        self.assertAllClose(e.log_prob(torch.ones(3, 2)), d.log_prob(torch.ones(2)).expand(3, 2))
        f = torch.randn(5, dtype=torch.float64)
        y = torch.tensor([0.0, 1.0, 2.0, 5.0, 9.0], dtype=torch.float64)
        self.assertAllClose(likelihood(f).log_prob(y), torch.distributions.Poisson(f.exp()).log_prob(y))

    @unittest.skipIf(pyro is None, "requires Pyro")
    def test_pyro(self):
        likelihood = PoissonLikelihood(link="exp")

        def unobserved():
            with pyro.plate("data", 2):
                return pyro.sample("y", likelihood(torch.zeros(2)))

        def observed():
            with pyro.plate("data", 2):
                return pyro.sample("y", likelihood(torch.zeros(2)), obs=torch.tensor([1.0, 2.0]))

        trace = pyro.poutine.trace(unobserved).get_trace()
        value = trace.nodes["y"]["value"]
        self.assertEqual(value.shape, torch.Size([2]))
        self.assertTrue(bool((value >= 0).all() and (value == value.round()).all()))
        trace = pyro.poutine.trace(observed).get_trace()
        trace.compute_log_prob()
        expected = torch.distributions.Poisson(torch.ones(2)).log_prob(torch.tensor([1.0, 2.0]))
        self.assertAllClose(trace.nodes["y"]["log_prob"], expected)
        f = MultivariateQExponential(torch.zeros(2), torch.eye(2), power=torch.tensor(1.5))
        trace = pyro.poutine.trace(lambda: likelihood.pyro_model(f, None)).get_trace()
        self.assertEqual(trace.nodes[likelihood.name_prefix + ".y"]["value"].shape[-1], 2)

    def test_support_zero_rate_and_precision(self):
        likelihood = PoissonLikelihood(link="exp")
        for count in (-0.25, 0.5, -1.0):
            with self.assertRaises(ValueError):
                likelihood(torch.zeros(1)).log_prob(torch.tensor([count]))
        # a zero rate: count 0 has probability 1
        zero = likelihood(torch.full((2,), -math.inf)).log_prob(torch.tensor([0.0, 1.0]))
        self.assertEqual(float(zero[0]), 0.0)
        self.assertEqual(float(zero[1]), -math.inf)
        # half precision: computed in single precision, finite (the rates e^20 and e^60 overflow float16)
        half = likelihood(torch.tensor([20.0, 60.0], dtype=torch.float16)).log_prob(
            torch.tensor([3.0, 3.0], dtype=torch.float16)
        )
        single = likelihood(torch.tensor([20.0, 60.0])).log_prob(torch.tensor([3.0, 3.0]))
        self.assertTrue(bool(torch.isfinite(half).all()))
        self.assertAllClose(half.float(), single, rtol=1e-6, atol=0)
        # the cap is lowered below the largest finite rate of the precision
        big = PoissonLikelihood(link="exp", max_log_rate=1000.0)(torch.tensor([200.0]))
        self.assertTrue(bool(torch.isfinite(big.rate).all() and torch.isfinite(big.log_prob(torch.tensor([3.0])))))
        for cap in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                PoissonLikelihood(link="exp", max_log_rate=cap)

    def test_broadcasting_and_gradient(self):
        # the rate e^f is computed once and log y! on the counts alone: counts broadcast against rates with more
        # dimensions (quadrature nodes x batch) or fewer (sample dimensions), and the gradient is y - e^f
        likelihood = PoissonLikelihood(link="exp")
        f = torch.randn(7, 2, 5, dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[0.0, 1.0, 3.0, 2.0, 8.0], [4.0, 0.0, 1.0, 6.0, 2.0]], dtype=torch.float64)
        for counts in (y, torch.stack([y, y + 1.0, 0.0 * y]).unsqueeze(1)):
            log_prob = likelihood(f).log_prob(counts)
            expected = torch.distributions.Poisson(f.detach().exp()).log_prob(counts)
            self.assertEqual(log_prob.shape, expected.shape)
            self.assertAllClose(log_prob, expected, rtol=1e-12, atol=1e-12)
            (grad,) = torch.autograd.grad(log_prob.sum(), f)
            slope = (counts - f.detach().exp()).sum_to_size(f.shape)
            self.assertAllClose(grad, slope, rtol=1e-12, atol=1e-12)
        # zero rates: a count of 0 has log density 0 and gradient 0, a positive count -inf
        f = torch.tensor([-math.inf, -math.inf, 0.0], requires_grad=True)
        log_prob = likelihood(f).log_prob(torch.tensor([0.0, 2.0, 0.0]))
        self.assertEqual(log_prob.tolist(), [0.0, -math.inf, -1.0])
        (grad,) = torch.autograd.grad(log_prob[[0, 2]].sum(), f)
        self.assertEqual(grad.tolist(), [0.0, 0.0, -1.0])

    def test_sampler_shares_the_log_density(self):
        # the MCMC samplers use the same capped log density, up to the constant -log y!
        likelihood = PoissonLikelihood(link="exp", max_log_rate=5.0)
        y = torch.tensor([0.0, 2.0, 1.0, 4.0], dtype=torch.float64)
        f = torch.tensor([[-1.0, 0.5, 3.0, 10.0], [0.0, -30.0, 2.0, 4.0]], dtype=torch.float64)
        expected = likelihood(f).log_prob(y).sum(-1) + torch.lgamma(y + 1).sum()
        self.assertAllClose(_likelihood_function(likelihood, y)(f), expected)


class TestLogMarginal(BaseTestCase, unittest.TestCase):
    """The log marginal of the Poisson likelihood for moderate and large counts (issue 10)."""

    seed = 0

    def test_against_scalar_integrals(self):
        likelihood = PoissonLikelihood(link="exp")
        e = 1e-4
        for y, m, v in (
            (10000.0, 0.0, 1.0),
            (10000.0, 9.2, 1.0),
            (5.0, 0.5, 2.0),
            (0.0, -1.0, 0.5),
            (300.0, 5.0, 0.01),
        ):
            mean = torch.tensor([m], dtype=torch.float64, requires_grad=True)
            var = torch.tensor([v], dtype=torch.float64, requires_grad=True)
            out = likelihood.log_marginal(
                torch.tensor([y], dtype=torch.float64), MultivariateNormal(mean, var.diag_embed())
            )
            out.sum().backward()
            self.assertAlmostEqual(float(out), _reference(y, m, v), places=5)
            dm = (_reference(y, m + e, v) - _reference(y, m - e, v)) / (2 * e)
            dv = (_reference(y, m, v * (1 + e)) - _reference(y, m, v * (1 - e))) / (2 * e * v)
            self.assertLess(abs(float(mean.grad) - dm), 1e-4 * max(1.0, abs(dm)))
            self.assertLess(abs(float(var.grad) - dv), 1e-4 * max(1.0, abs(dv)))
        self.assertAlmostEqual(_reference(10000.0, 0.0, 1.0), -52.53981, places=5)

    def test_qexponential_input(self):
        # a consistent Q-EP input: a mixture over xi of the Gaussian integrals
        likelihood = PoissonLikelihood(link="exp")
        for q, y, m in ((1.0, 10000.0, 0.0), (1.5, 50.0, 3.0)):
            f = MultivariateQExponential(
                torch.tensor([m], dtype=torch.float64),
                torch.eye(1, dtype=torch.float64),
                power=torch.tensor(q, dtype=torch.float64),
            )
            out = float(likelihood.log_marginal(torch.tensor([y], dtype=torch.float64), f))
            xi, log_w = f.mixing.gauss_rule(16)
            terms = torch.tensor(
                [float(lw) + _reference(y, m, 1 / float(x)) for x, lw in zip(xi.reshape(-1), log_w.reshape(-1))]
            )
            self.assertAlmostEqual(out, float(torch.logsumexp(terms, 0)), places=4)

    def test_other_likelihoods(self):
        # the softplus link and a Student-t likelihood also go through the log-domain rule
        f = MultivariateNormal(torch.tensor([0.3], dtype=torch.float64), torch.eye(1, dtype=torch.float64))
        softplus = PoissonLikelihood()
        x = torch.linspace(0.3 - 12, 0.3 + 12, 400001, dtype=torch.float64)
        lg = (
            torch.distributions.Poisson(torch.nn.functional.softplus(x)).log_prob(torch.tensor(4.0))
            - 0.5 * (x - 0.3) ** 2
            - 0.5 * math.log(2 * math.pi)
        )
        ref = float(lg.max() + torch.log(torch.trapz(torch.exp(lg - lg.max()), x)))
        self.assertAlmostEqual(float(softplus.log_marginal(torch.tensor([4.0], dtype=torch.float64), f)), ref, places=5)
        student = qpytorch.likelihoods.StudentTLikelihood().double()
        self.assertTrue(math.isfinite(float(student.log_marginal(torch.tensor([0.4], dtype=torch.float64), f))))


if __name__ == "__main__":
    unittest.main()
