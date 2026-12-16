#!/usr/bin/env python3
"""
Review of 2026-12-16 (Poisson speed): the log marginal of the log-link Poisson likelihood above the cap of the
log-rate (issue 1), in inference mode (issue 2), with a few hard entries in a large batch (issue 3), and the log
density for large counts in single precision (issue 4).
"""

import math
import unittest

import torch

import qpytorch
from qpytorch.distributions import MultivariateNormal, MultivariateQExponential
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.test import BaseTestCase


def _capped_reference(y, m, v, cap):
    r"""
    :math:`\log\int\mathrm{Poisson}(y;e^{\min(f,c)})\,\mathcal N(f;m,v)\,df`: the trapezoid rule below the cap, on a
    grid refined near the cap and near the peak, plus :math:`\mathrm{Poisson}(y;e^c)\,P(f>c)` (in the log domain).
    """
    sd = math.sqrt(v)
    peak = min(math.log(y) if y > 0 else m, cap)
    parts = [torch.linspace(m - 12 * sd, cap, 400001, dtype=torch.float64)]
    parts.append(torch.linspace(cap - 1.0, cap, 400001, dtype=torch.float64))
    parts.append(torch.linspace(min(peak - 2.0, cap), min(peak + 2.0, cap), 400001, dtype=torch.float64))
    f = torch.cat(parts).unique()
    lg = y * f - f.exp() - math.lgamma(y + 1) - 0.5 * (f - m) ** 2 / v - 0.5 * math.log(2 * math.pi * v)
    top = lg.max()
    below = top + torch.log(torch.trapz(torch.exp(lg - top), f))
    tail = y * cap - math.exp(cap) - math.lgamma(y + 1) + torch.special.log_ndtr(torch.tensor((m - cap) / sd).double())
    return float(torch.logaddexp(below, tail))


def _normal(m, v, dtype=torch.float64):
    return MultivariateNormal(torch.as_tensor(m, dtype=dtype), torch.as_tensor(v, dtype=dtype).diag_embed())


class TestCap(BaseTestCase, unittest.TestCase):
    """Above the cap the likelihood is constant: that part is integrated exactly (issue 1)."""

    seed = 0

    def test_split_at_the_cap(self):
        for y, m, v, cap in (
            (400.0, 0.0, 4.0, 4.0),  # the review: the count far above the capped rate
            (400.0, 0.0, 4.0, 6.0),  # the count close to the capped rate
            (10000.0, 0.0, 1.0, 2.0),
            (3.0, 0.5, 2.0, 1.0),
            (0.0, 3.0, 1.0, 2.0),
            (5.0, 0.0, 0.5, 60.0),  # the cap far away
        ):
            likelihood = PoissonLikelihood(link="exp", max_log_rate=cap)
            out = float(likelihood.log_marginal(torch.tensor([y], dtype=torch.float64), _normal([m], [v])))
            ref = _capped_reference(y, m, v, cap)
            self.assertLess(abs(out - ref), 1e-7 * max(1.0, abs(ref)), msg=f"y={y} m={m} v={v} cap={cap}")
        self.assertAlmostEqual(_capped_reference(400.0, 0.0, 4.0, 4.0), -458.87859, places=5)

    def test_gradient_and_qexponential_input(self):
        likelihood = PoissonLikelihood(link="exp", max_log_rate=4.0)
        mean = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
        var = torch.tensor([4.0], dtype=torch.float64, requires_grad=True)
        out = likelihood.log_marginal(
            torch.tensor([400.0], dtype=torch.float64), MultivariateNormal(mean, var.diag_embed())
        )
        out.sum().backward()
        self.assertLess(abs(float(out) - _capped_reference(400.0, 0.0, 4.0, 4.0)), 1e-6)

        def value(m, v):  # the gradient against central differences of the log marginal itself
            return float(likelihood.log_marginal(torch.tensor([400.0], dtype=torch.float64), _normal([m], [v])))

        e = 1e-4
        dm, dv = (value(e, 4.0) - value(-e, 4.0)) / (2 * e), (value(0.0, 4.0 + e) - value(0.0, 4.0 - e)) / (2 * e)
        self.assertLess(abs(float(mean.grad) - dm), 1e-7 * max(1.0, abs(dm)))
        self.assertLess(abs(float(var.grad) - dv), 1e-7 * max(1.0, abs(dv)))
        # a consistent Q-EP input: the mixture over xi of the capped Gaussian integrals
        f = MultivariateQExponential(
            torch.zeros(1, dtype=torch.float64),
            torch.eye(1, dtype=torch.float64),
            power=torch.tensor(1.5, dtype=torch.float64),
        )
        out = float(likelihood.log_marginal(torch.tensor([400.0], dtype=torch.float64), f))
        xi, log_w = f.mixing.gauss_rule(16)
        terms = [float(lw) + _capped_reference(400.0, 0.0, 1 / float(x), 4.0) for x, lw in zip(xi, log_w)]
        self.assertAlmostEqual(out, float(torch.logsumexp(torch.tensor(terms, dtype=torch.float64), 0)), places=6)


class TestInferenceMode(BaseTestCase, unittest.TestCase):
    """The log marginal in inference mode (issue 2)."""

    seed = 0

    def test_log_link(self):
        likelihood = PoissonLikelihood(link="exp")
        y = torch.tensor([10000.0, 3.0])
        expected = likelihood.log_marginal(y, _normal([0.0, 1.0], [1.0, 1.0], torch.float32))
        with torch.inference_mode():
            out = likelihood.log_marginal(torch.tensor([10000.0, 3.0]), _normal([0.0, 1.0], [1.0, 1.0], torch.float32))
            f = MultivariateQExponential(torch.zeros(2), torch.eye(2), power=torch.tensor(1.0))
            self.assertTrue(bool(torch.isfinite(likelihood.log_marginal(torch.tensor([10000.0, 3.0]), f)).all()))
        self.assertEqual(out.tolist(), expected.tolist())
        self.assertAlmostEqual(float(out[0]), -52.53981, places=4)

    def test_generic_rule(self):
        # other likelihoods: derivatives by central differences in inference mode
        y = torch.tensor([10000.0, 3.0, 0.0], dtype=torch.float64)
        for likelihood, target in (
            (PoissonLikelihood(), y),
            (qpytorch.likelihoods.StudentTLikelihood().double(), torch.tensor([30.0, 0.1, -2.0], dtype=torch.float64)),
        ):
            dist = _normal([0.0, 1.0, -2.0], [1e-4, 1.0, 1.0])
            expected = likelihood.log_marginal(target, dist)
            with torch.inference_mode():
                out = likelihood.log_marginal(target.clone(), _normal([0.0, 1.0, -2.0], [1e-4, 1.0, 1.0]))
            self.assertAllClose(out, expected, rtol=1e-9, atol=0)


class TestHardEntries(BaseTestCase, unittest.TestCase):
    """Adaptive work only for the entries that need it (issue 3)."""

    seed = 0

    def test_other_entries_unchanged(self):
        n = 512
        dist = _normal([0.0] * n, [0.1] * n)
        easy = torch.full((n,), 2.0, dtype=torch.float64)
        hard = easy.clone()
        hard[-1] = 10000.0
        for likelihood in (PoissonLikelihood(link="exp"), PoissonLikelihood()):
            a, b = likelihood.log_marginal(easy, dist), likelihood.log_marginal(hard, dist)
            self.assertTrue(torch.equal(a[:-1], b[:-1]))
            alone = likelihood.log_marginal(hard[-1:], _normal([0.0], [0.1]))
            self.assertAllClose(b[-1:], alone, rtol=1e-9, atol=0)
            if likelihood.link == "exp":
                self.assertAlmostEqual(float(b[-1]), _capped_reference(10000.0, 0.0, 0.1, 60.0), places=6)
        # the log link evaluates the likelihood in closed form: no distribution objects per Newton step
        calls = []
        likelihood = PoissonLikelihood(link="exp")
        likelihood.forward = lambda *args, **kwargs: calls.append(1)  # noqa: E731
        likelihood.log_marginal(hard, dist)
        self.assertEqual(len(calls), 0)


class TestLargeCounts(BaseTestCase, unittest.TestCase):
    """Large counts in single precision: no cancellation of terms of size y log y (issue 4)."""

    seed = 0

    def test_log_density(self):
        likelihood = PoissonLikelihood(link="exp")
        for count in (3000.0, 1e7, 1e9):
            sd = math.sqrt(count)
            f = torch.tensor([math.log(count + k * sd) for k in (-4, -2, -1, 0, 1, 2, 4)], requires_grad=True)
            y = torch.full((7,), count)
            out = likelihood(f).log_prob(y)
            f64 = f.detach().double()
            ref = y.double() * f64 - f64.exp() - torch.lgamma(y.double() + 1)
            # within 2e-3 of the double-precision value of the same single-precision log-rates (the direct form
            # loses about 11 at 1e7 and 2000 at 1e9)
            self.assertLess(float((out.double() - ref).abs().max()), 2e-3 * math.log(count))
            # the gradient y - e^f, to the rounding of e^f in single precision
            (grad,) = torch.autograd.grad(out.sum(), f)
            self.assertLess(float((grad.double() - (y.double() - f64.exp())).abs().max()), 4 * count * 1.2e-7)
        self.assertAlmostEqual(
            float(likelihood(torch.tensor([math.log(1e7)])).log_prob(torch.tensor([1e7]))), -8.97799, places=3
        )
        # double precision: the stable form agrees with the direct one where both are accurate
        f = torch.linspace(7.0, 10.0, 31, dtype=torch.float64)
        y = torch.full_like(f, 5000.0)
        stable = qpytorch.likelihoods.poisson_likelihood._stable_log_density(f, y, f.exp())
        self.assertAllClose(stable, y * f - f.exp() - torch.lgamma(y + 1), rtol=1e-12, atol=1e-9)

    def test_log_marginal(self):
        likelihood = PoissonLikelihood(link="exp")
        y = torch.tensor([1e7, 3.0])
        single = likelihood.log_marginal(y, _normal([16.0, 1.0], [0.01, 0.5], torch.float32))
        double = likelihood.log_marginal(y.double(), _normal([16.0, 1.0], [0.01, 0.5]))
        self.assertAllClose(single.double(), double, rtol=1e-5, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
