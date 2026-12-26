#!/usr/bin/env python3

import math
import unittest

import torch

from qpytorch.distributions import QExponential
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.test import BaseTestCase


def _reference(q: float, m: float, s: float, y: float) -> float:
    """log E[Poisson(y | softplus(f))] for f ~ QExponential(m, s, power=q), on a fine grid in log|f - m|."""
    t = torch.linspace(-60.0, 700.0, 400001, dtype=torch.float64)
    c = -((1 + 1 / q) * math.log(2) + math.lgamma(1 + 1 / q) + math.log(s))
    out = []
    for sign in (1.0, -1.0):
        e = sign * t.exp()
        f = m + e
        r = torch.nn.functional.softplus(f)
        log_rate = torch.where(f < -40, f, r.clamp_min(1e-300).log())
        lg = c - 0.5 * (e / s).abs() ** q + y * log_rate - r - math.lgamma(y + 1) + t
        out.append(torch.logsumexp(lg, 0) + math.log(float(t[1] - t[0])))
    return float(torch.logaddexp(*out))


def _log_marginal(q, m, s, y, num_mixing_nodes=16, inference=False):
    loc = torch.full((1,), float(m), dtype=torch.float64)
    lik = PoissonLikelihood()
    lik.quadrature.num_mixing_nodes = num_mixing_nodes
    d = QExponential(loc, torch.full_like(loc, float(s)), power=q)
    with torch.inference_mode(inference):
        return float(lik.log_marginal(torch.full_like(loc, float(y)), d))


class TestSoftplusLogMarginal(BaseTestCase, unittest.TestCase):
    def test_zero_count_symmetry(self):
        # E[exp(-softplus(f))] = E[sigmoid(-f)] = 1/2 for a law symmetric about 0
        for q, s in ((0.125, 1.0), (0.5, 3.0), (1.0, 10.0), (2.0, 100.0)):
            for inference in (False, True):
                self.assertLess(abs(_log_marginal(q, 0.0, s, 0, inference=inference) + math.log(2)), 1e-4)

    def test_count_two(self):
        # references by direct integration (the review: -7.0485, -17.1997, -5.3406)
        for q, s, nodes, tol in ((0.25, 1.0, 64, 1e-3), (0.125, 1.0, 64, 1e-3), (2.0, 100.0, 16, 1e-3)):
            ref = _reference(q, 0.0, s, 2)
            self.assertLess(abs(_log_marginal(q, 0.0, s, 2, nodes) - ref), tol)
        self.assertLess(abs(_reference(0.125, 0.0, 1.0, 2) + 17.1997), 1e-3)
        # 16 mixing nodes are within 1e-2 for these heavy tails
        for q in (0.25, 0.125):
            self.assertLess(abs(_log_marginal(q, 0.0, 1.0, 2) - _reference(q, 0.0, 1.0, 2)), 2e-2)

    def test_ordinary_points(self):
        for q, m, s, y, tol in (
            (1.0, -0.110, 1.290, 1, 1e-4),
            (1.0, 0.689, 0.999, 1, 1e-4),
            (0.5, 1.547, 1.198, 1, 5e-4),
            (0.5, -2.057, 1.271, 1, 5e-3),
            (1.5, 2.0, 2.0, 7, 1e-4),
        ):
            self.assertLess(abs(_log_marginal(q, m, s, y) - _reference(q, m, s, y)), tol)

    def test_inference_mode_agrees(self):
        for q, s, y in ((0.125, 1.0, 2), (0.25, 5.0, 1), (0.5, 3.0, 5), (2.0, 100.0, 2), (1.0, 1.0, 2)):
            a, b = _log_marginal(q, 0.0, s, y), _log_marginal(q, 0.0, s, y, inference=True)
            self.assertLess(abs(a - b), 1e-4)

    def test_gradient(self):
        loc = torch.tensor([0.3, -1.0], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([2.0, 0.0], dtype=torch.float64)
        lik = PoissonLikelihood()

        def f(m):
            return lik.log_marginal(y, QExponential(m, torch.full_like(m, 2.0), power=0.5)).sum()

        (g,) = torch.autograd.grad(f(loc), loc)
        h = 1e-5
        for i in range(2):
            e = torch.zeros_like(loc)
            e[i] = h
            fd = (f(loc.detach() + e) - f(loc.detach() - e)) / (2 * h)
            # (the nodes are placed without gradient: the two differ by the derivative of the error of the rule)
            self.assertLess(abs(float(fd - g[i])), 1e-4)


class TestHalfPrecision(BaseTestCase, unittest.TestCase):
    def test_finite_values_and_gradients(self):
        y64 = torch.tensor([0.0, 2.0], dtype=torch.float64)
        for q in (2.0, 1.0, 0.5):
            lik = PoissonLikelihood()
            d64 = QExponential(torch.zeros(2, dtype=torch.float64), torch.ones(2, dtype=torch.float64), power=q)
            ref = (lik.log_marginal(y64, d64), lik.expected_log_prob(y64, d64))
            for dtype in (torch.float16, torch.bfloat16):
                loc = torch.zeros(2, dtype=dtype, requires_grad=True)
                d = QExponential(loc, torch.ones(2, dtype=dtype), power=q)
                y = y64.to(dtype)
                out = (lik.log_marginal(y, d), lik.expected_log_prob(y, d))
                (g,) = torch.autograd.grad(sum(v.float().sum() for v in out), loc)
                self.assertTrue(bool(torch.isfinite(g).all()))
                for v, r in zip(out, ref):
                    self.assertTrue(bool(torch.isfinite(v).all()))
                    self.assertLess(float((v.double() - r).abs().max()), 0.02 * (1.0 + float(r.abs().max())))


class TestSoftplusConditionalExtremes(BaseTestCase, unittest.TestCase):
    def test_zero_count_at_minus_infinity(self):
        f = torch.tensor([-math.inf, -200.0], dtype=torch.float64)
        lp = PoissonLikelihood()(f).log_prob(torch.zeros_like(f))
        self.assertEqual(float(lp[0]), 0.0)
        self.assertAlmostEqual(float(lp[1]) / -math.exp(-200.0), 1.0, places=6)  # -softplus(-200)
        lp = PoissonLikelihood()(torch.tensor([-200.0])).log_prob(torch.ones(1))
        self.assertAlmostEqual(float(lp), -200.0, places=3)

    def test_large_count_at_its_rate(self):
        for value in (1e14, 1e9, 3e7):
            x = torch.tensor([value], dtype=torch.float32)
            lp = float(PoissonLikelihood()(x).log_prob(x))
            x64 = x.double()
            ref = float(PoissonLikelihood()(x64).log_prob(x64))
            self.assertLess(abs(lp - ref), 1e-4 * abs(ref))
            # Stirling: log Poisson(n | n) = -log(2 pi n) / 2 - 1 / (12 n) + ...
            self.assertLess(abs(ref + 0.5 * math.log(2 * math.pi * float(x64))), 1e-6)


if __name__ == "__main__":
    unittest.main()
