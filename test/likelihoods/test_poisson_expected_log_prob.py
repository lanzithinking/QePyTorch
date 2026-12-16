#!/usr/bin/env python3
"""
The closed form of the expected log likelihood of the log-link Poisson likelihood (truncated-normal moments of the
capped log-rate, given the mixing variable of a consistent q-exponential latent).
"""

import math
import unittest

import torch
from linear_operator.operators import DiagLinearOperator

from qpytorch.distributions import MultivariateNormal, MultivariateQExponential
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.likelihoods.likelihood import _OneDimensionalLikelihood
from qpytorch.likelihoods.poisson_likelihood import _expected_terms
from qpytorch.test import BaseTestCase


def _reference(y, m, v, cap):
    r"""
    :math:`\mathbb E[y\min(f,c)-e^{\min(f,c)}]-\log y!` for :math:`f\sim\mathcal N(m,v)`: the trapezoid rule below
    the cap (on a grid refined near the cap, the mean and the peak of :math:`e^f\mathcal N(f;m,v)`) plus
    :math:`(yc-e^c)P(f>c)`, in double precision.
    """
    sd = math.sqrt(v)
    lo, hi = m - 14 * sd, min(cap, m + v + 14 * sd)
    parts = [torch.linspace(lo, hi, 400001, dtype=torch.float64)]
    for a, b in ((cap - 50.0, cap), (m - 3 * sd, m + 3 * sd), (m + v - 3 * sd, m + v + 3 * sd)):
        a, b = max(a, lo), min(b, hi)
        if a < b:
            parts.append(torch.linspace(a, b, 200001, dtype=torch.float64))
    f = torch.cat(parts).unique()
    dens = torch.exp(-0.5 * (f - m) ** 2 / v) / math.sqrt(2 * math.pi * v)
    below = torch.trapz((y * f - f.exp()) * dens, f)
    above = (y * cap - math.exp(cap)) * torch.special.ndtr(torch.tensor((m - cap) / sd, dtype=torch.float64))
    return float(below + above) - math.lgamma(y + 1)


def _normal(m, v, dtype=torch.float64, grad=False):
    m = torch.as_tensor(m, dtype=dtype).requires_grad_(grad)
    v = torch.as_tensor(v, dtype=dtype).requires_grad_(grad)
    return MultivariateNormal(m, DiagLinearOperator(v)), m, v


def _qexp(m, v, q, dtype=torch.float64, grad=False):
    m = torch.as_tensor(m, dtype=dtype).requires_grad_(grad)
    v = torch.as_tensor(v, dtype=dtype).requires_grad_(grad)
    return MultivariateQExponential(m, DiagLinearOperator(v), power=torch.tensor(q, dtype=dtype)), m, v


class TestValues(BaseTestCase, unittest.TestCase):
    seed = 0
    cases = (
        (0.0, 0.0, 1.0, 60.0),
        (3.0, 1.0, 0.5, 60.0),
        (400.0, 6.0, 0.01, 60.0),
        (1e4, 9.0, 1.0, 60.0),
        (7.0, 0.0, 9.0, 60.0),  # wide: e^f N(f; m, v) peaks 3 sd above the mean
        (3.0, 0.0, 4.0, 2.0),  # the cap within the bulk of f
        (400.0, 0.0, 4.0, 4.0),  # the count far above the capped rate
        (5.0, 3.0, 0.25, 3.0),  # the cap at the mean
        (2.0, 8.0, 1.0, 4.0),  # the mean above the cap
    )

    def test_gaussian(self):
        for y, m, v, cap in self.cases:
            likelihood = PoissonLikelihood(link="exp", max_log_rate=cap)
            ref = _reference(y, m, v, cap)
            # relative to the size of the terms y E[min(f, c)], E[e^min(f, c)] and log y! (the reference sums them)
            scale = max(1.0, abs(ref), y * abs(m), math.exp(min(m + v / 2, cap)), math.lgamma(y + 1))
            for dtype, rtol in ((torch.float64, 1e-10), (torch.float32, 1e-6)):
                out = float(likelihood.expected_log_prob(torch.tensor([y], dtype=dtype), _normal([m], [v], dtype)[0]))
                self.assertLess(abs(out - ref), rtol * scale, msg=f"{dtype} y={y} m={m} v={v} cap={cap}")

    def test_qexponential(self):
        # the quadrature of the mixing law of the Gaussian integrals given the mixing variable, in closed form (checked
        # against the trapezoid rule in test_gaussian; see also test_poisson_follow_up_review)
        for q in (0.5, 1.0, 1.5):
            for y, m, v in ((0.0, 0.0, 0.1), (3.0, 1.0, 0.5), (400.0, 6.0, 0.01)):
                dist = _qexp([m], [v], q)[0]
                quad = dist.mixing.quadrature
                xi, w = quad.nodes.reshape(-1).exp(), quad.log_weights().reshape(-1).exp()
                full = torch.ones_like(xi)
                terms = _expected_terms(y * full, m * full, v / xi, 60.0, None, near=True)
                ref = float((w * terms).sum()) - math.lgamma(y + 1)
                out = float(
                    PoissonLikelihood(link="exp").expected_log_prob(torch.tensor([y], dtype=torch.float64), dist)
                )
                self.assertLess(abs(out - ref), 1e-8 * max(1.0, abs(ref)), msg=f"q={q} y={y} m={m} v={v}")

    def test_close_to_quadrature_for_narrow_marginals(self):
        # where the 20-node Gauss-Hermite rule is accurate (narrow Gaussian f, the cap far away), the same values
        likelihood = PoissonLikelihood(link="exp")
        m = torch.linspace(-2.0, 4.0, 25, dtype=torch.float64)
        v = torch.linspace(0.01, 0.3, 25, dtype=torch.float64)
        y = torch.poisson(m.exp())
        dist = _normal(m, v)[0]
        self.assertAllClose(
            likelihood.expected_log_prob(y, dist),
            _OneDimensionalLikelihood.expected_log_prob(likelihood, y, dist),
            rtol=1e-7,  # the Gauss-Hermite weights are stored in single precision
            atol=1e-7,
        )

    def test_large_counts_single_precision(self):
        # no cancellation of terms of size y log y: single and double precision agree at the same inputs
        likelihood = PoissonLikelihood(link="exp")
        for count in (3000.0, 1e7, 1e9):
            m = torch.tensor([math.log(count) + k / math.sqrt(count) for k in (-4, -1, 0, 1, 4)])
            for var in (1e-6, 1e-4, 1e-2):
                v, y = torch.full_like(m, var), torch.full_like(m, count)
                single = likelihood.expected_log_prob(y, _normal(m, v, torch.float32)[0]).double()
                double = likelihood.expected_log_prob(y.double(), _normal(m.double(), v.double())[0])
                tol = 2e-3 * math.log(count) + 2e-7 * double.abs()
                self.assertTrue(bool(((single - double).abs() <= tol).all()), msg=f"count={count} var={var}")


class TestGradients(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_against_differences(self):
        e = 1e-5
        for y, m, v, cap in TestValues.cases:
            likelihood = PoissonLikelihood(link="exp", max_log_rate=cap)
            for q in (2.0, 1.0):
                make = (
                    (lambda a, b, grad=False: _normal([a], [b], grad=grad))
                    if q == 2.0
                    else (lambda a, b, grad=False: _qexp([a], [b], q, grad=grad))
                )
                dist, mt, vt = make(m, v, grad=True)
                gm, gv = torch.autograd.grad(
                    likelihood.expected_log_prob(torch.tensor([y], dtype=torch.float64), dist).sum(), (mt, vt)
                )

                def value(a, b):
                    return float(likelihood.expected_log_prob(torch.tensor([y], dtype=torch.float64), make(a, b)[0]))

                dm = (value(m + e, v) - value(m - e, v)) / (2 * e)
                dv = (value(m, v * (1 + e)) - value(m, v * (1 - e))) / (2 * e * v)
                for a, b in ((float(gm), dm), (float(gv), dv)):
                    self.assertLess(abs(a - b), 1e-5 * max(1.0, abs(b)), msg=f"q={q} y={y} m={m} v={v} cap={cap}")

    def test_extremes_finite(self):
        # zero variance, very wide marginals (small mixing nodes), the mean above the cap, large counts
        for dtype in (torch.float32, torch.float64):
            for q in (2.0, 0.5):
                m = torch.tensor([0.0, 3.0, 50.0, 2.0, 16.0], dtype=dtype, requires_grad=True)
                v = torch.tensor([1.0, 1e6, 1.0, 4.0, 1e-4], dtype=dtype, requires_grad=True)
                y = torch.tensor([2.0, 3.0, 1e6, 0.0, 1e7], dtype=dtype)
                dist = (
                    MultivariateNormal(m, DiagLinearOperator(v))
                    if q == 2.0
                    else (MultivariateQExponential(m, DiagLinearOperator(v), power=torch.tensor(q, dtype=dtype)))
                )
                out = PoissonLikelihood(link="exp").expected_log_prob(y, dist)
                grads = torch.autograd.grad(out.sum(), (m, v))
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))


class TestBehaviour(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_zero_variance(self):
        likelihood = PoissonLikelihood(link="exp", max_log_rate=4.0)
        m = torch.tensor([1.0, 6.0, -2.0], dtype=torch.float64, requires_grad=True)
        v = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        y = torch.tensor([3.0, 2.0, 0.0], dtype=torch.float64)
        out = likelihood.expected_log_prob(y, MultivariateNormal(m, DiagLinearOperator(v)))
        f = m.detach().clamp_max(4.0)
        self.assertAllClose(out, y * f - f.exp() - torch.lgamma(y + 1))
        out.sum().backward()
        self.assertTrue(bool(torch.isfinite(m.grad).all() and torch.isfinite(v.grad).all()))

    def test_batch_shapes(self):
        # samples x observations (deep models), with counts broadcast; each slice as computed alone
        likelihood = PoissonLikelihood(link="exp")
        m, v = torch.randn(3, 7, dtype=torch.float64), 0.1 + torch.rand(3, 7, dtype=torch.float64)
        y = torch.poisson(torch.full((7,), 3.0, dtype=torch.float64))
        for q in (2.0, 1.0):
            dist = _normal(m, v)[0] if q == 2.0 else _qexp(m, v, q)[0]
            out = likelihood.expected_log_prob(y, dist)
            self.assertEqual(out.shape, torch.Size([3, 7]))
            for i in range(3):
                alone = _normal(m[i], v[i])[0] if q == 2.0 else _qexp(m[i], v[i], q)[0]
                self.assertAllClose(out[i], likelihood.expected_log_prob(y, alone), rtol=1e-12, atol=1e-12)

    def test_validation_and_inference_mode(self):
        likelihood = PoissonLikelihood(link="exp")
        dist = _normal([0.0, 1.0], [1.0, 0.5])[0]
        with self.assertRaises(ValueError):
            likelihood.expected_log_prob(torch.tensor([1.5, 2.0], dtype=torch.float64), dist)
        with self.assertRaises(ValueError):
            likelihood.expected_log_prob(torch.tensor([-1.0, 2.0], dtype=torch.float64), dist)
        default = torch.distributions.Distribution._validate_args
        torch.distributions.Distribution.set_default_validate_args(False)
        try:  # without validation, as the log density of the conditional distribution
            out = likelihood.expected_log_prob(torch.tensor([1.5, 2.0], dtype=torch.float64), dist)
            self.assertTrue(bool(torch.isfinite(out).all()))
        finally:
            torch.distributions.Distribution.set_default_validate_args(default)
        y = torch.tensor([3.0, 0.0], dtype=torch.float64)
        expected = likelihood.expected_log_prob(y, _qexp([0.0, 1.0], [1.0, 0.5], 1.0)[0])
        with torch.inference_mode():
            out = likelihood.expected_log_prob(y.clone(), _qexp([0.0, 1.0], [1.0, 0.5], 1.0)[0])
        self.assertEqual(out.tolist(), expected.tolist())

    def test_precision_and_link(self):
        likelihood = PoissonLikelihood(link="exp")
        m, v = torch.tensor([0.5, 2.0]), torch.tensor([0.2, 1.0])
        y = torch.tensor([1.0, 7.0])
        half = likelihood.expected_log_prob(y, _normal(m.half(), v.half(), torch.float16)[0])
        self.assertEqual(half.dtype, torch.float32)
        self.assertAllClose(
            half, likelihood.expected_log_prob(y, _normal(m.half().float(), v.half().float(), torch.float32)[0])
        )
        # the softplus link keeps the Gauss-Hermite rule
        softplus = PoissonLikelihood()
        dist = _normal(m.double(), v.double())[0]
        self.assertEqual(
            softplus.expected_log_prob(y.double(), dist).tolist(),
            _OneDimensionalLikelihood.expected_log_prob(softplus, y.double(), dist).tolist(),
        )


if __name__ == "__main__":
    unittest.main()
