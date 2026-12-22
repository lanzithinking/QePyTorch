#!/usr/bin/env python3
"""
Review of 2026-12-16 (Poisson follow-up): the expected log likelihood of a consistent q-exponential latent where the
cap of the log-rate matters, subclasses that change the conditional distribution, half precision and zero variance,
inference mode of the shared quadrature, invalid counts, and counts with leading batch dimensions.
"""

import math
import unittest

import torch
from gpytorch.settings import min_variance
from linear_operator.operators import DiagLinearOperator

from qpytorch.distributions import MultivariateNormal, MultivariateQExponential
from qpytorch.likelihoods import PoissonLikelihood
from qpytorch.likelihoods.poisson_likelihood import _expected_terms
from qpytorch.test import BaseTestCase


def _qexp(m, v, q, dtype=torch.float64, grad=False):
    m = torch.as_tensor(m, dtype=dtype).requires_grad_(grad)
    v = torch.as_tensor(v, dtype=dtype).requires_grad_(grad)
    return MultivariateQExponential(m, DiagLinearOperator(v), power=torch.tensor(q, dtype=dtype)), m, v


def _normal(m, v, dtype=torch.float64):
    m, v = torch.as_tensor(m, dtype=dtype), torch.as_tensor(v, dtype=dtype)
    return MultivariateNormal(m, DiagLinearOperator(v))


def _laplace(y, m, b, c):
    r"""
    :math:`\mathbb E[y\min(f,c)-e^{\min(f,c)}]-\log y!` for :math:`f\sim\mathrm{Laplace}(m,b)`, :math:`b\ne1`: the
    consistent q-exponential latent of power 1 (untilted) with variance :math:`v` has :math:`b=2\sqrt v`.
    """
    a = c - m
    if a >= 0:
        r = a * (1 - 1 / b)
        e_min = m - 0.5 * b * math.exp(-a / b)
        e_exp = math.exp(m) * (1 / (2 * (b + 1)) + math.expm1(r) / (2 * (b - 1)) + 0.5 * math.exp(r))
    else:
        r = a * (1 + 1 / b)
        e_min = c - 0.5 * b * math.exp(a / b)
        e_exp = math.exp(m) * (math.exp(r) / (2 * (b + 1)) + math.exp(a) - 0.5 * math.exp(r))
    return y * e_min - e_exp - math.lgamma(y + 1)


def _marginal_reference(y, m, v, q, c):
    r"""
    The same for the untilted consistent q-exponential latent of power `q`: :math:`f=m+\sqrt v\,U`, with :math:`U` of
    density proportional to :math:`e^{-|u|^q/2}`, by the trapezoid rule in :math:`t=\operatorname{asinh}u` (split at
    0 and at the cap), in double precision.
    """
    sd = math.sqrt(v)
    tc = math.asinh((c - m) / sd)
    cuts = sorted({-16.0, 0.0, 16.0, min(max(tc, -16.0), 16.0)})
    num = mass = 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        t = torch.linspace(lo, hi, 400001, dtype=torch.float64)
        u = torch.sinh(t)
        dens = torch.exp(-0.5 * u.abs() ** q) * torch.cosh(t)
        f = (m + sd * u).clamp_max(c)
        num += float(torch.trapz((y * f - f.exp()) * dens, t))
        mass += float(torch.trapz(dens, t))
    return num / mass - math.lgamma(y + 1)


def _grid_reference(y, m, v, cap, dist):
    """The same on the quadrature of the mixing law of `dist`, with the Gaussian closed form given its variable."""
    quad = dist.mixing.quadrature
    xi, w = quad.nodes.reshape(-1).exp(), quad.log_weights().reshape(-1).exp()
    full = torch.ones_like(xi)
    return float((w * _expected_terms(y * full, m * full, v / xi, cap, None, near=True)).sum()) - math.lgamma(y + 1)


class TestMixingIntegral(BaseTestCase, unittest.TestCase):
    """The expectation over the mixing variable where the cap matters (issue 1)."""

    seed = 0

    def test_laplace(self):
        # the review's example: q = 1, unit scale, y = 2, cap 60
        out = PoissonLikelihood(link="exp").expected_log_prob(
            torch.tensor([2.0], dtype=torch.float64), _qexp([0.0], [1.0], 1.0)[0]
        )
        self.assertLess(abs(float(out) / _laplace(2.0, 0.0, 2.0, 60.0) - 1.0), 1e-12)
        ms, vs, ys = (-3.0, 0.0, 3.0, 10.0), (0.01, 0.1, 0.2, 0.3, 1.0, 4.0, 25.0), (0.0, 2.0, 100.0)
        cases = [(y, m, v) for y in ys for m in ms for v in vs]
        y, m, v = (torch.tensor(t, dtype=torch.float64) for t in zip(*cases))
        for cap in (5.0, 20.0, 40.0, 60.0):
            ref = torch.tensor([_laplace(yi, mi, 2 * math.sqrt(vi), cap) for yi, mi, vi in cases], dtype=torch.float64)
            # (near b = 1, where E[e^f] diverges, the quadrature of the mixing law is accurate to about 1e-8)
            rtol64 = torch.where((2 * v.sqrt() - 1).abs() < 0.15, 1e-7, 1e-12)
            likelihood = PoissonLikelihood(link="exp", max_log_rate=cap)
            for dtype, rtol in ((torch.float64, rtol64), (torch.float32, 2e-6)):
                out = likelihood.expected_log_prob(y.to(dtype), _qexp(m.to(dtype), v.to(dtype), 1.0, dtype)[0])
                err = (out.double() - ref).abs() / ref.abs().clamp_min(1.0)
                self.assertTrue(bool((err <= rtol).all()), msg=f"cap={cap} {dtype}: worst {float(err.max()):.2e}")

    def test_other_powers(self):
        cases = ((2.0, 0.0, 1.0, 60.0), (0.0, 0.0, 0.1, 20.0), (100.0, 3.0, 0.3, 40.0), (2.0, 1.0, 4.0, 5.0))
        for q in (0.5, 1.5, 1.9):
            likelihood = {}
            for y, m, v, cap in cases:
                likelihood = PoissonLikelihood(link="exp", max_log_rate=cap)
                ref = _marginal_reference(y, m, v, q, cap)
                out = float(likelihood.expected_log_prob(torch.tensor([y], dtype=torch.float64), _qexp([m], [v], q)[0]))
                self.assertLess(abs(out - ref), 1e-8 * max(1.0, abs(ref)), msg=f"q={q} y={y} m={m} v={v} cap={cap}")

    def test_tilted(self):
        for q, nu, rho in ((1.0, 2.0, 1.0), (1.5, 0.5, 3.0)):
            for y, m, v, cap in ((2.0, 0.0, 1.0, 60.0), (100.0, 3.0, 0.3, 40.0), (0.0, -3.0, 25.0, 20.0)):
                dist = _qexp([m], [v], q)[0]
                dist.nu, dist.rho = torch.tensor(nu, dtype=torch.float64), torch.tensor(rho, dtype=torch.float64)
                ref = _grid_reference(y, m, v, cap, dist)
                out = PoissonLikelihood(link="exp", max_log_rate=cap).expected_log_prob(
                    torch.tensor([y], dtype=torch.float64), dist
                )
                self.assertLess(abs(float(out) - ref), 1e-12 * max(1.0, abs(ref)), msg=f"q={q} y={y} m={m} v={v}")

    def test_gradients(self):
        # in m and v against the derivatives of the Laplace form, in q against central differences
        y = torch.tensor([0.0, 2.0, 100.0, 2.0, 5.0], dtype=torch.float64)
        m0 = torch.tensor([-3.0, 0.0, 3.0, 30.0, 1.0], dtype=torch.float64)
        v0 = torch.tensor([0.1, 1.0, 0.05, 0.3, 4.0], dtype=torch.float64)
        dist, m, v = _qexp(m0, v0, 1.0, grad=True)
        out = PoissonLikelihood(link="exp").expected_log_prob(y, dist)
        gm, gv = torch.autograd.grad(out.sum(), (m, v))
        h = 1e-6
        for i in range(5):
            for g, (dm, dv) in ((gm, (h, 0.0)), (gv, (0.0, h))):
                up = _laplace(float(y[i]), float(m0[i]) + dm, 2 * math.sqrt(float(v0[i]) + dv), 60.0)
                down = _laplace(float(y[i]), float(m0[i]) - dm, 2 * math.sqrt(float(v0[i]) - dv), 60.0)
                ref = (up - down) / (2 * h)
                self.assertLess(abs(float(g[i]) - ref), 1e-5 * max(1.0, abs(ref)), msg=f"entry {i}")

        def total(q):
            return PoissonLikelihood(link="exp").expected_log_prob(y, _qexp(m0, v0, q)[0]).sum()

        q = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)
        dist = MultivariateQExponential(m0, DiagLinearOperator(v0), power=q)
        (g,) = torch.autograd.grad(PoissonLikelihood(link="exp").expected_log_prob(y, dist).sum(), q)
        with torch.no_grad():
            ref = (total(1.2 + 1e-5) - total(1.2 - 1e-5)) / 2e-5
        self.assertLess(abs(float(g - ref)), 1e-6 * abs(float(ref)))

    def test_shared_and_batched_laws(self):
        # an untilted law shared by a batch, and one law per batch (tilts): each slice as computed alone
        likelihood = PoissonLikelihood(link="exp")
        m, v = torch.randn(3, 7, dtype=torch.float64), 0.05 + 0.4 * torch.rand(3, 7, dtype=torch.float64)
        y = torch.poisson(torch.full((7,), 3.0, dtype=torch.float64))
        nu, rho = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64), torch.tensor([1.0, 0.5, 2.0], dtype=torch.float64)
        for tilted in (False, True):
            dist = _qexp(m, v, 1.0)[0]
            if tilted:
                dist.nu, dist.rho = nu, rho
            out = likelihood.expected_log_prob(y, dist)
            for i in range(3):
                alone = _qexp(m[i], v[i], 1.0)[0]
                if tilted:
                    alone.nu, alone.rho = nu[i], rho[i]
                self.assertAllClose(out[i], likelihood.expected_log_prob(y, alone), rtol=1e-12, atol=1e-12)


class _Exposure(PoissonLikelihood):
    """A Poisson likelihood with an exposure: the rate is exposure times e^f."""

    def forward(self, function_samples, *args, exposure=1.0, **kwargs):
        return super().forward(function_samples + math.log(exposure), *args, **kwargs)


class TestSubclassForward(BaseTestCase, unittest.TestCase):
    """A subclass that changes the conditional distribution is integrated through its forward (issue 2)."""

    seed = 0

    def test_exposure_offset(self):
        # (the generic quadrature, which does not locate the cap, is accurate for these marginals)
        likelihood, base = _Exposure(link="exp"), PoissonLikelihood(link="exp")
        y = torch.tensor([8.0, 0.0, 3.0], dtype=torch.float64)
        m, v = torch.tensor([0.2, -1.0, 0.5], dtype=torch.float64), torch.tensor(
            [0.05, 0.02, 0.01], dtype=torch.float64
        )
        shift = math.log(4.0)
        for make in (_normal, lambda m, v: _qexp(m, v, 1.5)[0]):
            dist, shifted = make(m, v), make(m + shift, v)
            ell = likelihood.expected_log_prob(y, dist, exposure=4.0)
            self.assertAllClose(ell, base.expected_log_prob(y, shifted), rtol=1e-6, atol=1e-6)
            lm = likelihood.log_marginal(y, dist, exposure=4.0)
            self.assertAllClose(lm, base.log_marginal(y, shifted), rtol=1e-6, atol=1e-6)
        f = torch.tensor([0.0, 1.0], dtype=torch.float64)
        self.assertAllClose(likelihood(f, exposure=4.0).rate, 4.0 * f.exp())


class TestPrecision(BaseTestCase, unittest.TestCase):
    """Half precision (computed in single precision) and marginals of zero variance (issue 3)."""

    seed = 0

    def test_half(self):
        # (bfloat16 marginals are not supported by GPyTorch's variance floor)
        y = torch.tensor([2.0, 0.0, 7.0])
        m, v = torch.tensor([0.0, -1.0, 2.0]), torch.tensor([1.0, 0.25, 0.5])
        likelihood = PoissonLikelihood(link="exp")
        for q in (1.0, 0.5):
            half, single = _qexp(m.half(), v.half(), q, torch.float16)[0], _qexp(m, v, q, torch.float32)[0]
            for method in ("log_marginal", "expected_log_prob"):
                a = getattr(likelihood, method)(y.half(), half)
                b = getattr(likelihood, method)(y, single)
                self.assertEqual(a.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(a).all()), msg=f"q={q} {method}")
                self.assertAllClose(a, b, rtol=1e-5, atol=1e-5)

    def test_zero_variance(self):
        likelihood = PoissonLikelihood(link="exp")
        y = torch.tensor([3.0, 3.0, 0.0], dtype=torch.float64)
        m = torch.tensor([80.0, 40.0, 70.0], dtype=torch.float64)
        f = m.clamp_max(60.0)
        direct = torch.distributions.Poisson(f.exp()).log_prob(y)
        with min_variance(float_value=0.0, double_value=0.0, half_value=0.0):
            for dist in (_normal(m, torch.zeros(3)), _qexp(m, torch.zeros(3), 1.0)[0]):
                for method in ("log_marginal", "expected_log_prob"):
                    out = getattr(likelihood, method)(y, dist)
                    self.assertAllClose(out, direct, rtol=1e-12, atol=0.0)


class TestInferenceMode(BaseTestCase, unittest.TestCase):
    """The shared quadrature gives the same values in inference mode (issue 4)."""

    seed = 0

    def test_softplus(self):
        # log of the integral of Poisson(1000; softplus(f)) N(f; 0, 1), on a fine grid in double precision
        f = torch.linspace(-12.0, 90.0, 2000001, dtype=torch.float64)
        dens = PoissonLikelihood()(f).log_prob(torch.tensor(1000.0, dtype=torch.float64)) - 0.5 * f**2
        ref = float(torch.logsumexp(dens, 0) + math.log(float(f[1] - f[0])) - 0.5 * math.log(2 * math.pi))
        likelihood = PoissonLikelihood()
        y = torch.tensor([1000.0])
        for make in (lambda: _normal([0.0], [1.0], torch.float32), lambda: _qexp([0.0], [1.0], 1.5, torch.float32)[0]):
            plain = float(likelihood.log_marginal(y, make()))
            with torch.no_grad():
                no_grad = float(likelihood.log_marginal(y, make()))
            with torch.inference_mode():
                inference = float(likelihood.log_marginal(y, make()))
            self.assertLess(abs(no_grad - plain), 1e-6 * abs(plain))
            self.assertLess(abs(inference - plain), 1e-6 * abs(plain))
        gaussian = float(likelihood.log_marginal(y, _normal([0.0], [1.0], torch.float32)))
        self.assertLess(abs(gaussian - ref), 1e-6 * abs(ref))


class TestCounts(BaseTestCase, unittest.TestCase):
    """The counts are checked before they are rounded to the working precision (issue 5)."""

    seed = 0

    def test_invalid_counts(self):
        likelihood = PoissonLikelihood(link="exp")
        for q in (2.0, 1.0):
            dist = _normal([0.0], [1.0], torch.float32) if q == 2.0 else _qexp([0.0], [1.0], q, torch.float32)[0]
            for bad in (1.00000001, math.inf, math.nan, -1.0):
                for method in ("log_marginal", "expected_log_prob"):
                    with self.assertRaises(ValueError, msg=f"{bad} {method}"):
                        getattr(likelihood, method)(torch.tensor([bad], dtype=torch.float64), dist)
            with self.assertRaises(ValueError):
                likelihood(torch.zeros(1)).log_prob(torch.tensor([1.00000001], dtype=torch.float64))

    def test_counts_beyond_single_precision(self):
        # a count that single precision does not hold (2^30 + 1): its count terms from the count as given
        likelihood = PoissonLikelihood(link="exp")
        count = 2.0**30 + 1.0
        y = torch.tensor([count], dtype=torch.float64)
        m, v = torch.tensor([20.75]), torch.tensor([2.0**-8])
        for q in (2.0, 1.0):
            make = (
                (lambda d: _normal(m.to(d), v.to(d), d)) if q == 2.0 else (lambda d: _qexp(m.to(d), v.to(d), q, d)[0])
            )
            for method in ("expected_log_prob", "log_marginal"):
                single = float(getattr(likelihood, method)(y, make(torch.float32)))
                double = float(getattr(likelihood, method)(y, make(torch.float64)))
                self.assertLess(abs(single - double), 1e-5 * abs(double), msg=f"q={q} {method}")


class TestLeadingBatches(BaseTestCase, unittest.TestCase):
    """Counts with leading batch dimensions broadcast against the marginals (issue 6)."""

    seed = 0

    def test_leading_count_batches(self):
        m, v = torch.tensor([0.3, -0.5], dtype=torch.float64), torch.tensor([0.2, 0.4], dtype=torch.float64)
        for rows in (3, 16, 20):  # 16 and 20: the numbers of nodes of the mixing rule and of the Gauss-Hermite rule
            y = torch.poisson(torch.full((rows, 2), 2.0, dtype=torch.float64))
            for likelihood in (PoissonLikelihood(link="exp"), PoissonLikelihood(), _Exposure(link="exp")):
                for make in (_normal, lambda m, v: _qexp(m, v, 1.0)[0], lambda m, v: _qexp(m, v, 1.5)[0]):
                    for method in ("expected_log_prob", "log_marginal"):
                        out = getattr(likelihood, method)(y, make(m, v))
                        self.assertEqual(out.shape, torch.Size([rows, 2]))
                        for i in (0, rows - 1):
                            alone = getattr(likelihood, method)(y[i], make(m, v))
                            self.assertAllClose(out[i], alone, rtol=1e-12, atol=1e-12)


class TestSoftplusUnderflow(BaseTestCase, unittest.TestCase):
    # the default link far in the tails of a heavy-tailed latent: the rate underflows to 0 at quadrature nodes
    def test_finite_and_as_in_double_precision(self):
        lik = PoissonLikelihood()
        y = torch.tensor([0.0, 2.0, 1.0, 7.0])
        for q, var in ((1.25, 20.0), (1.0, 5.0), (0.5, 0.5)):
            res = {}
            for dtype in (torch.float32, torch.float64):
                v = torch.tensor(var, dtype=dtype, requires_grad=True)
                m = torch.tensor([0.3, -1.0, 2.0, 1.5], dtype=dtype, requires_grad=True)
                f = MultivariateQExponential(m, torch.eye(4, dtype=dtype) * v, power=torch.tensor(q, dtype=dtype))
                out = lik.expected_log_prob(y.to(dtype), f)
                grads = torch.autograd.grad(out.sum(), [v, m])
                self.assertTrue(all(bool(torch.isfinite(t).all()) for t in (out, *grads)))
                res[dtype] = (out, *grads)
            for a, b in zip(res[torch.float32], res[torch.float64]):
                self.assertAllClose(a.double(), b, rtol=1e-4, atol=1e-4)

    def test_log_density(self):
        lik = PoissonLikelihood()
        f = torch.tensor([-150.0, -30.0, -5.0, 0.0, 3.0, 40.0], dtype=torch.float64, requires_grad=True)
        rate = torch.nn.functional.softplus(f)
        y = torch.tensor(3.0, dtype=torch.float64)
        lp = lik(f).log_prob(y)
        ref = y * torch.log(torch.log1p(torch.exp(f.detach()))) - rate.detach() - torch.lgamma(y + 1)
        ref[0] = 3.0 * -150.0 - torch.lgamma(y + 1)  # log softplus(f) = f + O(e^f) far below 0
        self.assertAllClose(lp, ref, rtol=1e-12, atol=1e-12)
        g = torch.autograd.grad(lp.sum(), f)[0]
        ref_g = y * torch.sigmoid(f.detach()) / torch.log1p(torch.exp(f.detach())) - torch.sigmoid(f.detach())
        ref_g[0] = 3.0
        self.assertAllClose(g, ref_g, rtol=1e-10, atol=1e-12)
        lp32 = lik(f.detach().float()).log_prob(y.float())
        self.assertTrue(bool(torch.isfinite(lp32).all()))
        self.assertAllClose(lp32.double(), ref, rtol=1e-6, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
