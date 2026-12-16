#!/usr/bin/env python3
"""
Missing targets under observation_nan_policy('mask') (follow-up review of 2026-12-15): the multitask event layouts
select the same coordinates, and the legacy Q-EP warns that it evaluates the reduced-data law.
"""

import unittest
import warnings

import torch

import qpytorch
from qpytorch.distributions import MultitaskMultivariateQExponential, MultivariateQExponential
from qpytorch.test import BaseTestCase
from qpytorch.utils.warnings import QEPInputWarning

N, T = 3, 2
MISSING = (1, 0)  # the missing target: point 1 of task 0, at different flat positions in the two layouts


def _data():
    a = torch.randn(N * T, N * T, dtype=torch.float64)
    covar = a @ a.mT + 0.5 * torch.eye(N * T, dtype=torch.float64)  # nonuniform, in the interleaved order
    mean = torch.randn(N, T, dtype=torch.float64)
    target = torch.randn(N, T, dtype=torch.float64)
    target[MISSING] = float("nan")
    perm = torch.arange(N * T).view(N, T).mT.reshape(-1)  # task-major position -> interleaved index
    return mean, covar, target, perm


def _model(likelihood, target):
    class _Model(qpytorch.models.ExactQEP):
        def forward(self, x):
            raise NotImplementedError

    return _Model(torch.zeros(N, 1, dtype=torch.float64), target, likelihood)


class TestTaskMajorMasking(BaseTestCase, unittest.TestCase):
    seed = 0

    def _check(self, values, reference):
        for value in values:
            self.assertAlmostEqual(value.item(), reference.item(), places=8)

    def test_exact_mll(self):
        mean, covar, target, perm = _data()
        keep = torch.tensor([i for i in range(N * T) if i != MISSING[0] * T + MISSING[1]])
        for q in [1.2, 2.0]:
            power = torch.tensor(q, dtype=torch.float64)
            likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(
                num_tasks=T, rank=0, power=power, has_global_noise=False
            ).double()
            likelihood.task_noises = torch.tensor([0.1, 0.2], dtype=torch.float64)
            mll = qpytorch.mlls.ExactMarginalLogLikelihood(likelihood, _model(likelihood, target))
            values, grads = [], []
            for interleaved in [True, False]:
                m = mean.clone().requires_grad_(True)
                c = covar if interleaved else covar[perm][:, perm]
                dist = MultitaskMultivariateQExponential(m, c, interleaved=interleaved, power=power)
                with qpytorch.settings.observation_nan_policy("mask"):
                    value = mll(dist, target)
                (grad,) = torch.autograd.grad(value, m)
                values.append(value.detach())
                grads.append(grad)
            # dense reference: the marginal of the observed coordinates
            m = mean.clone().requires_grad_(True)
            marginal_covar = covar + torch.diag(torch.tensor([0.1, 0.2], dtype=torch.float64).repeat(N))
            reference = MultivariateQExponential(
                m.reshape(-1)[keep], marginal_covar[keep][:, keep], power=power
            ).log_prob(target.reshape(-1)[keep]) / target.numel()
            (reference_grad,) = torch.autograd.grad(reference, m)
            self._check(values, reference)
            for grad in grads:
                self.assertTrue(torch.allclose(grad, reference_grad, atol=1e-10))
                self.assertEqual(grad[MISSING].item(), 0.0)

    def test_gaussian_likelihood(self):
        from gpytorch.distributions import MultitaskMultivariateNormal

        mean, covar, target, perm = _data()
        likelihood = qpytorch.likelihoods.MultitaskGaussianLikelihood(
            num_tasks=T, rank=0, has_global_noise=False
        ).double()
        likelihood.task_noises = torch.tensor([0.1, 0.2], dtype=torch.float64)
        for name in ["expected_log_prob", "log_marginal"]:
            values = []
            for interleaved in [True, False]:
                c = covar if interleaved else covar[perm][:, perm]
                dist = MultitaskMultivariateNormal(mean, c, interleaved=interleaved)
                with qpytorch.settings.observation_nan_policy("mask"):
                    values.append(getattr(likelihood, name)(target, dist).sum())
            self._check(values[1:], values[0])
        # the log marginal (of each observed target) against the reference of the observed coordinates
        keep = torch.tensor([i for i in range(N * T) if i != MISSING[0] * T + MISSING[1]])
        marginal_var = covar.diagonal() + torch.tensor([0.1, 0.2], dtype=torch.float64).repeat(N)
        reference = torch.distributions.Normal(mean.reshape(-1)[keep], marginal_var[keep].sqrt())
        self._check([values[0]], reference.log_prob(target.reshape(-1)[keep]).sum())


class TestLegacyMaskedLikelihood(BaseTestCase, unittest.TestCase):
    seed = 0

    def _evaluate(self, legacy, q):
        ns = qpytorch.legacy if legacy else qpytorch
        power = torch.tensor(q, dtype=torch.float64)
        likelihood = ns.likelihoods.QExponentialLikelihood(power=power).double()
        likelihood.noise = 1e-2
        covar = torch.tensor([[1.0, 0.3], [0.3, 0.8]], dtype=torch.float64)
        dist = ns.distributions.MultivariateQExponential(torch.zeros(2, dtype=torch.float64), covar, power=power)
        target = torch.tensor([0.2, float("nan")], dtype=torch.float64)
        model = qpytorch.models.ExactQEP(torch.zeros(2, 1, dtype=torch.float64), target, likelihood)
        mll = qpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        with warnings.catch_warnings(record=True) as caught, qpytorch.settings.observation_nan_policy("mask"):
            warnings.simplefilter("always")
            values = [
                mll(dist, target) * 2,
                likelihood.log_marginal(target, dist).sum(),
                likelihood.expected_log_prob(target, dist).sum(),
            ]
        reduced = ns.distributions.MultivariateQExponential(
            torch.zeros(1, dtype=torch.float64), covar[:1, :1] + 1e-2, power=power
        ).log_prob(target[:1])
        warned = [w for w in caught if issubclass(w.category, QEPInputWarning) and "reduced-data" in str(w.message)]
        return values, reduced, len(warned)

    def test_legacy_reduced_data_law(self):
        values, reduced, warned = self._evaluate(legacy=True, q=1.5)
        # the historical values (the legacy law of the observed coordinate), with a warning for each
        self.assertAlmostEqual(values[0].item(), reduced.item(), places=8)
        self.assertAlmostEqual(values[1].item(), reduced.item(), places=8)
        self.assertEqual(warned, 3)

    def test_no_warning_when_exact(self):
        for legacy, q in [(True, 2.0), (False, 1.5), (False, 2.0)]:
            values, reduced, warned = self._evaluate(legacy=legacy, q=q)
            self.assertEqual(warned, 0)
            self.assertAlmostEqual(values[0].item(), reduced.item(), places=8)


if __name__ == "__main__":
    unittest.main()
