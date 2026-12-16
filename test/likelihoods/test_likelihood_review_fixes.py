#!/usr/bin/env python3
"""
Likelihoods (review of 2026-12-15): fixed multitask noise of a batch whose size is the number of tasks, gradients of
the expected log-likelihood at missing targets and zero residuals. Follow-up review: the fixed noise of fantasies.
"""

import math
import unittest

import torch

import qpytorch
from qpytorch.distributions import MultitaskMultivariateQExponential, MultivariateQExponential
from qpytorch.test import BaseTestCase


class TestFixedNoiseBatchOfTasks(BaseTestCase, unittest.TestCase):
    """A fixed noise per batch element and point is not taken for a noise per task when B = T (review R5)."""

    seed = 0

    def _diag(self, likelihood, dist, **kwargs):
        return likelihood.marginal(dist, **kwargs).covariance_matrix.diagonal(dim1=-2, dim2=-1) - 1.0

    def test_noise_shapes(self):
        b, t, n = 2, 2, 3
        noise = torch.tensor([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]], dtype=torch.float64)  # b x n
        per_task = torch.tensor([[[0.1, 0.2, 0.3], [4.0, 5.0, 6.0]], [[1.0, 2.0, 3.0], [7.0, 8.0, 9.0]]])
        per_task = per_task.double()  # b x t x n
        q = torch.tensor(1.0, dtype=torch.float64)
        likelihoods = [
            lambda z: qpytorch.likelihoods.MultitaskFixedNoiseQExponentialLikelihood(num_tasks=t, noise=z, power=q),
            lambda z: qpytorch.likelihoods.MultitaskFixedNoiseGaussianLikelihood(num_tasks=t, noise=z),
        ]
        for make in likelihoods:
            gaussian = "Gaussian" in type(make(noise)).__name__
            for interleaved in [True, False]:

                def dist(batch):
                    shape = (b,) if batch else ()
                    mean = torch.zeros(*shape, n, t, dtype=torch.float64)
                    cov = torch.eye(n * t, dtype=torch.float64).expand(*shape, n * t, n * t)
                    if gaussian:
                        return qpytorch.distributions.MultitaskMultivariateNormal(mean, cov, interleaved=interleaved)
                    return MultitaskMultivariateQExponential(mean, cov, power=q, interleaved=interleaved)

                def order(x):  # ... x n x t -> the flattened event
                    return (x if interleaved else x.mT).reshape(*x.shape[:-2], n * t)

                shared = order(noise.unsqueeze(-1).expand(b, n, t))
                # stored noise b x n: one noise per batch element and point, shared by the tasks
                self.assertAllClose(self._diag(make(noise), dist(True)), shared)
                # noise passed at call time
                self.assertAllClose(self._diag(make(noise), dist(True), noise=10 * noise), 10 * shared)
                # one noise per batch element, task and point: b x t x n
                self.assertAllClose(self._diag(make(per_task), dist(True)), order(per_task.mT))
                # a non-batch output with a noise per task (t x n) is unchanged
                self.assertAllClose(self._diag(make(noise), dist(False)), order(noise.mT))


class TestExpectedLogProbGradients(BaseTestCase, unittest.TestCase):
    """Missing targets and zero residuals give finite gradients, also when E[xi] is infinite (review R6)."""

    seed = 0

    def test_single_output(self):
        q = torch.tensor(1.0, dtype=torch.float64)
        likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=q).double()
        likelihood.noise = 0.1
        for tilt in [{}, {"nu": 3.0, "rho": 2.0}]:  # untilted q = 1: E[xi] is infinite
            ref_mean = torch.tensor([0.5, 0.2], dtype=torch.float64, requires_grad=True)
            ref = likelihood.expected_log_prob(
                torch.tensor([0.5, 0.2], dtype=torch.float64),
                MultivariateQExponential(ref_mean, torch.eye(2, dtype=torch.float64) * 0.1, power=q, **tilt),
            ).sum()
            ref.backward()
            for policy in ["mask", "fill"]:
                mean = torch.tensor([0.5, 0.0, 0.2], dtype=torch.float64, requires_grad=True)
                f = MultivariateQExponential(mean, torch.eye(3, dtype=torch.float64) * 0.1, power=q, **tilt)
                target = torch.tensor([0.5, float("nan"), 0.2], dtype=torch.float64)
                with qpytorch.settings.observation_nan_policy(policy):
                    res = likelihood.expected_log_prob(target, f).sum()
                    res.backward()
                self.assertAllClose(res, ref)
                self.assertTrue(bool(torch.isfinite(mean.grad).all()))
                self.assertAllClose(mean.grad[[0, 2]], ref_mean.grad)
                self.assertEqual(float(mean.grad[1]), 0.0)

    def test_correlated_tasks(self):
        n, t = 3, 2
        q = torch.tensor(1.0, dtype=torch.float64)
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=t, rank=1, power=q).double()
        with torch.no_grad():
            likelihood.task_noise_covar_factor.copy_(torch.tensor([[0.5], [0.3]], dtype=torch.float64))
            likelihood.noise = 0.1
        a = torch.randn(n * t, n * t, dtype=torch.float64) * 0.3
        S = a @ a.T + 0.2 * torch.eye(n * t, dtype=torch.float64)
        sigma = likelihood._shaped_noise_covar(torch.Size([n, t])).to_dense()[:t, :t].detach()
        m0 = torch.randn(n, t, dtype=torch.float64)
        for tilt in [{}, {"nu": 3.0, "rho": 2.0}]:
            for policy in ["mask", "fill"]:
                mean = m0.clone().requires_grad_(True)
                f = MultitaskMultivariateQExponential(mean, S, power=q, **tilt)
                target = m0.clone()  # zero residuals
                target[1, 0] = float("nan")
                with qpytorch.settings.observation_nan_policy(policy):
                    res = likelihood.expected_log_prob(target, f)
                    res.sum().backward()
                self.assertTrue(bool(torch.isfinite(mean.grad).all()))
                self.assertAllClose(mean.grad, torch.zeros_like(mean.grad))
                # the row with a missing task: the observed task only (its noise and latent variance)
                e_log = f.mixing.mean_log.detach()
                i = 1 * t + 1  # row 1, task 1
                ref = -0.5 * (sigma[1, 1].log() + math.log(2 * math.pi) - e_log + S[i, i] / sigma[1, 1])
                self.assertAllClose(res[1].detach(), ref, rtol=1e-6, atol=1e-8)


class TestFantasyFixedNoise(BaseTestCase, unittest.TestCase):
    """The fixed noise of a fantasy likelihood with different training and fantasy layouts (follow-up review)."""

    seed = 0

    def test_concatenated_noise(self):
        old_task, old_shared = torch.rand(2, 7) + 0.1, torch.rand(7) + 0.1
        new_task, new_shared = torch.rand(2, 3) + 0.1, torch.rand(3) + 0.1
        cases = [
            (old_task, new_shared, {}, torch.cat([old_task, new_shared.expand(2, 3)], -1)),
            (old_shared, new_task, {}, torch.cat([old_shared.expand(2, 7), new_task], -1)),
            (old_shared, new_shared, {}, torch.cat([old_shared, new_shared], -1)),
            # a batch of 4 fantasies of an unbatched model
            (
                old_task,
                new_shared,
                dict(train_batch_shape=torch.Size(), fantasy_batch_shape=torch.Size([4])),
                torch.cat([old_task, new_shared.expand(2, 3)], -1).expand(4, 2, 10),
            ),
            # a batch of 2 models: `2 x 7` and `2 x 3` are one shared noise for each model
            (
                old_task,
                new_task,
                dict(train_batch_shape=torch.Size([2]), fantasy_batch_shape=torch.Size([2])),
                torch.cat([old_task, new_task], -1),
            ),
            (
                old_task.expand(2, 2, 7),  # one noise per task for each model
                new_task,
                dict(train_batch_shape=torch.Size([2]), fantasy_batch_shape=torch.Size([2])),
                torch.cat([old_task.expand(2, 2, 7), new_task.unsqueeze(-2).expand(2, 2, 3)], -1),
            ),
        ]
        for cls, extra in [
            (qpytorch.likelihoods.MultitaskFixedNoiseGaussianLikelihood, {}),
            (qpytorch.likelihoods.MultitaskFixedNoiseQExponentialLikelihood, dict(power=torch.tensor(1.5))),
        ]:
            for old, new, shapes, expected in cases:
                likelihood = cls(num_tasks=2, noise=old, **extra)
                fantasy = likelihood.get_fantasy_likelihood(noise=new, **shapes)
                self.assertAllClose(fantasy.noise_covar.noise, expected, rtol=0, atol=0)
                self.assertAllClose(likelihood.noise_covar.noise, old, rtol=0, atol=0)  # unchanged


if __name__ == "__main__":
    unittest.main()
