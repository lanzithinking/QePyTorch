#!/usr/bin/env python3

import unittest

import torch
from linear_operator.operators import KroneckerProductLinearOperator, RootLinearOperator, ToeplitzLinearOperator

from qpytorch.distributions import MultitaskMultivariateQExponential
import qpytorch
from qpytorch.likelihoods import Likelihood, MultitaskQExponentialLikelihood
from qpytorch.test import BaseLikelihoodTestCase

POWER = 2.0

class TestMultitaskQExponentialLikelihood(BaseLikelihoodTestCase, unittest.TestCase):
    seed = 2; _power = POWER

    def _create_conditional_input(self, batch_shape=torch.Size([])):
        return torch.randn(*batch_shape, 5, 4)

    def _create_marginal_input(self, batch_shape=torch.Size([])):
        data_mat = ToeplitzLinearOperator(torch.tensor([1, 0.6, 0.4, 0.2, 0.1]))
        task_mat = RootLinearOperator(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
        covar = KroneckerProductLinearOperator(data_mat, task_mat)
        return MultitaskMultivariateQExponential(torch.randn(*batch_shape, 5, 4), covar, power=torch.tensor(POWER))

    def _create_targets(self, batch_shape=torch.Size([])):
        return torch.randn(*batch_shape, 5, 4)

    def create_likelihood(self):
        return MultitaskQExponentialLikelihood(num_tasks=4, rank=2, power=torch.tensor(POWER))

    def _monte_carlo_reference(self, method, likelihood, target, input, shape):
        # The Monte Carlo references of the base test case draw independent marginals of the latent functions in
        # training mode, which drops the cross-task covariance that a rank > 0 task noise depends on: draw the
        # latent functions jointly (eval mode) instead.
        likelihood.eval()
        with qpytorch.settings.num_likelihood_samples(512):
            reference = getattr(Likelihood, method)(likelihood, target, input)
        likelihood.train()
        return reference.reshape(shape)

    def _test_log_marginal(self, batch_shape):
        likelihood = self.create_likelihood()
        likelihood.max_plate_nesting += len(batch_shape)
        input, target = self._create_marginal_input(batch_shape), self._create_targets(batch_shape)
        output = likelihood.log_marginal(target, input)
        self.assertEqual(output.shape, batch_shape + torch.Size([5]))
        reference = self._monte_carlo_reference("log_marginal", likelihood, target, input, output.shape)
        self.assertAllClose(output, reference, rtol=0.25)

    def _test_log_prob(self, batch_shape):
        likelihood = self.create_likelihood()
        likelihood.max_plate_nesting += len(batch_shape)
        input, target = self._create_marginal_input(batch_shape), self._create_targets(batch_shape)
        output = likelihood.expected_log_prob(target, input)
        self.assertEqual(output.shape, batch_shape + torch.Size([5]))
        reference = self._monte_carlo_reference("expected_log_prob", likelihood, target, input, output.shape)
        self.assertAllClose(output, reference, rtol=0.25)

    def test_marginal_variance(self):
        likelihood = MultitaskQExponentialLikelihood(num_tasks=4, rank=0, has_global_noise=False, power=torch.tensor(POWER))
        likelihood.task_noises = torch.tensor([[0.1], [0.2], [0.3], [0.4]])

        input = self._create_marginal_input()
        variance = likelihood(input).variance
        self.assertAllClose(variance, torch.tensor([1.1, 4.2, 9.3, 16.4]).repeat(5, 1))

        likelihood = MultitaskQExponentialLikelihood(num_tasks=4, rank=1, has_global_noise=True, power=torch.tensor(POWER))
        likelihood.noise = torch.tensor(0.1)
        likelihood.task_noise_covar_factor.data = torch.tensor([[1.0], [2.0], [3.0], [4.0]])

        input = self._create_marginal_input()
        variance = likelihood(input).variance
        self.assertAllClose(variance, torch.tensor([2.1, 8.1, 18.1, 32.1]).repeat(5, 1))

    def test_setters(self):
        likelihood = MultitaskQExponentialLikelihood(num_tasks=3, rank=0, power=torch.tensor(POWER))

        a = torch.randn(3, 2)
        mat = a.matmul(a.transpose(-1, -2))

        # test rank 0 setters
        likelihood.noise = 0.5
        self.assertAlmostEqual(0.5, likelihood.noise.item())

        likelihood.task_noises = torch.tensor([0.04, 0.04, 0.04])
        for i in range(3):
            self.assertAlmostEqual(0.04, likelihood.task_noises[i].item())

        with self.assertRaises(AttributeError) as context:
            likelihood.task_noise_covar = mat
        self.assertTrue("task noises" in str(context.exception))

        # test low rank setters
        likelihood = MultitaskQExponentialLikelihood(num_tasks=3, rank=2, power=torch.tensor(POWER))
        likelihood.noise = 0.5
        self.assertAlmostEqual(0.5, likelihood.noise.item())

        likelihood.task_noise_covar = mat
        self.assertAllClose(mat, likelihood.task_noise_covar)

        with self.assertRaises(AttributeError) as context:
            likelihood.task_noises = torch.tensor([0.04, 0.04, 0.04])
        self.assertTrue("task noises" in str(context.exception))


class TestMultitaskQExponentialLikelihoodNonInterleaved(TestMultitaskQExponentialLikelihood, unittest.TestCase):
    seed = 2; _power = POWER

    def _create_marginal_input(self, batch_shape=torch.Size([])):
        data_mat = ToeplitzLinearOperator(torch.tensor([1, 0.6, 0.4, 0.2, 0.1]))
        task_mat = RootLinearOperator(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
        covar = KroneckerProductLinearOperator(task_mat, data_mat)
        return MultitaskMultivariateQExponential(torch.randn(*batch_shape, 5, 4), covar, interleaved=False, power=torch.tensor(POWER))


class TestMultitaskQExponentialLikelihoodBatch(TestMultitaskQExponentialLikelihood):
    seed = 0; _power = POWER

    def create_likelihood(self):
        return MultitaskQExponentialLikelihood(num_tasks=4, rank=2, batch_shape=torch.Size([3]), power=torch.tensor(POWER))

    def test_nonbatch(self):
        pass
