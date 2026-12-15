#!/usr/bin/env python3
"""Variational strategies: learnable power with a tilt (review P11), LMC mixing (review P12), legacy multitask."""

import unittest
import warnings

import torch
from linear_operator.operators import BlockDiagLinearOperator

import qpytorch
from qpytorch.distributions import MultivariateQExponential, Power
from qpytorch.test import BaseTestCase


class _SVQEP(qpytorch.models.ApproximateQEP):
    def __init__(self, power):
        vd = qpytorch.variational.CholeskyVariationalDistribution(8, power=power)
        z = torch.linspace(0, 1, 8).unsqueeze(-1)
        super().__init__(qpytorch.variational.VariationalStrategy(self, z, vd))
        self.power = power
        self.mean_module = qpytorch.means.ZeroMean()
        self.covar_module = qpytorch.kernels.RBFKernel()

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


class TestLearnablePower(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_learnable_power_has_tilt_and_gradient(self):
        power = Power(torch.tensor(1.2), power_constraint=qpytorch.constraints.Interval(0.1, 2.0))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model = _SVQEP(power)
        self.assertFalse(any("upper bound" in str(x.message) for x in w))
        self.assertTrue(hasattr(model.variational_strategy._variational_distribution, "raw_variational_nu"))
        x = torch.rand(20, 1)
        y = torch.sin(6 * x).squeeze(-1)
        likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=power)
        mll = qpytorch.mlls.VariationalELBO(likelihood, model, num_data=20)
        loss = -mll(model(x), y)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertIsNotNone(model.power.raw_power.grad)
        hyper = [name for name, _ in model.named_hyperparameters()]
        self.assertTrue(any("raw_power" in name for name in hyper))
        # an unbounded learnable power warns (the tilt needs q <= 2)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _SVQEP(Power(torch.tensor(1.0)))
        self.assertTrue(any("power" in str(x.message).lower() for x in w))


class _LMC(qpytorch.models.ApproximateQEP):
    def __init__(self, mixing_batch_shape, num_latents=3, num_tasks=4):
        z = torch.rand(num_latents, 8, 1)
        vd = qpytorch.variational.CholeskyVariationalDistribution(
            8, batch_shape=torch.Size([num_latents]), power=torch.tensor(1.0), mixing_batch_shape=mixing_batch_shape
        )
        strategy = qpytorch.variational.LMCVariationalStrategy(
            qpytorch.variational.VariationalStrategy(self, z, vd, learn_inducing_locations=True),
            num_tasks=num_tasks,
            num_latents=num_latents,
            latent_dim=-1,
        )
        super().__init__(strategy)
        self.power = torch.tensor(1.0)
        self.mean_module = qpytorch.means.ConstantMean(batch_shape=torch.Size([num_latents]))
        self.covar_module = qpytorch.kernels.ScaleKernel(
            qpytorch.kernels.RBFKernel(batch_shape=torch.Size([num_latents])), batch_shape=torch.Size([num_latents])
        )

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


class TestLMCMixing(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_shared_mixing(self):
        model = _LMC(torch.Size([]))
        x = torch.rand(10, 1)
        out = model(x)
        self.assertEqual(out.batch_shape, torch.Size([]))
        self.assertEqual(out.nu.shape, torch.Size([]))
        indexed = model(x, task_indices=torch.randint(4, (10,)))
        self.assertEqual(indexed.nu.shape, torch.Size([]))
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=4, power=torch.tensor(1.0))
        loss = -qpytorch.mlls.VariationalELBO(likelihood, model, num_data=10)(out, torch.randn(10, 4))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_independent_latent_mixing_is_rejected(self):
        model = _LMC(torch.Size([3]))
        x = torch.rand(10, 1)
        with self.assertRaisesRegex(ValueError, "mixing variable"):
            model(x)
        with self.assertRaisesRegex(ValueError, "mixing variable"):
            model(x, task_indices=torch.randint(4, (10,)))


class TestLegacyMultitaskStrategy(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_multitask_strategy_accepts_legacy_outputs(self):
        class Model(qpytorch.models.ApproximateQEP):
            def __init__(self, interleaved):
                power = torch.tensor(1.0)
                vd = qpytorch.legacy.variational.CholeskyVariationalDistribution(
                    8, batch_shape=torch.Size([2]), power=power
                )
                strategy = qpytorch.variational.MultitaskVariationalStrategy(self, torch.rand(8, 1), vd)
                super().__init__(strategy)
                self.power, self.interleaved = power, interleaved
                self.mean_module = qpytorch.means.ZeroMean(batch_shape=torch.Size([2]))
                self.covar_module = qpytorch.kernels.RBFKernel(batch_shape=torch.Size([2]))

            def forward(self, x):
                mean, covar = self.mean_module(x), self.covar_module(x)
                return qpytorch.legacy.distributions.MultitaskMultivariateQExponential(
                    mean.mT, BlockDiagLinearOperator(covar), power=self.power, interleaved=False
                )

        out = Model(False)(torch.rand(5, 1))
        self.assertIsInstance(out, qpytorch.legacy.distributions.MultitaskMultivariateQExponential)
        self.assertEqual(out.mean.shape, torch.Size([5, 2]))


if __name__ == "__main__":
    unittest.main()
