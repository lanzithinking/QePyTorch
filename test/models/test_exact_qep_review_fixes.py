#!/usr/bin/env python3
"""Exact and online prediction: missing targets, task-major multitask layouts, online variational conditioning."""

import unittest

import torch
from linear_operator.operators import BlockDiagLinearOperator

import qpytorch
from qpytorch.distributions import MultitaskMultivariateQExponential, MultivariateQExponential
from qpytorch.test import BaseTestCase


class _ExactModel(qpytorch.models.ExactQEP):
    def __init__(self, x, y, likelihood, power):
        super().__init__(x, y, likelihood)
        self.power = power
        self.mean_module = qpytorch.means.ConstantMean()
        self.covar_module = qpytorch.kernels.ScaleKernel(qpytorch.kernels.RBFKernel())

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


def _exact_model(x, y, q):
    power = torch.tensor(q, dtype=torch.float64)
    likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=power)
    model = _ExactModel(x, y, likelihood, power).double()
    with torch.no_grad():
        model.mean_module.constant.fill_(0.3)
        model.covar_module.outputscale = 1.5
        model.covar_module.base_kernel.lengthscale = 0.3
        likelihood.noise = 0.05
    model.eval()
    likelihood.eval()
    return model


class TestMissingTargets(BaseTestCase, unittest.TestCase):
    """Mean, covariance and tilt of the exact posterior use the same (observed) targets (review P1)."""

    seed = 0

    def setUp(self):
        super().setUp()
        self.x = torch.linspace(0, 1, 7, dtype=torch.float64).unsqueeze(-1)
        self.y = torch.sin(6 * self.x[:, 0])
        self.xt = torch.tensor([[0.05], [0.42], [0.9]], dtype=torch.float64)

    def _compare(self, pred, ref, q):
        self.assertAllClose(pred.mean, ref.mean, rtol=0, atol=1e-6)
        self.assertAllClose(pred.covariance_matrix, ref.covariance_matrix, rtol=0, atol=1e-6)
        if q != 2:
            self.assertAllClose(pred.nu, ref.nu, rtol=0, atol=1e-6)
            self.assertAllClose(pred.rho, ref.rho, rtol=0, atol=1e-6)

    def test_masked_prediction_equals_dropped_rows(self):
        missing = torch.tensor([1, 4])
        keep = torch.tensor([i for i in range(7) if i not in missing.tolist()])
        y_nan = self.y.clone()
        y_nan[missing] = float("nan")
        for q in [2.0, 1.0]:
            ref_model = _exact_model(self.x[keep], self.y[keep], q)
            with torch.no_grad():
                ref = ref_model(self.xt)
            for policy in ["mask", "fill"]:
                for fast in [False, True]:
                    model = _exact_model(self.x, y_nan, q)
                    settings = qpytorch.settings
                    with torch.no_grad(), settings.observation_nan_policy(policy), settings.fast_pred_var(fast):
                        pred = model(self.xt)
                    self._compare(pred, ref, q)

    def test_batch_with_asymmetric_missingness(self):
        # "fill": each batch element conditions on its own observed targets
        q = 1.0
        xb = self.x.expand(2, 7, 1)
        yb = self.y.expand(2, 7).clone()
        yb[0, 2] = float("nan")
        yb[1, 5] = float("nan")
        model = _exact_model(xb, yb, q)
        with torch.no_grad(), qpytorch.settings.observation_nan_policy("fill"):
            pred = model(self.xt.expand(2, 3, 1))
        for b, drop in [(0, 2), (1, 5)]:
            keep = torch.tensor([i for i in range(7) if i != drop])
            with torch.no_grad():
                ref = _exact_model(self.x[keep], self.y[keep], q)(self.xt)
            self.assertAllClose(pred.mean[b], ref.mean, rtol=0, atol=1e-6)
            self.assertAllClose(pred.covariance_matrix[b], ref.covariance_matrix, rtol=0, atol=1e-6)
            self.assertAllClose(pred.rho[b], ref.rho, rtol=0, atol=1e-6)
        # "mask": the mask shared by the batch (points observed in every element); the tilt stays finite
        model = _exact_model(xb, yb, q)
        with torch.no_grad(), qpytorch.settings.observation_nan_policy("mask"):
            pred = model(self.xt.expand(2, 3, 1))
        keep = torch.tensor([0, 1, 3, 4, 6])
        with torch.no_grad():
            ref = _exact_model(self.x[keep], self.y[keep], q)(self.xt)
        self.assertTrue(bool(torch.isfinite(pred.rho).all()))
        self.assertAllClose(pred.mean[0], ref.mean, rtol=0, atol=1e-6)
        self.assertAllClose(pred.covariance_matrix[1], ref.covariance_matrix, rtol=0, atol=1e-6)
        self.assertAllClose(pred.nu, ref.nu.expand(2), rtol=0, atol=1e-6)

    def test_all_missing_returns_prior(self):
        model = _exact_model(self.x, torch.full_like(self.y, float("nan")), 1.0)
        with torch.no_grad(), qpytorch.settings.observation_nan_policy("mask"):
            pred = model(self.xt)
            prior = model.forward(self.xt)
        self.assertAllClose(pred.mean, prior.mean.expand_as(pred.mean), rtol=0, atol=1e-8)
        self.assertAllClose(pred.covariance_matrix, prior.covariance_matrix, rtol=0, atol=1e-6)
        self.assertEqual(float(pred.nu), 0.0)
        self.assertEqual(float(pred.rho), 0.0)


class _MultitaskModel(qpytorch.models.ExactQEP):
    def __init__(self, x, y, likelihood, power, interleaved):
        super().__init__(x, y, likelihood)
        self.power, self.interleaved = power, interleaved
        self.mean_module = qpytorch.means.ConstantMean(batch_shape=torch.Size([2]))
        self.covar_module = qpytorch.kernels.ScaleKernel(
            qpytorch.kernels.RBFKernel(batch_shape=torch.Size([2])), batch_shape=torch.Size([2])
        )

    def forward(self, x):
        batch = MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)
        if self.interleaved:
            return MultitaskMultivariateQExponential.from_batch_qep(batch)
        return MultitaskMultivariateQExponential(
            batch.mean.mT, BlockDiagLinearOperator(batch.lazy_covariance_matrix), power=self.power, interleaved=False
        )


class TestTaskMajorLayout(BaseTestCase, unittest.TestCase):
    """A multitask model gives the same results in the interleaved and the task-major layout (review P2)."""

    seed = 0

    def _model(self, interleaved, q):
        x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
        y = torch.stack([torch.sin(6 * x[:, 0]) + 2, 3 * torch.cos(5 * x[:, 0])], -1)
        power = torch.tensor(q, dtype=torch.float64)
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=2, power=power)
        model = _MultitaskModel(x, y, likelihood, power, interleaved).double()
        with torch.no_grad():
            model.mean_module.constant.copy_(torch.tensor([2.0, -1.0]))
            model.covar_module.outputscale = torch.tensor([1.0, 4.0])
            model.covar_module.base_kernel.lengthscale = torch.tensor([[[0.3]], [[0.5]]])
            likelihood.noise = 0.05
        return model, x, y

    def test_layouts_agree(self):
        xt = torch.tensor([[0.15], [0.7]], dtype=torch.float64)
        for q in [2.0, 1.0]:
            res = []
            for interleaved in [True, False]:
                model, x, y = self._model(interleaved, q)
                mll = qpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
                model.train()
                with torch.no_grad():
                    loss = mll(model(x), y)
                model.eval()
                with torch.no_grad():
                    pred = model(xt)
                    fant = model.get_fantasy_model(
                        torch.tensor([[0.5]], dtype=torch.float64), torch.tensor([[2.5, 0.0]], dtype=torch.float64)
                    )(xt)
                res.append((loss, pred, fant))
            (la, pa, fa), (lb, pb, fb) = res
            self.assertAllClose(la, lb, rtol=0, atol=1e-8)
            self.assertAllClose(pa.mean, pb.mean, rtol=0, atol=1e-8)
            self.assertAllClose(pa.variance, pb.variance, rtol=0, atol=1e-8)
            self.assertAllClose(fa.mean, fb.mean, rtol=0, atol=1e-8)
            if q != 2:
                self.assertAllClose(pa.rho, pb.rho, rtol=0, atol=1e-8)


class _VariationalModel(qpytorch.models.ApproximateQEP):
    def __init__(self, q):
        z = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
        power = torch.tensor(q, dtype=torch.float64)
        vd = qpytorch.variational.CholeskyVariationalDistribution(6, power=power)
        strategy = qpytorch.variational.VariationalStrategy(
            self, z, vd, learn_inducing_locations=False, jitter_val=1e-10
        )
        super().__init__(strategy)
        self.power = power
        self.mean_module = qpytorch.means.ConstantMean()
        self.covar_module = qpytorch.kernels.ScaleKernel(qpytorch.kernels.RBFKernel())

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


class TestOnlineConditioning(BaseTestCase, unittest.TestCase):
    """Fantasies of a variational model condition the variational predictive exactly (review P3)."""

    seed = 0

    def test_fantasy_matches_direct_conditioning(self):
        xt = torch.tensor([[0.1], [0.45], [0.8]], dtype=torch.float64)
        xn = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
        yn = torch.tensor([0.7, -0.4], dtype=torch.float64)
        for q in [2.0, 1.0]:
            model = _VariationalModel(q).double()
            likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=model.power).double()
            likelihood.noise = 0.05
            vd = model.variational_strategy._variational_distribution
            with torch.no_grad():
                model.variational_strategy.variational_params_initialized.fill_(1)
                vd.variational_mean.copy_(torch.randn(6, dtype=torch.float64))
                chol = torch.tril(torch.randn(6, 6, dtype=torch.float64)) * 0.05 + 0.3 * torch.eye(6)
                vd.chol_variational_covar.copy_(chol)
                model.mean_module.constant.fill_(0.2)
                if q != 2:
                    vd.variational_nu = 7.0
                    vd.variational_rho = 5.0
            model.eval()
            likelihood.eval()
            model.likelihood = likelihood
            with torch.no_grad():
                joint = model(torch.cat([xt, xn]))
                mu, cov = joint.mean, joint.covariance_matrix
                fantasy = model.variational_strategy.get_fantasy_model(xn, yn, model.mean_module, model.covar_module)
                resid = yn - mu[3:]
                cnn = cov[3:, 3:] + 0.05 * torch.eye(2, dtype=torch.float64)
                mean_ref = mu[:3] + cov[:3, 3:] @ torch.linalg.solve(cnn, resid)
                cov_ref = cov[:3, :3] - cov[:3, 3:] @ torch.linalg.solve(cnn, cov[3:, :3])
                r_new = resid @ torch.linalg.solve(cnn, resid)
                for clear in [False, True]:
                    if clear:
                        fantasy.prediction_strategy._memoize_cache = {}
                    for fast in [False, True]:
                        with qpytorch.settings.fast_pred_var(fast):
                            pred = fantasy(xt)
                        self.assertAllClose(pred.mean, mean_ref, rtol=0, atol=1e-5)
                        self.assertAllClose(pred.covariance_matrix, cov_ref, rtol=0, atol=1e-5)
                        if q != 2:
                            # the posterior tilt is (nu_q + N, rho_q + r_new)
                            self.assertAllClose(pred.nu, torch.tensor(9.0, dtype=torch.float64), rtol=0, atol=1e-5)
                            self.assertAllClose(pred.rho, 5.0 + r_new, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
