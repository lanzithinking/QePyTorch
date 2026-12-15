#!/usr/bin/env python3
"""
Exact prediction strategies (review of 2026-12-15): fantasies of RFF models keep the mixing law, fantasies with missing
targets, RFF and SKI predictions with missing targets, multitask fantasies, gradients of the tilt with missing targets,
online variational conditioning with RFF and SKI kernels.
"""

import unittest

import torch

import qpytorch
from qpytorch.distributions import MultivariateQExponential
from qpytorch.test import BaseTestCase

from .test_exact_qep_review_fixes import _MultitaskModel


class _Model(qpytorch.models.ExactQEP):
    def __init__(self, x, y, likelihood, power, kind):
        super().__init__(x, y, likelihood)
        self.power = power
        self.mean_module = qpytorch.means.ConstantMean()
        if kind == "rbf":
            base = qpytorch.kernels.RBFKernel()
        elif kind == "rff":
            base = qpytorch.kernels.RFFKernel(num_samples=40, num_dims=1)
        else:
            base = qpytorch.kernels.GridInterpolationKernel(
                qpytorch.kernels.RBFKernel(), grid_size=30, num_dims=1, grid_bounds=[(-0.2, 1.2)]
            )
        self.covar_module = qpytorch.kernels.ScaleKernel(base)

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


def _model(x, y, q, kind="rbf", weights=None):
    power = torch.tensor(q, dtype=torch.float64)
    likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=power)
    model = _Model(x, y, likelihood, power, kind).double()
    base = model.covar_module.base_kernel
    with torch.no_grad():
        model.mean_module.constant.fill_(0.3)
        model.covar_module.outputscale = 1.5
        (base.base_kernel if kind == "ski" else base).lengthscale = 0.3
        if weights is not None:
            base.randn_weights.copy_(weights)
        likelihood.noise = 0.05
    model.eval()
    likelihood.eval()
    return model


class _Case(BaseTestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.x = torch.linspace(0, 1, 7, dtype=torch.float64).unsqueeze(-1)
        self.y = torch.sin(6 * self.x[:, 0])
        self.xt = torch.tensor([[0.05], [0.42], [0.9]], dtype=torch.float64)
        self.xn = torch.tensor([[0.3], [0.65]], dtype=torch.float64)
        self.yn = torch.tensor([0.7, -0.4], dtype=torch.float64)

    def _compare(self, pred, ref, atol=1e-6):
        self.assertAllClose(pred.mean, ref.mean, rtol=0, atol=atol)
        self.assertAllClose(pred.covariance_matrix, ref.covariance_matrix, rtol=0, atol=atol)
        self.assertEqual(float(pred.power), float(ref.power))
        self.assertAllClose(pred.nu, ref.nu, rtol=0, atol=atol)
        self.assertAllClose(pred.rho, ref.rho, rtol=1e-6, atol=atol)


class TestRFFFantasy(_Case, unittest.TestCase):
    """The fantasy model of an RFF model keeps the power and the posterior tilt (review R1)."""

    def test_fantasy_equals_direct_conditioning(self):
        for q in [2.0, 1.2]:
            model = _model(self.x, self.y, q, "rff")
            weights = model.covar_module.base_kernel.randn_weights.clone()
            with torch.no_grad():
                model(self.xt)
                pred = model.get_fantasy_model(self.xn, self.yn)(self.xt)
                ref = _model(torch.cat([self.x, self.xn]), torch.cat([self.y, self.yn]), q, "rff", weights)(self.xt)
            self._compare(pred, ref)
            if q != 2:
                self.assertEqual(float(pred.nu), 9.0)


class TestFantasyWithMissingTargets(_Case, unittest.TestCase):
    """A fantasy model conditions on the observed old and fantasy targets (review R2)."""

    def test_missing_training_target(self):
        y = self.y.clone()
        y[2] = float("nan")
        keep = torch.tensor([0, 1, 3, 4, 5, 6])
        for kind in ["rbf", "rff", "ski"]:
            for policy in ["mask", "fill"]:
                with torch.no_grad(), qpytorch.settings.observation_nan_policy(policy):
                    model = _model(self.x, y, 1.0, kind)
                    weights = model.covar_module.base_kernel.randn_weights.clone() if kind == "rff" else None
                    model(self.xt)
                    fantasy = model.get_fantasy_model(self.xn, self.yn)
                    ref = _model(
                        torch.cat([self.x[keep], self.xn]), torch.cat([self.y[keep], self.yn]), 1.0, kind, weights
                    )(self.xt)
                    atol = 1e-4 if kind == "ski" else 1e-6
                    self._compare(fantasy(self.xt), ref, atol)
                    fantasy.prediction_strategy._memoize_cache = {}  # the same after clearing the caches
                    self._compare(fantasy(self.xt), ref, atol)

    def test_missing_fantasy_target(self):
        for policy in ["mask", "fill"]:
            with torch.no_grad(), qpytorch.settings.observation_nan_policy(policy):
                model = _model(self.x, self.y, 1.0)
                model(self.xt)
                pred = model.get_fantasy_model(self.xn, torch.tensor([0.7, float("nan")], dtype=torch.float64))(
                    self.xt
                )
                ref = _model(torch.cat([self.x, self.xn[:1]]), torch.cat([self.y, self.yn[:1]]), 1.0)(self.xt)
            self._compare(pred, ref)


class TestStructuredStrategiesWithMissingTargets(_Case, unittest.TestCase):
    """RFF and SKI predictions condition on the observed targets only (review R3)."""

    def test_equals_dropped_rows(self):
        y = self.y.clone()
        y[2] = float("nan")
        keep = torch.tensor([0, 1, 3, 4, 5, 6])
        for kind in ["rff", "ski"]:
            for policy in ["mask", "fill"]:
                for fast in [False, True]:
                    settings = qpytorch.settings
                    with torch.no_grad(), settings.observation_nan_policy(policy), settings.fast_pred_var(fast):
                        model = _model(self.x, y, 1.0, kind)
                        weights = model.covar_module.base_kernel.randn_weights.clone() if kind == "rff" else None
                        pred = model(self.xt)
                        ref = _model(self.x[keep], self.y[keep], 1.0, kind, weights)(self.xt)
                    self._compare(pred, ref, 1e-4 if kind == "ski" else 1e-6)

    def test_batch_with_asymmetric_missingness_rff(self):
        xb = self.x.expand(2, 7, 1)
        yb = self.y.expand(2, 7).clone()
        yb[0, 2] = float("nan")
        yb[1, 5] = float("nan")
        model = _model(xb, yb, 1.0, "rff")
        weights = model.covar_module.base_kernel.randn_weights.clone()
        with torch.no_grad(), qpytorch.settings.observation_nan_policy("fill"):
            pred = model(self.xt.expand(2, 3, 1))
        for b, drop in [(0, 2), (1, 5)]:
            keep = torch.tensor([i for i in range(7) if i != drop])
            with torch.no_grad():
                ref = _model(self.x[keep], self.y[keep], 1.0, "rff", weights)(self.xt)
            self.assertAllClose(pred.mean[b], ref.mean, rtol=0, atol=1e-6)
            self.assertAllClose(pred.covariance_matrix[b], ref.covariance_matrix, rtol=0, atol=1e-6)
            self.assertAllClose(pred.rho[b], ref.rho, rtol=1e-6, atol=1e-6)

    def test_rff_without_missing_targets_matches_dense(self):
        # the feature-space (Woodbury) mean, covariance and tilt of the RFF strategy equal the dense solves
        model = _model(self.x, self.y, 1.0, "rff")
        with torch.no_grad():
            pred = model(self.xt)
            prior = model.forward(torch.cat([self.x, self.xt]))
            mu, cov = prior.mean, prior.covariance_matrix
            k = cov[:7, :7] + 0.05 * torch.eye(7, dtype=torch.float64)
            resid = self.y - mu[:7]
            mean = mu[7:] + cov[7:, :7] @ torch.linalg.solve(k, resid)
            covar = cov[7:, 7:] - cov[7:, :7] @ torch.linalg.solve(k, cov[:7, 7:])
        self.assertAllClose(pred.mean, mean, rtol=0, atol=1e-8)
        self.assertAllClose(pred.covariance_matrix, covar, rtol=0, atol=1e-8)
        self.assertAllClose(pred.rho, resid @ torch.linalg.solve(k, resid), rtol=1e-8, atol=1e-8)


class TestMultitaskFantasy(BaseTestCase, unittest.TestCase):
    """Fantasies of a multitask model with several new points, in both layouts (review R4)."""

    seed = 0

    def _model(self, x, y, interleaved, q):
        power = torch.tensor(q, dtype=torch.float64)
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=2, power=power)
        model = _MultitaskModel(x, y, likelihood, power, interleaved).double()
        with torch.no_grad():
            model.mean_module.constant.copy_(torch.tensor([2.0, -1.0]))
            model.covar_module.outputscale = torch.tensor([1.0, 4.0])
            model.covar_module.base_kernel.lengthscale = torch.tensor([[[0.3]], [[0.5]]])
            likelihood.noise = 0.05
        model.eval()
        return model

    def test_fantasy_equals_direct_conditioning(self):
        x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
        y = torch.stack([torch.sin(6 * x[:, 0]) + 2, 3 * torch.cos(5 * x[:, 0])], -1)
        xt = torch.tensor([[0.15], [0.7]], dtype=torch.float64)
        xn = torch.tensor([[0.5], [0.8]], dtype=torch.float64)
        yn = torch.tensor([[2.5, 0.0], [1.0, -1.0]], dtype=torch.float64)
        for interleaved in [True, False]:
            for q in [2.0, 1.0]:
                with torch.no_grad():
                    model = self._model(x, y, interleaved, q)
                    model(xt)
                    pred = model.get_fantasy_model(xn, yn)(xt)
                    ref = self._model(torch.cat([x, xn]), torch.cat([y, yn]), interleaved, q)(xt)
                self.assertAllClose(pred.mean, ref.mean, rtol=0, atol=1e-6)
                self.assertAllClose(pred.covariance_matrix, ref.covariance_matrix, rtol=0, atol=1e-6)
                if q != 2:
                    self.assertAllClose(pred.nu, ref.nu, rtol=0, atol=1e-8)
                    self.assertAllClose(pred.rho, ref.rho, rtol=1e-6, atol=1e-6)

    def test_batch_of_fantasies(self):
        # several fantasies at the same points (a batch of targets), with a Kronecker multitask kernel
        x = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
        y = torch.stack([torch.sin(6 * x[:, 0]) + 2, 3 * torch.cos(5 * x[:, 0])], -1)
        xt = torch.tensor([[0.15], [0.7]], dtype=torch.float64)
        xn = torch.tensor([[0.5], [0.8]], dtype=torch.float64)
        yn = torch.tensor([[2.5, 0.0], [1.0, -1.0]], dtype=torch.float64)
        yb = torch.stack([yn, yn + 1.0])
        for q in [2.0, 1.0]:
            with torch.no_grad():
                model = _KroneckerModel(x, y, q)
                model(xt)
                pred = model.get_fantasy_model(xn, yb)(xt)
                for b in range(2):
                    ref = _KroneckerModel(torch.cat([x, xn]), torch.cat([y, yb[b]]), q)
                    ref.load_state_dict(model.state_dict())  # the same (partly random) hyperparameters
                    ref = ref(xt)
                    self.assertAllClose(pred.mean[b], ref.mean, rtol=0, atol=1e-6)
                    self.assertAllClose(pred.variance[b], ref.variance, rtol=0, atol=1e-6)
                    if q != 2:
                        self.assertAllClose(pred.rho[b], ref.rho, rtol=1e-6, atol=1e-6)


class _KroneckerModel(qpytorch.models.ExactQEP):
    def __init__(self, x, y, q):
        power = torch.tensor(q, dtype=torch.float64)
        likelihood = qpytorch.likelihoods.MultitaskQExponentialLikelihood(num_tasks=2, power=power)
        super().__init__(x, y, likelihood)
        self.power = power
        self.mean_module = qpytorch.means.MultitaskMean(qpytorch.means.ConstantMean(), num_tasks=2)
        self.covar_module = qpytorch.kernels.MultitaskKernel(qpytorch.kernels.RBFKernel(), num_tasks=2, rank=1)
        self.double()
        with torch.no_grad():
            self.covar_module.data_covar_module.lengthscale = 0.3
            self.covar_module.task_covar_module.covar_factor.copy_(torch.tensor([[1.0], [0.5]]))
            likelihood.noise = 0.05
        self.eval()

    def forward(self, x):
        return qpytorch.distributions.MultitaskMultivariateQExponential(
            self.mean_module(x), self.covar_module(x), power=self.power
        )


class TestTiltGradientWithMissingTargets(_Case, unittest.TestCase):
    """The gradients of the posterior tilt and mean through missing targets are those without them (review R6)."""

    def test_gradients_equal_dropped_rows(self):
        y = self.y.clone()
        y[2] = float("nan")
        keep = torch.tensor([0, 1, 3, 4, 5, 6])

        def grads(model, policy):
            settings = qpytorch.settings
            with settings.observation_nan_policy(policy), settings.detach_test_caches(False):
                pred = model(torch.tensor([[0.3]], dtype=torch.float64))
                (pred.rho.sum() + pred.mean.sum()).backward()
            return model.covar_module.raw_outputscale.grad, model.mean_module.constant.grad

        ref = grads(_model(self.x[keep], self.y[keep], 1.0), "ignore")
        for policy in ["mask", "fill"]:
            res = grads(_model(self.x, y, 1.0), policy)
            for a, b in zip(res, ref):
                self.assertTrue(bool(torch.isfinite(a).all()))
                self.assertAllClose(a, b, rtol=1e-6, atol=1e-8)


class _VariationalModel(qpytorch.models.ApproximateQEP):
    def __init__(self, q, kind):
        z = torch.linspace(0, 1, 6, dtype=torch.float64).unsqueeze(-1)
        power = torch.tensor(q, dtype=torch.float64)
        vd = qpytorch.variational.CholeskyVariationalDistribution(6, power=power)
        strategy = qpytorch.variational.VariationalStrategy(
            self, z, vd, learn_inducing_locations=False, jitter_val=1e-10
        )
        super().__init__(strategy)
        self.power = power
        self.mean_module = qpytorch.means.ConstantMean()
        if kind == "rff":
            base = qpytorch.kernels.RFFKernel(num_samples=40, num_dims=1)
        else:
            base = qpytorch.kernels.GridInterpolationKernel(
                qpytorch.kernels.RBFKernel(), grid_size=30, num_dims=1, grid_bounds=[(0.0, 1.0)]
            )
        self.covar_module = qpytorch.kernels.ScaleKernel(base)

    def forward(self, x):
        return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)


class TestOnlineConditioningStructuredKernels(BaseTestCase, unittest.TestCase):
    """
    Fantasies of variational models with RFF and SKI kernels condition the variational predictive exactly and keep
    the mixing law (review R1, R10); they do not depend on the random state (no random initialization point).
    """

    seed = 0

    def test_fantasy_matches_direct_conditioning(self):
        xt = torch.tensor([[0.1], [0.45], [0.8]], dtype=torch.float64)
        xn = torch.tensor([[0.3], [0.6]], dtype=torch.float64)
        yn = torch.tensor([0.7, -0.4], dtype=torch.float64)
        for kind in ["rff", "ski"]:
            for q in [2.0, 1.0]:
                model = _VariationalModel(q, kind).double()
                likelihood = qpytorch.likelihoods.QExponentialLikelihood(power=model.power).double()
                likelihood.noise = 0.05
                vd = model.variational_strategy._variational_distribution
                base = model.covar_module.base_kernel
                with torch.no_grad():
                    model.variational_strategy.variational_params_initialized.fill_(1)
                    vd.variational_mean.copy_(torch.randn(6, dtype=torch.float64))
                    chol = torch.tril(torch.randn(6, 6, dtype=torch.float64)) * 0.05 + 0.3 * torch.eye(6)
                    vd.chol_variational_covar.copy_(chol)
                    model.mean_module.constant.fill_(0.2)
                    (base.base_kernel if kind == "ski" else base).lengthscale = 0.3
                    if q != 2:
                        vd.variational_nu = 7.0
                        vd.variational_rho = 5.0
                model.eval()
                likelihood.eval()
                model.likelihood = likelihood
                with torch.no_grad():
                    joint = model(torch.cat([xt, xn]))
                    mu, cov = joint.mean, joint.covariance_matrix
                    resid = yn - mu[3:]
                    cnn = cov[3:, 3:] + 0.05 * torch.eye(2, dtype=torch.float64)
                    mean_ref = mu[:3] + cov[:3, 3:] @ torch.linalg.solve(cnn, resid)
                    cov_ref = cov[:3, :3] - cov[:3, 3:] @ torch.linalg.solve(cnn, cov[3:, :3])
                    r_new = resid @ torch.linalg.solve(cnn, resid)
                    for seed in [0, 1, 2]:
                        torch.manual_seed(seed)
                        model.variational_strategy._memoize_cache = {}
                        fantasy = model.variational_strategy.get_fantasy_model(
                            xn, yn, model.mean_module, model.covar_module
                        )
                        for fast in [False, True]:
                            with qpytorch.settings.fast_pred_var(fast):
                                pred = fantasy(xt)
                            self.assertAllClose(pred.mean, mean_ref, rtol=0, atol=1e-5)
                            self.assertAllClose(pred.covariance_matrix, cov_ref, rtol=0, atol=1e-5)
                            if q != 2:
                                self.assertEqual(float(pred.power), q)
                                self.assertAllClose(pred.nu, torch.tensor(9.0, dtype=torch.float64), rtol=0, atol=1e-6)
                                self.assertAllClose(pred.rho, 5.0 + r_new, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
