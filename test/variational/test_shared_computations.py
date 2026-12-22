#!/usr/bin/env python3
"""
VariationalStrategy: K_ZZ and its Cholesky factor once for a sample batch of the inputs, the root form of the
predictive covariance in train mode (n <= M), one mixing law q(xi) per call shared by q(u), the predictive and the
LMC output; the diagonal of the lazy kernel matrix of QPyTorch's own kernels.
"""

import unittest
from unittest import mock

import torch

import qpytorch
from qpytorch.distributions import MultivariateNormal, MultivariateQExponential
from qpytorch.test import BaseTestCase


class _SV(qpytorch.models.ApproximateQEP):
    def __init__(self, power=None, num_induc=8, batch=(3,), kernel=None, vd="cholesky", scale=True):
        bs = torch.Size(batch)
        kw = {} if power is None else {"power": power}
        cls = {
            "cholesky": qpytorch.variational.CholeskyVariationalDistribution,
            "meanfield": qpytorch.variational.MeanFieldVariationalDistribution,
        }[vd]
        dist = cls(num_induc, batch_shape=bs, **kw)
        z = torch.rand(*bs, num_induc, 2)
        super().__init__(qpytorch.variational.VariationalStrategy(self, z, dist, learn_inducing_locations=True))
        if power is not None:
            self.power = power
        self.mean_module = qpytorch.means.ConstantMean(batch_shape=bs)
        base = kernel if kernel is not None else qpytorch.kernels.RBFKernel(batch_shape=bs)
        self.covar_module = qpytorch.kernels.ScaleKernel(base, batch_shape=bs) if scale else base

    def forward(self, x):
        mean, covar = self.mean_module(x), self.covar_module(x)
        if hasattr(self, "power"):
            return MultivariateQExponential(mean, covar, power=self.power)
        return MultivariateNormal(mean, covar)


def _perturb(model, seed=1):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, par in model.named_parameters():
            if "variational" in name:
                par.add_(0.1 * torch.randn(par.shape, generator=gen, dtype=par.dtype))
    model.variational_strategy.variational_params_initialized.fill_(1)


class TestSampleBatch(BaseTestCase, unittest.TestCase):
    seed = 0

    def _check(self, power):
        model = _SV(power).double()
        _perturb(model)
        x = torch.rand(5, 3, 7, 2, dtype=torch.float64)  # a sample batch of 5 for the batch of 3 processes
        model.train()
        module = qpytorch.variational.variational_strategy
        with mock.patch.object(module, "psd_safe_cholesky", wraps=module.psd_safe_cholesky) as spy:
            out = model(x)
            shapes = [call.args[0].shape for call in spy.call_args_list]
        # K_ZZ was factorized for the 3 processes, not for the 15 copies of the inducing points
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0][:-2].numel(), 3)
        mean, var = out.mean, out.variance
        grads = torch.autograd.grad((mean.sum() + var.sum()), list(model.parameters()), allow_unused=True)
        for s in range(5):
            ref = model(x[s])
            self.assertAllClose(mean[s], ref.mean, rtol=1e-10, atol=1e-10)
            self.assertAllClose(var[s], ref.variance, rtol=1e-10, atol=1e-10)
        ref_grads = [torch.zeros_like(p) for p in model.parameters()]
        for s in range(5):
            ref = model(x[s])
            for acc, g in zip(
                ref_grads,
                torch.autograd.grad(ref.mean.sum() + ref.variance.sum(), list(model.parameters()), allow_unused=True),
            ):
                if g is not None:
                    acc.add_(g)
        for g, r in zip(grads, ref_grads):
            if g is not None:
                self.assertAllClose(g, r, rtol=1e-8, atol=1e-10)

    def test_sample_batch_gp(self):
        self._check(None)

    def test_sample_batch_qep(self):
        self._check(torch.tensor(1.0))


class TestRootForm(BaseTestCase, unittest.TestCase):
    seed = 0

    def _check(self, vd, num_data):
        model = _SV(torch.tensor(1.5), num_induc=8, vd=vd).double()
        _perturb(model)
        x = torch.rand(3, num_data, 2, dtype=torch.float64)
        model.train()
        out = model(x, diag=False)
        covar = out.covariance_matrix
        # dense reference: K_xx - A'A + A'SA, A = L^{-1} K_Zx
        vs = model.variational_strategy
        z = vs.inducing_points
        kzz = model.covar_module(z).to_dense() + vs.jitter_val * torch.eye(8, dtype=z.dtype)
        kzx = model.covar_module(z, x).to_dense()
        kxx = model.covar_module(x).to_dense() + vs.jitter_val * torch.eye(num_data, dtype=z.dtype)
        a = torch.linalg.solve_triangular(torch.linalg.cholesky(kzz), kzx, upper=False)
        s = vs.variational_distribution.covariance_matrix
        ref = kxx - a.mT @ a + a.mT @ s @ a
        self.assertAllClose(covar, ref, rtol=1e-9, atol=1e-10)
        g = torch.autograd.grad(out.variance.sum(), list(model.parameters()), allow_unused=True, retain_graph=True)
        g_ref = torch.autograd.grad(ref.diagonal(dim1=-2, dim2=-1).sum(), list(model.parameters()), allow_unused=True)
        for u, v in zip(g, g_ref):
            if u is not None or v is not None:
                self.assertAllClose(u, v, rtol=1e-8, atol=1e-10)

    def test_root_form_cholesky(self):
        self._check("cholesky", 6)

    def test_old_form_more_inputs(self):
        self._check("cholesky", 12)

    def test_old_form_meanfield(self):
        self._check("meanfield", 6)


class TestSharedMixing(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_predictive_shares_q_u(self):
        model = _SV(torch.tensor(1.0)).double()
        _perturb(model)
        model.train()
        out = model(torch.rand(3, 6, 2, dtype=torch.float64))
        q_u = model.variational_strategy.variational_distribution
        self.assertIs(out.mixing, q_u.mixing)
        fresh = MultivariateQExponential(out.mean, out.lazy_covariance_matrix, power=out.power, nu=out.nu, rho=out.rho)
        self.assertIsNot(fresh.mixing, out.mixing)
        self.assertAllClose(out.rescalor, fresh.rescalor, rtol=1e-12, atol=0)
        # not shared in eval mode (q(u) is memoized there across calls)
        model.eval()
        out = model(torch.rand(3, 6, 2, dtype=torch.float64))
        self.assertIsNot(out.mixing, model.variational_strategy.variational_distribution.mixing)

    def test_lmc_output_shares_q_u(self):
        class LMC(qpytorch.models.ApproximateQEP):
            def __init__(self):
                self.power = torch.tensor(1.0)
                vd = qpytorch.variational.CholeskyVariationalDistribution(
                    8, batch_shape=torch.Size([3]), power=self.power
                )
                base = qpytorch.variational.VariationalStrategy(self, torch.rand(3, 8, 1), vd)
                strategy = qpytorch.variational.LMCVariationalStrategy(base, num_tasks=4, num_latents=3, latent_dim=-1)
                super().__init__(strategy)
                self.mean_module = qpytorch.means.ConstantMean(batch_shape=torch.Size([3]))
                self.covar_module = qpytorch.kernels.RBFKernel(batch_shape=torch.Size([3]))

            def forward(self, x):
                return MultivariateQExponential(self.mean_module(x), self.covar_module(x), power=self.power)

        model = LMC()
        model.train()
        out = model(torch.rand(10, 1))
        self.assertIs(out.mixing, model.variational_strategy.base_variational_strategy.variational_distribution.mixing)

    def test_mixing_keyword(self):
        nu, rho = torch.tensor(3.0, requires_grad=True), torch.tensor(5.0, requires_grad=True)
        latent = MultivariateQExponential(torch.zeros(4, 6), torch.eye(6).expand(4, 6, 6), power=1.0, nu=nu, rho=rho)
        mean, covar = torch.randn(6, 3), torch.diag(torch.rand(18) + 0.5)
        out = qpytorch.distributions.MultitaskMultivariateQExponential(mean, covar, mixing=latent.mixing)
        ref = qpytorch.distributions.MultitaskMultivariateQExponential(mean, covar, power=1.0, nu=nu, rho=rho)
        self.assertIs(out.mixing, latent.mixing)
        y = torch.randn(6, 3)
        self.assertAllClose(out.log_prob(y), ref.log_prob(y))
        self.assertAllClose(out.rescalor, ref.rescalor)
        g = torch.autograd.grad(out.log_prob(y) + out.rescalor.sum(), (nu, rho))
        g_ref = torch.autograd.grad(ref.log_prob(y) + ref.rescalor.sum(), (nu, rho))
        self.assertAllClose(torch.stack(g), torch.stack(g_ref))
        # a law whose tilt does not have the batch shape of the distribution: one with the same values is built
        batch_law = MultivariateQExponential(
            torch.zeros(4, 6), torch.eye(6), power=1.0, nu=torch.full((4,), 3.0), rho=torch.full((4,), 5.0)
        ).mixing
        wide = MultivariateQExponential(torch.zeros(2, 4, 6), torch.eye(6), mixing=batch_law)
        self.assertIsNot(wide.mixing, batch_law)
        self.assertEqual(wide.nu.shape, torch.Size([2, 4]))
        with self.assertRaises(TypeError):
            MultivariateQExponential(torch.zeros(3), torch.eye(3), mixing=1.0)


class TestKernelDiagonal(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_qpytorch_kernels(self):
        class UserKernel(qpytorch.kernels.Kernel):
            def forward(self, x1, x2, diag=False, **params):
                d = self.covar_dist(x1, x2, diag=diag, **params)
                return torch.exp(-d)

        x = torch.randn(5, 2)
        kernels = [
            qpytorch.kernels.RQKernel(),
            qpytorch.kernels.RFFKernel(num_samples=20),
            qpytorch.kernels.ProductKernel(qpytorch.kernels.RBFKernel(), qpytorch.kernels.RQKernel()),
            qpytorch.kernels.AdditiveKernel(qpytorch.kernels.RBFKernel(), qpytorch.kernels.RQKernel()),
            UserKernel(),
            qpytorch.kernels.RBFKernel(),
        ]
        for kernel in kernels:
            covar = kernel(x)
            self.assertIsInstance(covar, qpytorch.lazy.LazyEvaluatedKernelTensor)
            self.assertAllClose(covar.diagonal(dim1=-1, dim2=-2), covar.to_dense().diagonal(dim1=-1, dim2=-2))

    def test_kernel_returning_a_full_matrix(self):
        class Dot(qpytorch.kernels.Kernel):  # ignores diag=True, as a dense kernel may
            def forward(self, x1, x2, diag=False, **params):
                return x1 @ x2.mT

        x = torch.randn(5, 2)
        covar = Dot()(x)
        self.assertAllClose(covar.diagonal(dim1=-1, dim2=-2), (x * x).sum(-1))
        self.assertAllClose(Dot()(x, diag=True), (x * x).sum(-1))

    def test_variational_model_with_qpytorch_kernel(self):
        model = _SV(torch.tensor(1.0), kernel=qpytorch.kernels.RQKernel(batch_shape=torch.Size([3])), scale=False)
        model.train()
        out = model(torch.rand(3, 20, 2))  # more inputs than inducing points: the diagonal of K_xx
        self.assertTrue(bool(torch.isfinite(out.variance).all()))


class TestMigration(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_evaluated_model_moved_to_double(self):
        # the caches of evaluation mode (q(u), the prior, the Cholesky factor) go with a change of dtype or device
        for power in (None, torch.tensor(1.0, dtype=torch.float64)):
            model = _SV(power)
            _perturb(model)
            model.eval()
            x = torch.rand(3, 6, 2)
            model(x)  # fills the caches in float32
            model.double()
            out = model(x.double())
            self.assertEqual(out.mean.dtype, torch.float64)
            fresh = _SV(power).double()
            fresh.load_state_dict(model.state_dict())
            fresh.eval()
            ref = fresh(x.double())
            self.assertAllClose(out.mean, ref.mean)
            self.assertAllClose(out.variance, ref.variance)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_evaluated_model_moved_to_gpu(self):
        model = _SV(torch.tensor(1.0))
        _perturb(model)
        model.eval()
        x = torch.rand(3, 6, 2)
        ref = model(x).mean
        model.cuda()
        self.assertAllClose(model(x.cuda()).mean.cpu(), ref, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
