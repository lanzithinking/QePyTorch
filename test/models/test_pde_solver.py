#!/usr/bin/env python3
"""PDE solver helpers: the q-exponential residual loss and the linearized propagation (review P13)."""

import unittest

import torch
from linear_operator import to_linear_operator

import qpytorch
from qpytorch.distributions import MultivariateQExponential
from qpytorch.test import BaseTestCase


class _Solver(qpytorch.models.PDESolver):
    def __init__(self, lhs_f):
        vd = qpytorch.variational.CholeskyVariationalDistribution(4, power=torch.tensor(1.0))
        super().__init__(lhs_f, qpytorch.variational.VariationalStrategy(self, torch.rand(4, 1), vd))


class TestPDESolverHelpers(BaseTestCase, unittest.TestCase):
    seed = 0

    def setUp(self):
        super().setUp()
        self.A = torch.randn(3, 4)
        self.solver = _Solver(lambda u: u @ self.A.mT + 1.0)

    def test_qloss(self):
        rhs = torch.randn(3)
        for q in [2.0, 1.5]:
            small = self.solver.qloss(rhs + 0.1, rhs, power=q)
            large = self.solver.qloss(rhs + 10.0, rhs, power=q)
            self.assertLess(float(small), float(large))
            lhs = (rhs + 1.0).requires_grad_()
            self.solver.qloss(lhs, rhs, power=q).backward()
            self.assertGreater(float(lhs.grad.abs().sum()), 0.0)
        # q = 2: the Gaussian negative log density
        expected = 0.5 * 3 * torch.log(torch.tensor(2 * torch.pi)) + 0.5 * 4.0 * 3
        self.assertAllClose(self.solver.qloss(rhs + 2.0, rhs, power=2.0), expected, rtol=1e-5, atol=1e-5)

    def test_propagate_linear_map(self):
        L = torch.randn(4, 4)
        C = L @ L.T + torch.eye(4)
        mu = torch.randn(4, requires_grad=True)
        for covar in [C, to_linear_operator(C)]:
            dist = MultivariateQExponential(mu, covar, power=torch.tensor(1.0), nu=3.0, rho=2.0)
            out = self.solver.propagate(dist, diag=False, eps=0.0)
            self.assertAllClose(out.mean, self.A @ mu.detach() + 1.0, rtol=1e-5, atol=1e-5)
            self.assertAllClose(out.covariance_matrix, self.A @ C @ self.A.T, rtol=1e-4, atol=1e-4)
            self.assertEqual((float(out.nu), float(out.rho)), (3.0, 2.0))
            diag = self.solver.propagate(dist, diag=True, eps=0.0)
            self.assertAllClose(diag.variance, (self.A @ C @ self.A.T).diagonal(), rtol=1e-4, atol=1e-4)
            out.mean.sum().backward()
            self.assertAllClose(mu.grad, self.A.sum(0), rtol=1e-5, atol=1e-5)
            mu.grad = None


if __name__ == "__main__":
    unittest.main()
