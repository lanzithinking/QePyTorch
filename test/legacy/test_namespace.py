#!/usr/bin/env python3
"""The qpytorch.legacy namespace: legacy classes, fallback to qpytorch, deprecated Legacy-prefixed names."""

import os
import pickle
import unittest
import warnings

import torch

import qpytorch
import qpytorch.legacy as legacy
from qpytorch.test import BaseTestCase

LEGACY_CLASSES = {
    "distributions": ["QExponential", "MultivariateQExponential", "MultitaskMultivariateQExponential"],
    "likelihoods": [
        "QExponentialLikelihood",
        "QExponentialLikelihoodWithMissingObs",
        "FixedNoiseQExponentialLikelihood",
        "QExponentialDirichletClassificationLikelihood",
        "HadamardQExponentialLikelihood",
        "MultitaskQExponentialLikelihood",
        "MultitaskFixedNoiseQExponentialLikelihood",
        "MultitaskQExponentialDirichletClassificationLikelihood",
    ],
    "priors": ["QExponentialPrior", "MultivariateQExponentialPrior"],
    "variational": [
        "CholeskyVariationalDistribution",
        "DeltaVariationalDistribution",
        "MeanFieldVariationalDistribution",
        "NaturalVariationalDistribution",
        "TrilNaturalVariationalDistribution",
    ],
    "kernels": ["QExponentialSymmetrizedKLKernel"],
}


class TestLegacyNamespace(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_legacy_classes(self):
        for sub, names in LEGACY_CLASSES.items():
            legacy_sub, consistent_sub = getattr(legacy, sub), getattr(qpytorch, sub)
            public = sorted(n for n in legacy_sub.__all__ if not n.startswith("_"))
            self.assertTrue(public == sorted(names), public)
            for name in names:
                cls = getattr(legacy_sub, name)
                self.assertTrue(cls.__module__.startswith(f"qpytorch.legacy.{sub}."), cls.__module__)
                self.assertIsNot(cls, getattr(consistent_sub, name))
                if sub in ("likelihoods", "variational"):
                    # the legacy versions extend the consistent classes of the same names
                    self.assertTrue(issubclass(cls, getattr(consistent_sub, name)))

    def test_fallback(self):
        self.assertIs(legacy.models, qpytorch.models)
        self.assertIs(legacy.mlls, qpytorch.mlls)
        self.assertIs(legacy.settings, qpytorch.settings)
        self.assertIs(legacy.Module, qpytorch.Module)
        self.assertIs(legacy.likelihoods.GaussianLikelihood, qpytorch.likelihoods.GaussianLikelihood)
        self.assertIs(legacy.variational.VariationalStrategy, qpytorch.variational.VariationalStrategy)
        self.assertIs(legacy.distributions.MultivariateNormal, qpytorch.distributions.MultivariateNormal)
        self.assertIs(legacy.distributions.Power, qpytorch.distributions.Power)
        self.assertIs(legacy.priors.GammaPrior, qpytorch.priors.GammaPrior)
        self.assertIs(legacy.kernels.RBFKernel, qpytorch.kernels.RBFKernel)
        from qpytorch.legacy import models
        from qpytorch.legacy.likelihoods import GaussianLikelihood, QExponentialLikelihood

        self.assertIs(models, qpytorch.models)
        self.assertIs(GaussianLikelihood, qpytorch.likelihoods.GaussianLikelihood)
        self.assertIs(QExponentialLikelihood, legacy.likelihoods.QExponentialLikelihood)
        self.assertIn("GaussianLikelihood", dir(legacy.likelihoods))
        self.assertIn("QExponentialLikelihood", dir(legacy.likelihoods))
        self.assertIn("models", dir(legacy))
        for module in [legacy] + [getattr(legacy, sub) for sub in LEGACY_CLASSES]:
            for name in dir(module):  # every listed name resolves (unittest discovery relies on it)
                getattr(module, name)
        for module, name in [(legacy, "nope"), (legacy.distributions, "nope"), (legacy.likelihoods, "__wrapped__")]:
            with self.assertRaises(AttributeError):
                getattr(module, name)
        with self.assertRaises(AttributeError):  # old names live only in qpytorch.<subpackage>
            legacy.distributions.LegacyQExponential

    def test_deprecated_names(self):
        for sub, names in LEGACY_CLASSES.items():
            for name in names:
                if name == "DeltaVariationalDistribution":
                    continue  # new in qpytorch.legacy, never had a Legacy-prefixed name
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    old = getattr(getattr(qpytorch, sub), "Legacy" + name)
                self.assertIs(old, getattr(getattr(legacy, sub), name))
                self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w))
                self.assertIn(f"qpytorch.legacy.{sub}.{name}", str(w[0].message))
        with self.assertRaises(AttributeError):
            qpytorch.distributions.LegacyNope

    def test_unpickle_objects_saved_before_the_move(self):
        """Objects pickled by the QPyTorch 0.3 development code before the legacy Q-EP moved to qpytorch.legacy."""
        path = os.path.join(os.path.dirname(__file__), "data", "pre_move_legacy_objects.pkl")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            with open(path, "rb") as f:
                objs = pickle.load(f)
        self.assertTrue(any(issubclass(x.category, DeprecationWarning) for x in w))
        power = torch.tensor(1.2)
        fresh = {
            "mvqe": legacy.distributions.MultivariateQExponential(torch.zeros(3), torch.eye(3), power=power),
            "mtmvqe": legacy.distributions.MultitaskMultivariateQExponential(
                torch.zeros(3, 2), torch.eye(6), power=power
            ),
            "qe": legacy.distributions.QExponential(torch.zeros(2), torch.ones(2), power=power),
            "prior": legacy.priors.QExponentialPrior(torch.tensor(0.0), torch.tensor(1.0), power=power),
        }
        for key, obj in fresh.items():
            self.assertIs(type(objs[key]), type(obj))
            value = obj.sample()
            self.assertAllClose(objs[key].log_prob(value), obj.log_prob(value))
        self.assertAllClose(objs["mvqe"].entropy(), fresh["mvqe"].entropy())
        self.assertIs(type(objs["lik"]), legacy.likelihoods.QExponentialLikelihood)
        self.assertIs(type(objs["mtlik"]), legacy.likelihoods.MultitaskQExponentialLikelihood)
        self.assertIs(type(objs["vd"]), legacy.variational.CholeskyVariationalDistribution)
        value = torch.randn(3)
        marginal = legacy.likelihoods.QExponentialLikelihood(power=power)(fresh["mvqe"])
        self.assertAllClose(objs["lik"](objs["mvqe"]).log_prob(value), marginal.log_prob(value))
        self.assertIsInstance(objs["vd"](), legacy.distributions.MultivariateQExponential)

    def test_namespace_switch(self):
        """One namespace selects the version of a whole model (exact and variational)."""
        torch.manual_seed(0)
        train_x = torch.linspace(0, 1, 20)
        train_y = torch.sin(6 * train_x) + 0.1 * torch.randn(20)
        power = torch.tensor(1.0)
        for qep, dist_cls in [(legacy, legacy.distributions.MultivariateQExponential),
                              (qpytorch, qpytorch.distributions.MultivariateQExponential)]:

            class ExactModel(qep.models.ExactQEP):
                def __init__(self, likelihood):
                    super().__init__(train_x, train_y, likelihood)
                    self.mean_module = qep.means.ConstantMean()
                    self.covar_module = qep.kernels.ScaleKernel(qep.kernels.RBFKernel())

                def forward(self, x):
                    return qep.distributions.MultivariateQExponential(
                        self.mean_module(x), self.covar_module(x), power=self.likelihood.power
                    )

            likelihood = qep.likelihoods.QExponentialLikelihood(power=power)
            model = ExactModel(likelihood)
            loss = -qep.mlls.ExactMarginalLogLikelihood(likelihood, model)(model(train_x), train_y)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            model.eval()
            with torch.no_grad():
                self.assertIsInstance(model(torch.rand(5)), dist_cls)

            for vd_name in ["CholeskyVariationalDistribution", "DeltaVariationalDistribution"]:

                class ApproxModel(qep.models.ApproximateQEP):
                    def __init__(self):
                        self.power = power
                        vd = getattr(qep.variational, vd_name)(8, power=power)
                        strategy = qep.variational.VariationalStrategy(self, torch.rand(8), vd)
                        super().__init__(strategy)
                        self.mean_module = qep.means.ConstantMean()
                        self.covar_module = qep.kernels.ScaleKernel(qep.kernels.RBFKernel())

                    def forward(self, x):
                        return qep.distributions.MultivariateQExponential(
                            self.mean_module(x), self.covar_module(x), power=power
                        )

                model, likelihood = ApproxModel(), qep.likelihoods.QExponentialLikelihood(power=power)
                loss = -qep.mlls.VariationalELBO(likelihood, model, num_data=20)(model(train_x), train_y)
                loss.backward()
                self.assertTrue(torch.isfinite(loss), vd_name)
                self.assertIsInstance(model(train_x), dist_cls)


if __name__ == "__main__":
    unittest.main()
