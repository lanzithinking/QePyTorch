#!/usr/bin/env python3

r"""
Priors based on the **legacy** q-exponential distributions (QPyTorch v0.2). The priors without the ``Legacy``
prefix (:mod:`qpytorch.priors.qep_priors`) use the consistent q-exponential distributions.
"""

from __future__ import annotations

import torch
from torch.nn import Module as TModule
from linear_operator import to_linear_operator

from ..distributions import LegacyMultivariateQExponential, LegacyQExponential
from gpytorch.priors.prior import Prior
from gpytorch.priors.utils import _bufferize_attributes, _del_attributes

QEP_LAZY_PROPERTIES = ("covariance_matrix",)


class LegacyQExponentialPrior(Prior, LegacyQExponential):
    r"""
    Legacy QExponential Prior (legacy Q-EP of Li et al., 2023, as in QPyTorch v0.2)

    .. math::
        p(x) = \frac q2 (2\pi\sigma^2)^{-\frac12} \left|\frac{x-\mu}{\sigma}\right|^{\frac q2-1}
        \exp\left\{-\frac12\left|\frac{x-\mu}{\sigma}\right|^q\right\}

    where mu is the mean and sigma^2 is the variance.
    """

    def __init__(self, loc, scale, power=torch.tensor(1.0), validate_args=False, transform=None):
        TModule.__init__(self)
        LegacyQExponential.__init__(self, loc=loc, scale=scale, power=power, validate_args=validate_args)
        _bufferize_attributes(self, ("loc", "scale"))
        self._transform = transform

    def expand(self, batch_shape):
        batch_shape = torch.Size(batch_shape)
        return LegacyQExponentialPrior(self.loc.expand(batch_shape), self.scale.expand(batch_shape), self.power)


class LegacyMultivariateQExponentialPrior(Prior, LegacyMultivariateQExponential):
    """Legacy Multivariate Q-Exponential prior (legacy Q-EP of Li et al., 2023, as in QPyTorch v0.2)

    pdf(x) = q/2 * det(2 * pi * Sigma)^-0.5 * r^((q/2-1)*d/2) * exp(-0.5 * r^(q/2)), r = (x - mu)' Sigma^-1 (x - mu)

    where mu is the mean and Sigma > 0 is the covariance matrix.
    """

    def __init__(
        self, mean, covariance_matrix, power=torch.tensor(1.0), validate_args=False, transform=None
    ):
        TModule.__init__(self)
        LegacyMultivariateQExponential.__init__(
            self,
            mean=mean,
            covariance_matrix=covariance_matrix,
            power=power,
            validate_args=validate_args,
        )
        _bufferize_attributes(self, ("loc",))
        self._transform = transform

    def cuda(self, device=None):
        """Applies module-level cuda() call and resets all lazy properties"""
        module = self._apply(lambda t: t.cuda(device))
        _del_attributes(module, QEP_LAZY_PROPERTIES)
        return module

    def cpu(self):
        """Applies module-level cpu() call and resets all lazy properties"""
        module = self._apply(lambda t: t.cpu())
        _del_attributes(module, QEP_LAZY_PROPERTIES)
        return module

    @property
    def lazy_covariance_matrix(self):
        if self.islazy:
            return self._covar
        else:
            return to_linear_operator(super().covariance_matrix)

    def expand(self, batch_shape):
        batch_shape = torch.Size(batch_shape)
        cov_shape = batch_shape + self.event_shape
        new_loc = self.loc.expand(batch_shape)
        new_covar = self._covar.expand(cov_shape)

        return LegacyMultivariateQExponentialPrior(mean=new_loc, covariance_matrix=new_covar, power=self.power)