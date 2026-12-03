#!/usr/bin/env python3

from __future__ import annotations

from typing import Union

import torch

from ..distributions import Delta, Distribution, MultivariateNormal, MultivariateQExponential, QExponentialMixing
from ._variational_distribution import _VariationalDistribution


class DeltaVariationalDistribution(_VariationalDistribution):
    r"""
    This :obj:`~qpytorch.variational._VariationalDistribution` object replaces a variational distribution
    with a single particle. It is equivalent to doing MAP inference.

    :param int num_inducing_points: Size of the variational distribution. This implies that the variational mean
        should be this size, and the variational covariance matrix should have this many rows and columns.
    :param batch_shape: Specifies an optional batch size
        for the variational parameters. This is useful for example when doing additive variational inference.
    :type batch_shape: :obj:`torch.Size`, optional
    :param float mean_init_std: (Default: 1e-3) Standard deviation of gaussian (q-exponential) noise to add to the mean initialization.
    """

    def __init__(
        self,
        num_inducing_points: int,
        batch_shape: torch.Size = torch.Size([]),
        mean_init_std: float = 1e-3,
        **kwargs,
    ):
        super().__init__(num_inducing_points=num_inducing_points, batch_shape=batch_shape, mean_init_std=mean_init_std)
        mean_init = torch.zeros(num_inducing_points)
        mean_init = mean_init.repeat(*batch_shape, 1)
        self.register_parameter(name="variational_mean", parameter=torch.nn.Parameter(mean_init))
        self._register_qep(kwargs)

    def forward(self) -> Distribution:
        r"""
        The point mass at the variational mean. For the consistent Q-EP the variational family is
        :math:`q(\mathbf u,\xi)=q(\xi)\,\delta_{\mathbf m}(\mathbf u)` with a learned tilt of :math:`q(\xi)`, which is
        attached to the returned distribution as its `mixing` attribute (MAP in :math:`\mathbf u`, variational in
        :math:`\xi`).
        """
        delta = Delta(self.variational_mean)
        if self.is_qep and not self._legacy and self.mixing_tilt:
            delta.mixing = QExponentialMixing(self.power, **self.mixing_tilt)
        return delta

    def initialize_variational_distribution(self, prior_dist: Union[MultivariateNormal, MultivariateQExponential]) -> None:
        self.variational_mean.data.copy_(prior_dist.mean)
        self.variational_mean.data.add_(torch.randn_like(prior_dist.mean), alpha=self.mean_init_std)
