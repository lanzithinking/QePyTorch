#!/usr/bin/env python3

from __future__ import annotations

import math
import warnings
from typing import Union

from abc import ABC, abstractmethod

import torch
from gpytorch.utils.warnings import OldVersionWarning

from ..constraints import Positive
from ..distributions import Distribution, MultivariateNormal, MultivariateQExponential
from ..legacy.distributions import MultivariateQExponential as LegacyMultivariateQExponential
from ..distributions.qexponential_mixing import _as_power
from ..module import Module


class _VariationalDistribution(Module, ABC):
    r"""
    Abstract base class for all Variational Distributions.

    For a Q-exponential process (when `power` is given to a subclass), the variational distribution of the
    consistent Q-EP is the augmented family

    .. math::
        q(\mathbf u, \xi) = q(\xi)\, \mathcal N(\mathbf m, \mathbf S/\xi), \qquad
        q(\xi) = F_q^{(\nu,\rho)},

    whose marginal :math:`q(\mathbf u)` is the tilted :class:`~qpytorch.distributions.MultivariateQExponential`
    :math:`\textrm{q-ED}(\mathbf m,\mathbf S;\nu,\rho)`. The tilt :math:`(\nu,\rho)` of the mixing law is
    learned (positive parameters `variational_nu`, `variational_rho`); the tilted family contains the optimal
    :math:`q(\xi)` for Q-EP regression. By default one mixing variable is shared by the batch of the variational
    distribution (marginally identical, uncorrelated latent functions); pass `mixing_batch_shape=batch_shape` for
    independent mixing variables. The tilt starts at :math:`\nu=\rho=M`, the number of inducing values that share
    a mixing variable (see `nu_init` and `rho_init` of :meth:`_register_qep`). The legacy variational distributions
    (:mod:`qpytorch.legacy.variational`) give the legacy Q-EP (Li et al., 2023) instead.

    :ivar torch.dtype dtype: The dtype of the VariationalDistribution parameters
    :ivar torch.dtype device: The device of the VariationalDistribution parameters
    """

    _legacy: bool = False  # True for the variational distributions of the legacy Q-EP

    def __init__(self, num_inducing_points: int, batch_shape: torch.Size = torch.Size([]), mean_init_std: float = 1e-3):
        super().__init__()
        self.num_inducing_points = num_inducing_points
        self.batch_shape = batch_shape
        self.mean_init_std = mean_init_std

    def _register_qep(self, kwargs: dict) -> None:
        r"""
        Read the Q-EP options from `kwargs`: `power` (the power :math:`q` of the Q-EP), and for the consistent Q-EP
        `mixing_batch_shape` (shape of the tilt, default `torch.Size([])`: one mixing variable for the batch),
        `nu_init` and `rho_init` (initial tilt, default :math:`M`, the number of inducing values that share a mixing
        variable: the number of inducing points times the size of the batch that shares it). Registers the learnable
        tilt.

        The default initial tilt :math:`\nu=\rho=M` is the law of :math:`\xi` given :math:`M` whitened inducing
        values at their typical squared distance :math:`M` from the prior mean, so that :math:`\mathbb E_q[\xi^{-1}]`
        is close to 1 and :math:`q(\mathbf u)` starts close to :math:`\mathcal N(\mathbf m,\mathbf S)`, as the
        Gaussian variational distribution does. A small tilt such as :math:`(1,1)` (the default of QPyTorch 0.3.dev
        before this change) gives :math:`\mathbb E_q[\xi^{-1}]\approx6` for :math:`q=1`: heavy-tailed draws of the
        hidden layers of a deep Q-EP, which the optimizer then switches off (a constant fit).
        """
        mixing_batch_shape = torch.Size(kwargs.pop("mixing_batch_shape", torch.Size([])))
        nu_init = kwargs.pop("nu_init", None)
        rho_init = kwargs.pop("rho_init", None)
        # number of inducing values that share one mixing variable
        batch_size = torch.Size(self.batch_shape).numel()
        num_shared = self.num_inducing_points * max(1, batch_size // max(1, mixing_batch_shape.numel()))
        nu_init = float(num_shared if nu_init is None else nu_init)
        rho_init = float(num_shared if rho_init is None else rho_init)
        if "power" not in kwargs:
            return
        self.power = kwargs.pop("power")  # a number, a tensor or a (learnable) qpytorch.distributions.Power module
        learnable = isinstance(self.power, torch.nn.Module) or (
            torch.is_tensor(self.power) and self.power.requires_grad
        )
        if self._legacy:
            return
        if not learnable and float(_as_power(self.power).detach()) == 2.0:  # no mixing variable for a fixed q = 2
            return
        if isinstance(self.power, torch.nn.Module):
            constraint = getattr(self.power, "raw_power_constraint", None)
            upper = getattr(constraint, "upper_bound", None)
            if upper is None or float(torch.as_tensor(upper).max()) > 2.0:
                warnings.warn(
                    "The learnable power of a consistent Q-EP must stay in (0, 2], but its constraint "
                    f"({constraint}) allows larger values; use "
                    "qpytorch.distributions.Power(power_constraint=qpytorch.constraints.Interval(0, 2)).",
                    UserWarning,
                )
        log_tilt = Positive(transform=torch.exp, inv_transform=torch.log)
        self.register_parameter(
            name="raw_variational_nu", parameter=torch.nn.Parameter(torch.full(mixing_batch_shape, math.log(nu_init)))
        )
        self.register_parameter(
            name="raw_variational_rho",
            parameter=torch.nn.Parameter(torch.full(mixing_batch_shape, math.log(rho_init))),
        )
        self.register_constraint("raw_variational_nu", log_tilt)
        self.register_constraint("raw_variational_rho", Positive(transform=torch.exp, inv_transform=torch.log))

    def _unregister_tilt(self) -> None:
        """Remove the learnable tilt (for a variational distribution whose mixing law is that of another one)."""
        for name in ("raw_variational_nu", "raw_variational_rho"):
            if hasattr(self, name):
                delattr(self, name)
            if hasattr(self, f"{name}_constraint"):
                delattr(self, f"{name}_constraint")

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        # checkpoints of QPyTorch <= 0.2 (legacy Q-EP) have no tilt: keep the initial tilt of q(xi)
        missing = [
            name for name in ("raw_variational_nu", "raw_variational_rho")
            if hasattr(self, name) and prefix + name not in state_dict
        ]
        if missing:
            warnings.warn(
                f"The state dict has no tilt {missing} of the variational mixing law (it was saved by QPyTorch <= 0.2,"
                " for the legacy Q-EP); the initial tilt is kept.",
                OldVersionWarning,
            )
            for name in missing:
                state_dict[prefix + name] = getattr(self, name).detach().clone()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @property
    def is_qep(self) -> bool:
        """True if this is the variational distribution of a Q-EP."""
        return hasattr(self, "power")

    @property
    def variational_nu(self) -> torch.Tensor:
        r"""The tilt :math:`\nu` of the variational mixing law :math:`q(\xi)=F_q^{(\nu,\rho)}` (consistent Q-EP)."""
        return self.raw_variational_nu_constraint.transform(self.raw_variational_nu)

    @variational_nu.setter
    def variational_nu(self, value) -> None:
        self.initialize(raw_variational_nu=self.raw_variational_nu_constraint.inverse_transform(torch.as_tensor(value)))

    @property
    def variational_rho(self) -> torch.Tensor:
        r"""The tilt :math:`\rho` of the variational mixing law :math:`q(\xi)=F_q^{(\nu,\rho)}` (consistent Q-EP)."""
        return self.raw_variational_rho_constraint.transform(self.raw_variational_rho)

    @variational_rho.setter
    def variational_rho(self, value) -> None:
        self.initialize(
            raw_variational_rho=self.raw_variational_rho_constraint.inverse_transform(torch.as_tensor(value))
        )

    @property
    def mixing_tilt(self) -> dict:
        r"""The tilt ``{"nu": ..., "rho": ...}`` of :math:`q(\xi)` (empty unless this is a consistent Q-EP)."""
        if not hasattr(self, "raw_variational_nu"):
            return {}
        return {"nu": self.variational_nu, "rho": self.variational_rho}

    def _qep(self, mean, covar) -> Union[MultivariateQExponential, LegacyMultivariateQExponential]:
        """The Q-EP variational distribution with the given mean and (scale) covariance."""
        if self._legacy:
            return LegacyMultivariateQExponential(mean, covar, power=self.power)
        return MultivariateQExponential(mean, covar, power=self.power, **self.mixing_tilt)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def forward(self) -> Distribution:
        r"""
        Constructs and returns the variational distribution

        :rtype: ~gpytorch.distributions.MultivariateNormal or ~qpytorch.distributions.MultivariateQExponential
        :return: The distribution :math:`q(\mathbf u)`
        """
        raise NotImplementedError

    def shape(self) -> torch.Size:
        r"""
        Event + batch shape of VariationalDistribution object
        :rtype: torch.Size
        """
        return torch.Size([*self.batch_shape, self.num_inducing_points])

    @abstractmethod
    def initialize_variational_distribution(self, prior_dist: Union[MultivariateNormal, MultivariateQExponential]) -> None:
        r"""
        Method for initializing the variational distribution, based on the prior distribution.

        :param ~gpytorch.distributions.Distribution prior_dist: The prior distribution :math:`p(\mathbf u)`.
        """
        raise NotImplementedError

    def __call__(self) -> Distribution:
        return self.forward()
