#!/usr/bin/env python3

from __future__ import annotations

from typing import Optional, Union

import torch
from linear_operator.operators import KroneckerProductLinearOperator, RootLinearOperator
from linear_operator.utils.interpolation import left_interp
from torch import LongTensor, Tensor

from .. import settings
from ..distributions import (
    MultitaskMultivariateNormal,
    MultitaskMultivariateQExponential,
    MultivariateNormal,
    MultivariateQExponential,
)
from ..legacy.distributions import (
    MultitaskMultivariateQExponential as LegacyMultitaskMultivariateQExponential,
    MultivariateQExponential as LegacyMultivariateQExponential,
)
from ..models.exact_prediction_strategies import _prior_kwargs
from ..module import Module
from ._variational_strategy import _VariationalStrategy


def _select_lmc_coefficients(lmc_coefficients: torch.Tensor, indices: torch.LongTensor) -> torch.Tensor:
    """
    Given a list of indices for ... x N datapoints,
      select the row from lmc_coefficient that corresponds to each datapoint

    lmc_coefficients: torch.Tensor ... x num_latents x ... x num_tasks
    indices: torch.Tesnor ... x N
    """
    batch_shape = torch.broadcast_shapes(lmc_coefficients.shape[:-1], indices.shape[:-1])

    # We will use the left_interp helper to do the indexing
    lmc_coefficients = lmc_coefficients.expand(*batch_shape, lmc_coefficients.shape[-1])[..., None]
    indices = indices.expand(*batch_shape, indices.shape[-1])[..., None]
    res = left_interp(
        indices,
        torch.ones(indices.shape, dtype=torch.long, device=indices.device),
        lmc_coefficients,
    ).squeeze(-1)
    return res


class LMCVariationalStrategy(_VariationalStrategy):
    r"""
    LMCVariationalStrategy is an implementation of the "Linear Model of Coregionalization"
    for multitask GPs (QEPs). This model assumes that there are :math:`Q` latent functions
    :math:`\mathbf g(\cdot) = [g^{(1)}(\cdot), \ldots, g^{(q)}(\cdot)]`,
    each of which is modelled by a GP (QEP).
    The output functions (tasks) are linear combination of the latent functions:

    .. math::

        f_{\text{task } i}( \mathbf x) = \sum_{q=1}^Q a_i^{(q)} g^{(q)} ( \mathbf x )

    LMCVariationalStrategy wraps an existing :obj:`~qpytorch.variational.VariationalStrategy`.
    The output will either be a :obj:`~gpytorch.distributions.MultitaskMultivariateNormal` (:obj:`~qpytorch.distributions.MultitaskMultivariateQExponential`) distribution
    (if we wish to evaluate all tasks for each input) or a :obj:`~gpytorch.distributions.MultivariateNormal` (:obj:`~qpytorch.distributions.MultivariateQExponential`)
    (if we wish to evaluate a single task for each input).

    The base variational strategy is assumed to operate on a multi-batch of GPs (QEPs), where one
    of the batch dimensions corresponds to the latent function dimension.

    .. note::

        The batch shape of the base :obj:`~qpytorch.variational.VariationalStrategy` does not
        necessarily have to correspond to the batch shape of the underlying GP (QEP) objects.

        For example, if the base variational strategy has a batch shape of `[3]` (corresponding
        to 3 latent functions), the GP (QEP) kernel object could have a batch shape of `[3]` or no
        batch shape. This would correspond to each of the latent functions having different kernels
        or the same kernel, respectivly.

    Example:
        >>> class LMCMultitaskGP(qpytorch.models.ApproximateGP):
        >>>     '''
        >>>     3 latent functions
        >>>     5 output dimensions (tasks)
        >>>     '''
        >>>     def __init__(self):
        >>>         # Each latent function shares the same inducing points
        >>>         # We'll have 32 inducing points, and let's assume the input dimensionality is 2
        >>>         inducing_points = torch.randn(32, 2)
        >>>
        >>>         # The variational parameters have a batch_shape of [3] - for 3 latent functions
        >>>         variational_distribution = qpytorch.variational.MeanFieldVariationalDistribution(
        >>>             inducing_points.size(-1), batch_shape=torch.Size([3]),
        >>>         )
        >>>         variational_strategy = qpytorch.variational.LMCVariationalStrategy(
        >>>             qpytorch.variational.VariationalStrategy(
        >>>                 self, inducing_points, variational_distribution, learn_inducing_locations=True,
        >>>             ),
        >>>             num_tasks=5,
        >>>             num_latents=3,
        >>>             latent_dim=-1,
        >>>         )
        >>>
        >>>         # Each latent function has its own mean/kernel function
        >>>         super().__init__(variational_strategy)
        >>>         self.mean_module = qpytorch.means.ConstantMean(batch_shape=torch.Size([3]))
        >>>         self.covar_module = qpytorch.kernels.ScaleKernel(
        >>>             qpytorch.kernels.RBFKernel(batch_shape=torch.Size([3])),
        >>>             batch_shape=torch.Size([3]),
        >>>         )
        >>>

    :param base_variational_strategy: Base variational strategy
    :param num_tasks: The total number of tasks (output functions)
    :param num_latents: The total number of latent functions in each group
    :param latent_dim: (Default: -1) Which batch dimension corresponds to the latent function batch.
        **Must be negative indexed**
    :param jitter_val: Amount of diagonal jitter to add for Cholesky factorization numerical stability
    """

    def __init__(
        self,
        base_variational_strategy: _VariationalStrategy,
        num_tasks: int,
        num_latents: int = 1,
        latent_dim: int = -1,
        jitter_val: float | None = None,
    ):
        Module.__init__(self)
        self.base_variational_strategy = base_variational_strategy
        self.num_tasks = num_tasks
        batch_shape = self.base_variational_strategy._variational_distribution.batch_shape

        # Check if no functions
        if latent_dim >= 0:
            raise RuntimeError(f"latent_dim must be a negative indexed batch dimension: got {latent_dim}.")
        if not (batch_shape[latent_dim] == num_latents or batch_shape[latent_dim] == 1):
            raise RuntimeError(
                f"Mismatch in num_latents: got a variational distribution of batch shape {batch_shape}, "
                f"expected the function dim {latent_dim} to be {num_latents}."
            )
        self.num_latents = num_latents
        self.latent_dim = latent_dim

        # Make the batch_shape
        self.batch_shape = list(batch_shape)
        del self.batch_shape[self.latent_dim]
        self.batch_shape = torch.Size(self.batch_shape)

        # LCM coefficients
        lmc_coefficients = torch.randn(*batch_shape, self.num_tasks)
        self.register_parameter("lmc_coefficients", torch.nn.Parameter(lmc_coefficients))

        if jitter_val is None:
            self.jitter_val = settings.variational_cholesky_jitter.value(
                self.base_variational_strategy.inducing_points.dtype
            )
        else:
            self.jitter_val = jitter_val

    @property
    def prior_distribution(self) -> Union[MultivariateNormal, MultivariateQExponential]:
        return self.base_variational_strategy.prior_distribution

    @property
    def variational_distribution(self) -> Union[MultivariateNormal, MultivariateQExponential]:
        return self.base_variational_strategy.variational_distribution

    @property
    def variational_params_initialized(self) -> bool:
        return self.base_variational_strategy.variational_params_initialized

    def kl_divergence(self) -> Tensor:
        return super().kl_divergence().sum(dim=self.latent_dim)

    @staticmethod
    def _shared_mixing_kwargs(
        latent_dist: MultivariateQExponential, latent_dim: int, tilt_shape: Optional[torch.Size] = None
    ) -> dict:
        r"""
        The mixing law of the outputs of a consistent Q-EP LMC: the latent functions must share one mixing variable
        (their linear combinations are then a Q-EP with that mixing law), so the tilt :math:`(\nu,\rho)` must not
        vary along the latent dimension (`latent_dim`, an index into the batch shape of `latent_dist`); it is removed.
        `tilt_shape` is the shape of the tilt before it was broadcast to the batch shape of `latent_dist` (e.g. one
        tilt for each group of latent functions, `G x 1`, is shared by the latent functions of a group).
        """
        kwargs = dict(latent_dist.mixing_kwargs)
        nu, rho = latent_dist.nu, latent_dist.rho
        if nu.dim() == 0:
            return kwargs
        axis = latent_dim - (len(latent_dist.batch_shape) - nu.dim())  # the tilt broadcasts from the right
        if axis < 0:
            return kwargs
        shared = nu.size(axis) == 1 and rho.size(axis) == 1
        if not shared and tilt_shape is not None:
            source_axis = latent_dim - (len(latent_dist.batch_shape) - len(tilt_shape))
            shared = source_axis < 0 or tilt_shape[source_axis] == 1
        if not shared:
            raise ValueError(
                "LMCVariationalStrategy with a consistent Q-EP needs one mixing variable shared by the latent "
                "functions (linear combinations of latent Q-EPs with independent mixing variables are not a Q-EP), "
                "but the variational distribution has one per latent function (its mixing_batch_shape includes the "
                "latent dimension). Use the default mixing_batch_shape=torch.Size([]) (or a legacy Q-EP)."
            )
        kwargs["nu"], kwargs["rho"] = nu.select(axis, 0), rho.select(axis, 0)
        return kwargs

    def __call__(
        self,
        x: Tensor,
        *,
        task_indices: Optional[LongTensor] = None,
        prior: bool = False,
        diag: bool = True,
        **kwargs,
    ) -> Union[MultitaskMultivariateNormal, MultitaskMultivariateQExponential, MultivariateNormal, MultivariateQExponential]:
        r"""
        Computes the variational (or prior) distribution
        :math:`q( \mathbf f \mid \mathbf X)` (or :math:`p( \mathbf f \mid \mathbf X)`).
        There are two modes:

        1.  Compute **all tasks** for all inputs.
            If this is the case, the task_indices attribute should be None.
            The return type will be a (... x N x num_tasks)
            :class:`~gpytorch.distributions.MultitaskMultivariateNormal` (:class:`~qpytorch.distributions.MultitaskMultivariateQExponential`).
        2.  Compute **one task** per inputs.
            If this is the case, the (... x N) task_indices tensor should contain
            the indices of each input's assigned task.
            The return type will be a (... x N)
            :class:`~gpytorch.distributions.MultivariateNormal` (:class:`~qpytorch.distributions.MultivariateQExponential`).

        :param x: (... x N x D) Input locations to evaluate variational strategy
        :param task_indices: (Default: None) Task index associated with each input.
            If this **is not** provided, then the returned distribution evaluates every input on every task
            (returns :class:`~gpytorch.distributions.MultitaskMultivariateNormal` or :class:`~qpytorch.distributions.MultitaskMultivariateQExponential`).
            If this **is** provided, then the returned distribution evaluates each input only on its assigned task.
            (returns :class:`~gpytorch.distributions.MultivariateNormal` or :class:`~qpytorch.distributions.MultivariateQExponential`).
        :param prior: (Default: False) If False, returns the variational distribution
            :math:`q( \mathbf f \mid \mathbf X)`.
            If True, returns the prior distribution
            :math:`p( \mathbf f \mid \mathbf X)`.
        :return: :math:`q( \mathbf f \mid \mathbf X)` (or the prior),
            either for all tasks (if `task_indices == None`)
            or for a specific task (if `task_indices != None`).
        :rtype: ~gpytorch.distributions.MultitaskMultivariateNormal (~qpytorch.distributions.MultitaskMultivariateQExponential) (... x N x num_tasks)
            or ~gpytorch.distributions.MultivariateNormal (~qpytorch.distributions.MultivariateQExponential) (... x N)
        """
        latent_dist = self.base_variational_strategy(x, prior=prior, diag=False, **kwargs)
        num_batch = len(latent_dist.batch_shape)
        latent_dim = num_batch + self.latent_dim

        if task_indices is None:
            num_dim = num_batch + len(latent_dist.event_shape)

            # Every data point will get an output for each task
            # Therefore, we will set up the lmc_coefficients shape for a matmul
            lmc_coefficients = self.lmc_coefficients.expand(*latent_dist.batch_shape, self.lmc_coefficients.size(-1))

            # Mean: ... x N x num_tasks
            latent_mean = latent_dist.mean.permute(*range(0, latent_dim), *range(latent_dim + 1, num_dim), latent_dim)
            mean = latent_mean @ lmc_coefficients.permute(
                *range(0, latent_dim), *range(latent_dim + 1, num_dim - 1), latent_dim, -1
            )

            # Covar: ... x (N x num_tasks) x (N x num_tasks)
            latent_covar = latent_dist.lazy_covariance_matrix
            lmc_factor = RootLinearOperator(lmc_coefficients.unsqueeze(-1))
            covar = KroneckerProductLinearOperator(latent_covar, lmc_factor).sum(latent_dim)
            # Add a bit of jitter to make the covar PD
            covar = covar.add_jitter(self.jitter_val)

            # Done!
            if isinstance(latent_dist, MultivariateNormal):
                function_dist = MultitaskMultivariateNormal(mean, covar)
            elif isinstance(latent_dist, LegacyMultivariateQExponential):
                function_dist = LegacyMultitaskMultivariateQExponential(mean, covar, power=latent_dist.power)
            else:
                # consistent Q-EP: the latent functions share one mixing variable, so their linear combinations are
                # a (multitask) Q-EP with the same mixing law
                tilt_shape = None if prior else self._variational_tilt_shape()
                function_dist = MultitaskMultivariateQExponential(
                    mean, covar, **self._shared_mixing_kwargs(latent_dist, latent_dim, tilt_shape)
                )
                function_dist._share_mixing(latent_dist)  # (one quadrature of q(xi) per step)

        else:
            # Each data point will get a single output corresponding to a single task
            # Therefore, we will select the appropriate lmc coefficients for each task
            lmc_coefficients = _select_lmc_coefficients(self.lmc_coefficients, task_indices)

            # Mean: ... x N
            mean = (latent_dist.mean * lmc_coefficients).sum(latent_dim)

            # Covar: ... x N x N
            latent_covar = latent_dist.lazy_covariance_matrix
            lmc_factor = RootLinearOperator(lmc_coefficients.unsqueeze(-1))
            covar = (latent_covar * lmc_factor).sum(latent_dim)
            # Add a bit of jitter to make the covar PD
            covar = covar.add_jitter(self.jitter_val)

            # Done!
            if isinstance(latent_dist, MultivariateQExponential):
                tilt_shape = None if prior else self._variational_tilt_shape()
                mixing_kwargs = self._shared_mixing_kwargs(latent_dist, latent_dim, tilt_shape)
            else:
                mixing_kwargs = _prior_kwargs(latent_dist)
            function_dist = latent_dist.__class__(mean, covar, **mixing_kwargs)
            if isinstance(latent_dist, MultivariateQExponential):
                function_dist._share_mixing(latent_dist)

        return function_dist
