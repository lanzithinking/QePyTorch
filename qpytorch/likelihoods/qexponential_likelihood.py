#!/usr/bin/env python3

r"""
Likelihoods for the consistent Q-exponential process.

The noise follows the *shared-mixing model* of the consistent Q-EP: the latent function and the noise are
Gaussian given one mixing variable :math:`\xi\sim F_q`,

.. math::
    f \mid \xi \sim \mathcal{GP}(\mu, \mathcal C/\xi), \qquad
    \boldsymbol\epsilon \mid \xi \sim \mathcal N(\mathbf 0, \boldsymbol\Sigma/\xi),

so that :math:`\boldsymbol\epsilon` is marginally a consistent q-exponential vector and the observations
:math:`\mathbf y=f(\mathbf x)+\boldsymbol\epsilon` follow exactly :math:`\textrm{q-ED}(\boldsymbol\mu,\mathbf C
+\boldsymbol\Sigma)` (with the tilt of the latent function, if any). The likelihoods of the legacy Q-EP
(Li et al., 2023) are in :mod:`qpytorch.legacy.likelihoods`.
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from typing import Any, Optional, Tuple, Union

import torch
from linear_operator.operators import LinearOperator, ZeroLinearOperator
from torch import Tensor
from torch.distributions import Distribution

from .. import settings
from ..constraints import Interval
from ..distributions import MultivariateQExponential, QExponential, QExponentialMixing
from ..distributions.qexponential_mixing import _as_power, _is_two, log_M
from ..priors import Prior
from ..utils.quadrature import GaussHermiteQuadrature1D
from ..utils.warnings import QEPInputWarning
from .likelihood import Likelihood
from .noise_models import FixedNoise, HomoskedasticNoise, Noise


def _mixing_kwargs(function_dist: Any, power: Any) -> dict:
    r"""
    The mixing law shared by the latent function and the noise: that of `function_dist` if it is a
    (consistent) :class:`~qpytorch.distributions.MultivariateQExponential`, otherwise the untilted
    :math:`F_q` with the likelihood's `power`.
    """
    if isinstance(function_dist, MultivariateQExponential):
        return function_dist.mixing_kwargs
    return {"power": power}


def _shared_mixing_log_density(
    observations: Tensor,
    mean: Tensor,
    variance: Tensor,
    mixing_kwargs: dict,
    num_shared_dims: int = 0,
    missing: Optional[Tensor] = None,
) -> Tensor:
    r"""
    Log density of coordinates that are independent :math:`\mathcal N(m_i, v_i/\xi)` given a mixing variable
    :math:`\xi\sim F_q^{(\nu,\rho)}`. The trailing `num_shared_dims` dimensions share one mixing variable (and are
    summed out); every other coordinate has its own. For a block of :math:`d` coordinates with
    :math:`r=\sum_i (y_i-m_i)^2/v_i` the log density is

    .. math::
        -\frac12\sum_i\log(2\pi v_i)+\log M_{\nu+d}(\rho+r)-\log M_\nu(\rho).

    Missing coordinates (`missing`, same shape as `observations`) are left out of the blocks.
    """
    variance = variance.clamp_min(1e-8)
    z2 = (observations - mean).square() / variance
    log_terms = variance.log() + math.log(2 * math.pi)
    count = torch.ones_like(z2)
    if missing is not None:
        z2, log_terms, count = (x.masked_fill(missing, 0.0) for x in (z2, log_terms, count))
    if num_shared_dims > 0:
        dims = list(range(-1, -num_shared_dims - 1, -1))
        z2, log_terms, count = z2.sum(dims), log_terms.sum(dims), count.sum(dims)
    res = -0.5 * log_terms
    power = _as_power(mixing_kwargs["power"])
    if _is_two(power):
        return res - 0.5 * z2
    nu = torch.as_tensor(mixing_kwargs.get("nu", 0.0), dtype=res.dtype, device=res.device)
    rho = torch.as_tensor(mixing_kwargs.get("rho", 0.0), dtype=res.dtype, device=res.device)
    if nu.dim() > 0:  # batch-shaped tilt: add the data dimension
        nu, rho = nu.unsqueeze(-1), rho.unsqueeze(-1)
    log_ratio = log_M(power, nu + count, rho + z2) - log_M(power, nu, rho)
    return res + log_ratio.to(res.dtype)


def _row_blocks(covar: Any, num_data: int, num_tasks: int, interleaved: bool = True) -> Tensor:
    r"""
    The `num_tasks x num_tasks` blocks of a multitask covariance (`... x nt x nt`, interleaved or task-major event) that
    belong to the rows (data points) of the event: a tensor of shape `... x n x t x t`.
    """
    device = covar.device
    if interleaved:
        idx = torch.arange(num_data * num_tasks, device=device).view(num_data, num_tasks)
    else:
        idx = torch.arange(num_data * num_tasks, device=device).view(num_tasks, num_data).t()
    blocks = covar[..., idx.unsqueeze(-1), idx.unsqueeze(-2)]
    return blocks.to_dense() if isinstance(blocks, LinearOperator) else blocks


def _masked_blocks(matrix: Tensor, observed: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
    r"""
    Rows of `t x t` blocks restricted to their observed tasks (`observed`, `... x n x t`): the missing rows and columns
    are replaced by those of the identity, so that solves and log determinants are those of the observed sub-blocks.
    Returns the blocks and the number of observed tasks of each row.
    """
    t = matrix.shape[-1]
    if observed is None:
        count = torch.full(matrix.shape[:-2], float(t), dtype=matrix.dtype, device=matrix.device)
        return matrix, count
    o = observed.to(matrix.dtype)
    matrix = matrix * o.unsqueeze(-1) * o.unsqueeze(-2) + torch.diag_embed(1.0 - o)
    return matrix, o.sum(-1)


def _row_observed(target: Tensor, event_shape: torch.Size, nan_policy: str) -> Optional[Tensor]:
    """The observed entries of a multitask target (`... x n x t`) under the observation NaN policy (or None)."""
    if nan_policy == "mask":
        return settings.observation_nan_policy._get_observed(target, event_shape).expand(target.shape)
    if nan_policy == "fill":
        return ~torch.isnan(target)
    return None


class _QExponentialLikelihoodBase(Likelihood):
    r"""
    Base class for Q-Exponential likelihoods of the consistent Q-EP, supporting general heteroskedastic noise
    models. The noise shares the mixing variable :math:`\xi` of the latent function (shared-mixing model), so
    that the marginal :math:`p(\mathbf y)` is exactly a consistent q-exponential distribution.

    :param noise_covar: The noise model.
    :param kwargs: `power` (default: 2.0) is the power :math:`q\in(0,2]` of the mixing law used when the input
        carries no mixing law of its own (e.g. in :meth:`forward`); a
        :class:`~qpytorch.distributions.MultivariateQExponential` input brings its own mixing law (power and tilt),
        which the noise shares. `miu` (default: False) is kept for backward compatibility: the consistent
        multitask likelihoods always share the mixing variable across tasks, so it has no effect.
    """

    has_analytic_marginal = True

    def __init__(self, noise_covar: Union[Noise, FixedNoise], **kwargs: Any) -> None:
        super().__init__()
        param_transform = kwargs.get("param_transform")
        if param_transform is not None:
            warnings.warn(
                "The 'param_transform' argument is now deprecated. If you want to use a different "
                "transformaton, specify a different 'noise_constraint' instead.",
                DeprecationWarning,
            )

        self.noise_covar = noise_covar
        self.power = kwargs.pop("power", torch.tensor(2.0))
        self.miu = kwargs.pop("miu", False)  # marginally identical but uncorrelated

    def _shaped_noise_covar(self, base_shape: torch.Size, *params: Any, **kwargs: Any) -> Tensor | LinearOperator:
        return self.noise_covar(*params, shape=base_shape, **kwargs)

    def _input_mixing(self, input: Any) -> QExponentialMixing:
        if isinstance(input, MultivariateQExponential):
            return input.mixing
        return QExponentialMixing(self.power)

    def expected_log_prob(self, target: Tensor, input: MultivariateQExponential, *params: Any, **kwargs: Any) -> Tensor:
        r"""
        The expected log-likelihood under the augmented variational family
        :math:`q(\mathbf f,\xi)=q(\xi)\,\mathcal N(\mathbf m,\mathbf S/\xi)` of the input (shared-mixing model):

        .. math::
            \sum_i \mathbb E_q\big[\log\mathcal N(y_i; f_i, \sigma_i^2/\xi)\big]
            = \sum_i -\frac12\log(2\pi\sigma_i^2) + \frac12\mathbb E_q[\log\xi]
            - \frac{\mathbb E_q[\xi](y_i-m_i)^2 + S_{ii}}{2\sigma_i^2}.

        This is exact (no Jensen step). It needs :math:`\mathbb E_q[\xi]<\infty`, which holds for every tilted
        mixing law (:math:`\rho>0`) and for the untilted :math:`F_q` with :math:`q>1`.

        If the input carries no mixing variable (e.g. a :class:`~gpytorch.distributions.MultivariateNormal`), the
        noise terms are independent univariate q-exponential variables (:meth:`forward`) and the expectation is
        computed by Gauss-Hermite quadrature (Monte Carlo for multitask inputs).
        """
        if not isinstance(input, MultivariateQExponential) and not _is_two(_as_power(self.power)):
            if len(input.event_shape) == 1 and settings.observation_nan_policy.value() == "ignore":
                quadrature = getattr(self, "quadrature", None) or GaussHermiteQuadrature1D()
                res = quadrature(lambda f: self.forward(f, *params, **kwargs).log_prob(target), input)
            else:
                res = Likelihood.expected_log_prob(self, target, input, *params, **kwargs)
                if len(input.event_shape) > 1 and res.dim() >= len(input.event_shape):
                    res = res.sum(list(range(-1, -len(input.event_shape), -1)))
            if "reduction" in kwargs:
                res = getattr(res, kwargs.pop("reduction"))()
            return res
        noise = self._shaped_noise_covar(input.mean.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        # Potentially reshape the noise to deal with the multitask case
        noise = noise.view(*noise.shape[:-1], *input.event_shape)
        mean, variance = input.mean, input.variance
        num_event_dim = len(input.event_shape)

        # Handle NaN values if enabled
        nan_policy = settings.observation_nan_policy.value()
        if nan_policy == "mask":
            observed = settings.observation_nan_policy._get_observed(target, input.event_shape)
            mean, variance = mean[..., observed], variance[..., observed]
            noise = noise[..., observed]
            target = target[..., observed]
            num_event_dim = 1
        elif nan_policy == "fill":
            missing = torch.isnan(target)
            target = settings.observation_nan_policy._fill_tensor(target)

        mixing = self._input_mixing(input)
        e_xi, e_log_xi = mixing.mean, mixing.mean_log
        if not torch.isfinite(e_xi).all():
            warnings.warn(
                "E[xi] is infinite for the untilted mixing law with power <= 1, so the expected log-likelihood is "
                "-inf. Use a variational distribution with a tilted mixing law (rho > 0).",
                QEPInputWarning,
            )
        trailing = (1,) * num_event_dim
        e_xi = e_xi.to(mean.dtype).reshape(*e_xi.shape, *trailing)
        e_log_xi = e_log_xi.to(mean.dtype).reshape(*e_log_xi.shape, *trailing)

        resid2 = (target - mean).square()
        if nan_policy == "fill":
            resid2 = resid2.masked_fill(missing, 0.0)
        # no 0 * inf for E[xi] = inf, neither in the value nor in the gradient
        zero = resid2 == 0
        fit = torch.where(zero, torch.zeros_like(resid2), torch.where(zero, torch.ones_like(e_xi), e_xi) * resid2)
        res = noise.log() + math.log(2 * math.pi) - e_log_xi + (fit + variance) / noise
        res = res.mul(-0.5)

        if nan_policy == "fill":
            res = res.masked_fill(missing, 0.0)

        # Do appropriate summation for multitask QExponential likelihoods
        if num_event_dim > 1:
            res = res.sum(list(range(-1, -num_event_dim, -1)))

        if "reduction" in kwargs:
            res = getattr(res, kwargs.pop("reduction"))()

        return res

    def forward(self, function_samples: Tensor, *params: Any, **kwargs: Any) -> QExponential:
        r"""
        The law of each observation given the latent function, :math:`y_i\mid f_i\sim\textrm{q-ED}(f_i,\sigma_i^2)`
        (each noise term is marginally a univariate consistent q-exponential variable with the likelihood's power).
        """
        noise = self._shaped_noise_covar(function_samples.shape, *params, **kwargs).diagonal(dim1=-1, dim2=-2)
        return QExponential(function_samples, noise.sqrt(), self.power)

    def log_marginal(
        self, observations: Tensor, function_dist: MultivariateQExponential, *params: Any, **kwargs: Any
    ) -> Tensor:
        r"""
        The log marginal density :math:`\log p(y_i)` of each observation (of each row of tasks in the multitask
        case, which share the mixing variable), ignoring the correlations between observations. Under the
        shared-mixing model the marginal of each observation is a (tilted) univariate consistent q-exponential
        distribution.
        """
        marginal = self.marginal(function_dist, *params, **kwargs)
        if len(marginal.event_shape) == 2:
            return self._multitask_log_marginal(observations, marginal)
        mean, variance = marginal.mean, marginal.variance
        num_event_dim = len(marginal.event_shape)
        missing = None

        # Handle NaN values if enabled
        nan_policy = settings.observation_nan_policy.value()
        if nan_policy == "mask":
            observed = settings.observation_nan_policy._get_observed(observations, marginal.event_shape)
            mean, variance = mean[..., observed], variance[..., observed]
            observations = observations[..., observed]
            num_event_dim = 1
        elif nan_policy == "fill":
            missing = torch.isnan(observations)
            observations = settings.observation_nan_policy._fill_tensor(observations)

        return _shared_mixing_log_density(
            observations, mean, variance, _mixing_kwargs(marginal, self.power), num_event_dim - 1, missing
        )

    def _multitask_log_marginal(self, observations: Tensor, marginal: MultivariateQExponential) -> Tensor:
        r"""
        Log density of each row of tasks (`... x n`) under the marginal, with the full `t x t` covariance block of the
        row (latent cross-task covariance and noise) and one mixing variable per row:
        :math:`-\frac12\log|2\pi\mathbf V_i|+\log M_{\nu+t_i}(\rho+r_i)-\log M_\nu(\rho)` with
        :math:`r_i=(\mathbf y_i-\mathbf m_i)^\top\mathbf V_i^{-1}(\mathbf y_i-\mathbf m_i)` over the :math:`t_i`
        observed tasks of the row.
        """
        num_data, num_tasks = marginal.event_shape
        observed = _row_observed(observations, marginal.event_shape, settings.observation_nan_policy.value())
        blocks = _row_blocks(
            marginal.lazy_covariance_matrix, num_data, num_tasks, getattr(marginal, "_interleaved", True)
        )
        blocks, count = _masked_blocks(blocks, observed)
        resid = observations - marginal.mean
        if observed is not None:
            resid = torch.where(observed, resid, torch.zeros_like(resid))
        chol = torch.linalg.cholesky(blocks)
        sol = torch.cholesky_solve(resid.unsqueeze(-1), chol).squeeze(-1)
        r = (resid * sol).sum(-1)
        logdet = 2.0 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
        res = -0.5 * (logdet + count * math.log(2 * math.pi))
        mixing_kwargs = _mixing_kwargs(marginal, self.power)
        power = _as_power(mixing_kwargs["power"])
        if _is_two(power):
            return res - 0.5 * r
        nu = torch.as_tensor(mixing_kwargs.get("nu", 0.0), dtype=res.dtype, device=res.device)
        rho = torch.as_tensor(mixing_kwargs.get("rho", 0.0), dtype=res.dtype, device=res.device)
        if nu.dim() > 0:
            nu, rho = nu.unsqueeze(-1), rho.unsqueeze(-1)
        return res + (log_M(power, nu + count, rho + r) - log_M(power, nu, rho)).to(res.dtype)

    def marginal(self, function_dist: MultivariateQExponential, *params: Any, **kwargs: Any) -> MultivariateQExponential:
        mean, covar = function_dist.mean, function_dist.lazy_covariance_matrix
        noise_covar = self._shaped_noise_covar(mean.shape, *params, **kwargs)
        full_covar = covar + noise_covar
        dist_class = (
            function_dist.__class__ if isinstance(function_dist, MultivariateQExponential) else MultivariateQExponential
        )
        return dist_class(mean, full_covar, **_mixing_kwargs(function_dist, self.power))


class QExponentialLikelihood(_QExponentialLikelihoodBase):
    r"""
    The standard likelihood for regression with the consistent Q-EP.
    Assumes a standard homoskedastic noise model that shares the mixing variable :math:`\xi` of the latent function:

    .. math::
        y = f + \epsilon, \quad \epsilon \mid \xi \sim \mathcal N (0, \sigma^2/\xi), \quad
        \text{so that marginally } \epsilon \sim \textrm{q-ED} (0, \sigma^2),

    where :math:`\sigma^2` is a noise parameter.

    .. note::
        This likelihood can be used for exact or approximate inference.

    .. note::
        QExponentialLikelihood has an analytic marginal distribution: if :math:`\mathbf f\sim\textrm{q-ED}
        (\boldsymbol\mu,\mathbf C;\nu,\rho)` then :math:`\mathbf y\sim\textrm{q-ED}(\boldsymbol\mu,\mathbf C+\sigma^2
        \mathbf I;\nu,\rho)` exactly. The legacy version is
        :class:`qpytorch.legacy.likelihoods.QExponentialLikelihood`.

    :param noise_prior: Prior for noise parameter :math:`\sigma^2`.
    :param noise_constraint: Constraint for noise parameter :math:`\sigma^2`.
    :param batch_shape: The batch shape of the learned noise parameter (default: []).
    :param kwargs: power (default: 2.0), miu (default: False).

    :ivar torch.Tensor noise: :math:`\sigma^2` parameter (noise)
    """

    def __init__(
        self,
        noise_prior: Prior | None = None,
        noise_constraint: Interval | None = None,
        batch_shape: torch.Size = torch.Size(),
        **kwargs: Any,
    ) -> None:
        noise_covar = HomoskedasticNoise(
            noise_prior=noise_prior, noise_constraint=noise_constraint, batch_shape=batch_shape
        )
        super().__init__(noise_covar=noise_covar, **kwargs)

    @property
    def noise(self) -> Tensor:
        return self.noise_covar.noise

    @noise.setter
    def noise(self, value: Tensor) -> None:
        self.noise_covar.initialize(noise=value)

    @property
    def raw_noise(self) -> Tensor:
        return self.noise_covar.raw_noise

    @raw_noise.setter
    def raw_noise(self, value: Tensor) -> None:
        self.noise_covar.initialize(raw_noise=value)

    def marginal(self, function_dist: MultivariateQExponential, *args: Any, **kwargs: Any) -> MultivariateQExponential:
        r"""
        :return: Analytic marginal :math:`p(\mathbf y)`.
        """
        return super().marginal(function_dist, *args, **kwargs)


class QExponentialLikelihoodWithMissingObs(QExponentialLikelihood):
    r"""
    The standard likelihood for regression with support for missing values.
    Assumes a standard homoskedastic noise model:

    .. math::
        p(y \mid f) = f + \epsilon, \quad \epsilon \sim \textrm{q-ED} (0, \sigma^2)

    where :math:`\sigma^2` is a noise parameter. Values of y that are nan do
    not impact the likelihood calculation.

    .. note::
        This likelihood can be used for exact or approximate inference.

    .. warning::
        This likelihood is deprecated in favor of :class:`gpytorch.settings.observation_nan_policy`.

    :param noise_prior: Prior for noise parameter :math:`\sigma^2`.
    :type noise_prior: ~gpytorch.priors.Prior, optional
    :param noise_constraint: Constraint for noise parameter :math:`\sigma^2`.
    :type noise_constraint: ~gpytorch.constraints.Interval, optional
    :param batch_shape: The batch shape of the learned noise parameter (default: []).
    :type batch_shape: torch.Size, optional
    :var torch.Tensor noise: :math:`\sigma^2` parameter (noise)

    .. note::
        QExponentialLikelihoodWithMissingObs has an analytic marginal distribution.
    """

    MISSING_VALUE_FILL: float = -999.0

    def __init__(self, **kwargs: Any) -> None:
        warnings.warn(
            "QExponentialLikelihoodWithMissingObs is replaced by qpytorch.settings.observation_nan_policy('fill').",
            DeprecationWarning,
        )
        super().__init__(**kwargs)

    def _get_masked_obs(self, x: Tensor) -> tuple[Tensor, Tensor]:
        missing_idx = x.isnan()
        x_masked = x.masked_fill(missing_idx, self.MISSING_VALUE_FILL)
        return missing_idx, x_masked

    def expected_log_prob(self, target: Tensor, input: MultivariateQExponential, *params: Any, **kwargs: Any) -> Tensor:
        missing_idx, target = self._get_masked_obs(target)
        res = super().expected_log_prob(target, input, *params, **kwargs)
        return res * ~missing_idx

    def log_marginal(
        self, observations: Tensor, function_dist: MultivariateQExponential, *params: Any, **kwargs: Any
    ) -> Tensor:
        missing_idx, observations = self._get_masked_obs(observations)
        res = super().log_marginal(observations, function_dist, *params, **kwargs)
        return res * ~missing_idx

    def marginal(self, function_dist: MultivariateQExponential, *args: Any, **kwargs: Any) -> MultivariateQExponential:
        r"""
        :return: Analytic marginal :math:`p(\mathbf y)`.
        """
        return super().marginal(function_dist, *args, **kwargs)


class FixedNoiseQExponentialLikelihood(_QExponentialLikelihoodBase):
    r"""
    A Likelihood that assumes fixed heteroscedastic noise. This is useful when you have fixed, known observation
    noise for each training example.

    Note that this likelihood takes an additional argument when you call it, `noise`, that adds a specified amount
    of noise to the passed MultivariateQExponential. This allows for adding known observational noise to test data.

    .. note::
        This likelihood can be used for exact or approximate inference.

    :param noise: Known observation noise (variance) for each training example.
    :type noise: torch.Tensor (... x N)
    :param learn_additional_noise: Set to true if you additionally want to
        learn added diagonal noise, similar to QExponentialLikelihood.
    :type learn_additional_noise: bool, optional
    :param batch_shape: The batch shape of the learned noise parameter (default
        []) if :obj:`learn_additional_noise=True`.
    :type batch_shape: torch.Size, optional

    :var torch.Tensor noise: :math:`\sigma^2` parameter (noise)

    .. note::
        FixedNoiseQExponentialLikelihood has an analytic marginal distribution.

    Example:
        >>> train_x = torch.randn(55, 2)
        >>> noises = torch.ones(55) * 0.01
        >>> likelihood = FixedNoiseQExponentialLikelihood(noise=noises, learn_additional_noise=True)
        >>> pred_y = likelihood(qep_model(train_x))
        >>>
        >>> test_x = torch.randn(21, 2)
        >>> test_noises = torch.ones(21) * 0.02
        >>> pred_y = likelihood(qep_model(test_x), noise=test_noises)
    """

    def __init__(
        self,
        noise: Tensor,
        learn_additional_noise: bool | None = False,
        batch_shape: torch.Size | None = torch.Size(),
        **kwargs: Any,
    ) -> None:
        super().__init__(noise_covar=FixedNoise(noise=noise), **kwargs)

        self.second_noise_covar: HomoskedasticNoise | None = None
        if learn_additional_noise:
            noise_prior = kwargs.get("noise_prior", None)
            noise_constraint = kwargs.get("noise_constraint", None)
            self.second_noise_covar = HomoskedasticNoise(
                noise_prior=noise_prior, noise_constraint=noise_constraint, batch_shape=batch_shape
            )

    @property
    def noise(self) -> Tensor:
        return self.noise_covar.noise + self.second_noise

    @noise.setter
    def noise(self, value: Tensor) -> None:
        self.noise_covar.initialize(noise=value)

    @property
    def second_noise(self) -> float | Tensor:
        if self.second_noise_covar is None:
            return 0.0
        else:
            return self.second_noise_covar.noise

    @second_noise.setter
    def second_noise(self, value: Tensor) -> None:
        if self.second_noise_covar is None:
            raise RuntimeError(
                "Attempting to set secondary learned noise for FixedNoiseQExponentialLikelihood, "
                "but learn_additional_noise must have been False!"
            )
        self.second_noise_covar.initialize(noise=value)

    def get_fantasy_likelihood(self, **kwargs: Any) -> "FixedNoiseQExponentialLikelihood":
        if "noise" not in kwargs:
            raise RuntimeError("FixedNoiseQExponentialLikelihood.fantasize requires a `noise` kwarg")
        old_noise_covar = self.noise_covar
        self.noise_covar = None  # pyre-fixme[8]
        fantasy_liklihood = deepcopy(self)
        self.noise_covar = old_noise_covar

        old_noise = old_noise_covar.noise
        new_noise = kwargs.get("noise")
        if old_noise.dim() != new_noise.dim():
            old_noise = old_noise.expand(*new_noise.shape[:-1], old_noise.shape[-1])
        fantasy_liklihood.noise_covar = FixedNoise(noise=torch.cat([old_noise, new_noise], -1))
        return fantasy_liklihood

    def _shaped_noise_covar(self, base_shape: torch.Size, *params: Any, **kwargs: Any) -> Tensor | LinearOperator:
        if len(params) > 0:
            # we can infer the shape from the params
            shape = None
        else:
            # here shape[:-1] is the batch shape requested, and shape[-1] is `n`, the number of points
            shape = base_shape

        res = self.noise_covar(*params, shape=shape, **kwargs)

        if self.second_noise_covar is not None:
            res = res + self.second_noise_covar(*params, shape=shape, **kwargs)
        elif isinstance(res, ZeroLinearOperator):
            warnings.warn(
                "You have passed data through a FixedNoiseQExponentialLikelihood that did not match the size "
                "of the fixed noise, *and* you did not specify noise. This is treated as a no-op.",
                QEPInputWarning,
            )

        return res

    def marginal(self, function_dist: MultivariateQExponential, *args: Any, **kwargs: Any) -> MultivariateQExponential:
        r"""
        :return: Analytic marginal :math:`p(\mathbf y)`.
        """
        return super().marginal(function_dist, *args, **kwargs)


class QExponentialDirichletClassificationLikelihood(FixedNoiseQExponentialLikelihood):
    r"""
    A classification likelihood that treats the labels as regression targets with fixed heteroscedastic noise.
    From Milios et al, NeurIPS, 2018 [https://arxiv.org/abs/1805.10915].

    .. note::
        This likelihood can be used for exact or approximate inference.

    :param targets: (... x N) Classification labels.
    :param alpha_epsilon: Tuning parameter for the scaling of the likeihood targets. We'd suggest 0.01 or setting
        via cross-validation.
    :param learn_additional_noise: Set to true if you additionally want to
        learn added diagonal noise, similar to QExponentialLikelihood.
    :param batch_shape: The batch shape of the learned noise parameter (default
        []) if :obj:`learn_additional_noise=True`.

    :ivar torch.Tensor noise: :math:`\sigma^2` parameter (noise)

    .. note::
        DirichletClassificationLikelihood has an analytic marginal distribution.

    Example:
        >>> train_x = torch.randn(55, 1)
        >>> labels = torch.round(train_x).long()
        >>> likelihood = DirichletClassificationLikelihood(targets=labels, learn_additional_noise=True)
        >>> pred_y = likelihood(qep_model(train_x))
        >>>
        >>> test_x = torch.randn(21, 1)
        >>> test_labels = torch.round(test_x).long()
        >>> pred_y = likelihood(qep_model(test_x), targets=labels)
    """

    def _prepare_targets(
        self, targets: Tensor, num_classes: Optional = None, alpha_epsilon: float = 0.01, dtype: torch.dtype = torch.float
    ) -> Tuple[Tensor, Tensor, int]:
        if num_classes is None: num_classes = int(targets.max() + 1)
        # set alpha = \alpha_\epsilon
        alpha = alpha_epsilon * torch.ones(targets.shape[-1], num_classes, device=targets.device, dtype=dtype)

        # alpha[class_labels] = 1 + \alpha_\epsilon
        alpha[torch.arange(len(targets)), targets] = alpha[torch.arange(len(targets)), targets] + 1.0

        # sigma^2 = log(1 / alpha + 1)
        sigma2_i = torch.log(alpha.reciprocal() + 1.0)

        # y = log(alpha) - 0.5 * sigma^2
        transformed_targets = alpha.log() - 0.5 * sigma2_i

        return sigma2_i.transpose(-2, -1).type(dtype), transformed_targets.type(dtype), num_classes

    def __init__(
        self,
        targets: Tensor,
        alpha_epsilon: float = 0.01,
        learn_additional_noise: bool | None = False,
        batch_shape: torch.Size = torch.Size(),
        dtype: torch.dtype = torch.float,
        **kwargs: Any,
    ) -> None:
        sigma2_labels, transformed_targets, num_classes = self._prepare_targets(
            targets, alpha_epsilon=alpha_epsilon, dtype=dtype
        )
        super().__init__(
            noise=sigma2_labels,
            learn_additional_noise=learn_additional_noise,
            batch_shape=torch.Size((num_classes,)),
            **kwargs,
        )
        self.transformed_targets: Tensor = transformed_targets.transpose(-2, -1)
        self.num_classes: int = num_classes
        self.targets: Tensor = targets
        self.alpha_epsilon: float = alpha_epsilon

    def get_fantasy_likelihood(self, **kwargs: Any) -> QExponentialDirichletClassificationLikelihood:
        # we assume that the number of classes does not change.

        if "targets" not in kwargs:
            raise RuntimeError("FixedNoiseQExponentialLikelihood.fantasize requires a `targets` kwarg")

        old_noise_covar = self.noise_covar
        self.noise_covar = None  # pyre-fixme[8]
        fantasy_liklihood = deepcopy(self)
        self.noise_covar = old_noise_covar

        old_noise = old_noise_covar.noise
        new_targets = kwargs.get("targets")
        new_noise, new_transformed_targets, _ = fantasy_liklihood._prepare_targets(
            new_targets, num_classes=self.num_classes, alpha_epsilon=self.alpha_epsilon, dtype=old_noise.dtype
        )
        fantasy_liklihood.targets = torch.cat([fantasy_liklihood.targets, new_targets], -1)
        fantasy_liklihood.transformed_targets = torch.cat(
            [fantasy_liklihood.transformed_targets, new_transformed_targets.transpose(-2, -1)], -1
        )

        if old_noise.dim() != new_noise.dim():
            old_noise = old_noise.expand(*new_noise.shape[:-1], old_noise.shape[-1])

        fantasy_liklihood.noise_covar = FixedNoise(noise=torch.cat([old_noise, new_noise], -1))
        return fantasy_liklihood

    def marginal(self, function_dist: MultivariateQExponential, *args: Any, **kwargs: Any) -> MultivariateQExponential:
        r"""
        :return: Analytic marginal :math:`p(\mathbf y)`.
        """
        return super().marginal(function_dist, *args, **kwargs)

    def __call__(self, input: Union[Tensor, MultivariateQExponential], *args: Any, **kwargs: Any) -> Distribution:
        if "targets" in kwargs:
            targets = kwargs.pop("targets")
            dtype = self.transformed_targets.dtype
            new_noise, _, _ = self._prepare_targets(targets, dtype=dtype)
            kwargs["noise"] = new_noise
        return super().__call__(input, *args, **kwargs)
