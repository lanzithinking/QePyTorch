#!/usr/bin/env python3

from __future__ import annotations

import functools
from abc import ABC, abstractproperty
from copy import deepcopy
from typing import Optional, Tuple, Union

import torch
from linear_operator.operators import LinearOperator
from torch import Tensor

from .. import settings
from ..distributions import (
    Delta,
    Distribution,
    MultitaskMultivariateQExponential,
    MultivariateNormal,
    MultivariateQExponential,
    QExponentialMixing,
)
from ..legacy.distributions import (
    MultitaskMultivariateQExponential as LegacyMultitaskMultivariateQExponential,
    MultivariateQExponential as LegacyMultivariateQExponential,
)
from ..kernels import Kernel
from ..likelihoods import GaussianLikelihood, QExponentialLikelihood
from ..legacy.likelihoods import _QExponentialLikelihoodBase as _LegacyQExponentialLikelihoodBase
from ..means import Mean
from ..models import ApproximateGP, ApproximateQEP, ExactGP, ExactQEP
from ..lazy import LazyEvaluatedKernelTensor
from ..models.exact_prediction_strategies import _prior_kwargs, DefaultPredictionStrategy
from ..module import Module
from gpytorch.utils.errors import CachingError
from gpytorch.utils.memoize import cached, clear_cache_hook, get_from_cache
from . import _VariationalDistribution


class _BaseExactGP(ExactGP):
    def __init__(
        self,
        train_inputs: Tensor | tuple[Tensor, ...] | None,
        train_targets: Tensor | None,
        likelihood: GaussianLikelihood,
        mean_module: Mean,
        covar_module: Kernel,
    ):
        super().__init__(train_inputs, train_targets, likelihood)
        self.mean_module = mean_module
        self.covar_module = covar_module

    def forward(self, x: Tensor, **kwargs) -> MultivariateNormal:
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return MultivariateNormal(mean, covar)


class _BaseExactQEP(ExactQEP):
    def __init__(
        self,
        train_inputs: Optional[Union[Tensor, Tuple[Tensor, ...]]],
        train_targets: Optional[Tensor],
        likelihood: QExponentialLikelihood,
        mean_module: Mean,
        covar_module: Kernel,
    ):
        super().__init__(train_inputs, train_targets, likelihood)
        self.mean_module = mean_module
        self.covar_module = covar_module

    def forward(self, x: Tensor, **kwargs) -> MultivariateQExponential:
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        if isinstance(self.likelihood, _LegacyQExponentialLikelihoodBase):
            return LegacyMultivariateQExponential(mean, covar, power=self.likelihood.power)
        return MultivariateQExponential(mean, covar, power=self.likelihood.power)


def _count_shared_mixing_once(
    kl: Tensor, q: Distribution, p: Distribution, tilt_shape: Optional[torch.Size] = None
) -> Tensor:
    r"""
    For a consistent Q-EP whose batch of latent functions shares mixing variables :math:`\xi` (a tilt of
    :math:`q(\xi)` that is broadcast over batch dimensions: one mixing variable for the whole batch, or e.g. one for
    each group of latent functions), :func:`torch.distributions.kl.kl_divergence` counts
    :math:`\mathrm{KL}(q(\xi)\Vert p(\xi))` once for every member of the batch. Spread one copy of it over the members
    that share a mixing variable instead, so that the sum over the batch is the KL divergence of the augmented
    variational family. `tilt_shape` is the shape of the tilt of :math:`q(\xi)` before it was broadcast to the batch
    shape (default: the shape of the tilt of `q`).
    """
    if not isinstance(p, MultivariateQExponential) or p.is_gaussian:
        return kl
    if isinstance(q, MultivariateQExponential):
        q_mixing = q.mixing
    else:  # e.g. a point mass carrying the variational mixing law (DeltaVariationalDistribution)
        q_mixing = getattr(q, "mixing", None)
        if q_mixing is None:
            return kl
    if q_mixing.is_degenerate or p.nu.dim() > 0 or kl.dim() == 0 or kl.numel() <= 1:
        return kl
    if q_mixing.nu.dim() == 0:  # one mixing variable for the whole batch
        n = kl.numel()
        kl_xi = torch.distributions.kl.kl_divergence(q_mixing, p.mixing).to(kl.dtype)
        return kl - kl_xi * (n - 1) / n
    shape = q_mixing.nu.shape if tilt_shape is None else torch.Size(tilt_shape)
    if len(shape) > kl.dim():
        return kl
    shape = torch.Size([1] * (kl.dim() - len(shape)) + list(shape))
    if any(s != 1 and s != k for s, k in zip(shape, kl.shape)):
        return kl
    shared_dims = [d for d in range(kl.dim()) if shape[d] == 1 and kl.shape[d] > 1]
    if not shared_dims:
        return kl
    n = 1
    nu, rho = q_mixing.nu.expand(kl.shape), q_mixing.rho.expand(kl.shape)
    for d in shared_dims:
        n *= kl.shape[d]
        nu, rho = nu.narrow(d, 0, 1), rho.narrow(d, 0, 1)
    kl_xi = torch.distributions.kl.kl_divergence(QExponentialMixing(q_mixing.power, nu=nu, rho=rho), p.mixing)
    return kl - kl_xi.to(kl.dtype) * (n - 1) / n


def _add_cache_hook(tsr: Tensor, pred_strat: DefaultPredictionStrategy) -> Tensor:
    if tsr.grad_fn is not None:
        wrapper = functools.partial(clear_cache_hook, pred_strat)
        functools.update_wrapper(wrapper, clear_cache_hook)
        tsr.grad_fn.register_hook(wrapper)
    return tsr


def _same_values(a: Tensor, b: Tensor) -> bool:
    """`a` holds the values of `b` (perhaps in another shape with as many entries, e.g. a scalar)."""
    return a.numel() == b.numel() and torch.equal(a, b.reshape(a.shape))


class _VariationalStrategy(Module, ABC):
    """
    Abstract base class for all Variational Strategies.
    """

    has_fantasy_strategy = False

    def __init__(
        self,
        model: Union[ApproximateGP, ApproximateQEP, "_VariationalStrategy"],
        inducing_points: Tensor,
        variational_distribution: _VariationalDistribution,
        learn_inducing_locations: bool = True,
        jitter_val: float | None = None,
    ):
        super().__init__()

        self._jitter_val = jitter_val

        # Model
        object.__setattr__(self, "model", model)

        # Inducing points
        inducing_points = inducing_points.clone()
        if inducing_points.dim() == 1:
            inducing_points = inducing_points.unsqueeze(-1)
        if learn_inducing_locations:
            self.register_parameter(name="inducing_points", parameter=torch.nn.Parameter(inducing_points))
        else:
            self.register_buffer("inducing_points", inducing_points)

        # Variational distribution
        self._variational_distribution = variational_distribution
        self.register_buffer("variational_params_initialized", torch.tensor(0))

        # For the consistent Q-EP, the variational distribution needs a learnable mixing law q(xi): give one to a
        # (consistent) variational distribution that was built without the power of the model
        power = getattr(model, "power", None)
        if (
            power is not None
            and isinstance(variational_distribution, _VariationalDistribution)
            and not variational_distribution._legacy
            and not hasattr(variational_distribution, "raw_variational_nu")
            and not hasattr(variational_distribution, "power")
        ):
            variational_distribution._register_qep({"power": power})

    def _clear_cache(self) -> None:
        clear_cache_hook(self)

    def _apply(self, fn, *args, **kwargs):
        # the tensors cached in evaluation mode (q(u), the prior, Cholesky factors) belong to the old device or dtype
        self._clear_cache()
        return super()._apply(fn, *args, **kwargs)

    def _expand_inputs(self, x: Tensor, inducing_points: Tensor) -> tuple[Tensor, Tensor]:
        """
        Pre-processing step in __call__ to make x the same batch_shape as the inducing points
        """
        batch_shape = torch.broadcast_shapes(inducing_points.shape[:-2], x.shape[:-2])
        inducing_points = inducing_points.expand(*batch_shape, *inducing_points.shape[-2:])
        x = x.expand(*batch_shape, *x.shape[-2:])
        return x, inducing_points

    @property
    def jitter_val(self) -> float:
        if self._jitter_val is None:
            return settings.variational_cholesky_jitter.value(dtype=self.inducing_points.dtype)
        return self._jitter_val

    @jitter_val.setter
    def jitter_val(self, jitter_val: float):
        self._jitter_val = jitter_val

    @abstractproperty
    @cached(name="prior_distribution_memo")
    def prior_distribution(self) -> Union[MultivariateNormal, MultivariateQExponential]:
        r"""
        The :func:`~qpytorch.variational.VariationalStrategy.prior_distribution` method determines how to compute the
        GP (QEP) prior distribution of the inducing points, e.g. :math:`p(u) \sim N(\mu(X_u), K(X_u, X_u))` or :math:`p(u) \sim QED(\mu(X_u), K(X_u, X_u))`. 
        Most commonly, this is done simply by calling the user defined GP (QEP) prior on the inducing point data directly.

        :rtype: :obj:`~gpytorch.distributions.MultivariateNormal` or :obj:`~qpytorch.distributions.MultivariateQExponential`
        :return: The distribution :math:`p( \mathbf u)`
        """
        raise NotImplementedError

    @property
    @cached(name="variational_distribution_memo")
    def variational_distribution(self) -> Distribution:
        return self._variational_distribution()

    @property
    def _legacy_qep(self) -> bool:
        """True if the variational distribution is one of the legacy Q-EP."""
        return getattr(self._variational_distribution, "_legacy", False)

    def _qep(
        self,
        mean: Tensor,
        covar: Union[Tensor, LinearOperator],
        tilted: bool = False,
        power=None,
        multitask: bool = False,
        **kwargs,
    ) -> Union[MultivariateQExponential, LegacyMultivariateQExponential]:
        r"""
        A Q-EP distribution with the power of the model (or `power`): a legacy one if the variational distribution
        is a legacy one; otherwise a consistent one, with the variational mixing law :math:`q(\xi)` if `tilted`
        (for :math:`q(\mathbf u)` and the predictive :math:`q(f)`) and the prior :math:`F_q` if not. With
        `multitask`, a multitask distribution (`kwargs` such as `interleaved` are passed on).
        """
        power = self.model.power if power is None else power
        if self._legacy_qep:
            cls = LegacyMultitaskMultivariateQExponential if multitask else LegacyMultivariateQExponential
            return cls(mean, covar, power=power, **kwargs)
        tilt = getattr(self._variational_distribution, "mixing_tilt", {}) if tilted else {}
        cls = MultitaskMultivariateQExponential if multitask else MultivariateQExponential
        if tilt and self.training:
            # q(u) of this call (in train mode, memoized afresh by every call, and used by the KL divergence): its tilt
            # and its mixing law, so that the quadrature of q(xi) is computed once for both
            try:
                variational = get_from_cache(self, "variational_distribution_memo")
            except CachingError:
                variational = None
            if (
                isinstance(variational, MultivariateQExponential)
                and variational.power is power
                and _same_values(variational.nu, tilt["nu"])
                and _same_values(variational.rho, tilt["rho"])
            ):
                res = cls(mean, covar, power=power, nu=variational.nu, rho=variational.rho, **kwargs)
                res._share_mixing(variational)
                return res
        return cls(mean, covar, power=power, **tilt, **kwargs)

    def forward(
        self,
        x: Tensor,
        inducing_points: Tensor,
        inducing_values: Tensor,
        variational_inducing_covar: LinearOperator | None = None,
        diag: bool = True,
        **kwargs,
    ) -> Union[MultivariateNormal, MultivariateQExponential]:
        r"""
        The :func:`~qpytorch.variational.VariationalStrategy.forward` method determines how to marginalize out the
        inducing point function values. Specifically, forward defines how to transform a variational distribution
        over the inducing point values, :math:`q(u)`, in to a variational distribution over the function values at
        specified locations x, :math:`q(f|x)`, by integrating :math:`\int p(f|x, u)q(u)du`

        :param x: Locations :math:`\mathbf X` to get the
            variational posterior of the function values at.
        :param inducing_points: Locations :math:`\mathbf Z` of the inducing points
        :param inducing_values: Samples of the inducing function values :math:`\mathbf u`
            (or the mean of the distribution :math:`q(\mathbf u)` if q is a Gaussian or Q-Exponential.
        :param variational_inducing_covar: If the distribution :math:`q(\mathbf u)` is
            Gaussian (Q-Exponential), then this variable is the covariance matrix of that Gaussian (Q-Exponential).
            Otherwise, it will be None.
        :param diag: If true and this module is in train mode, this method is allowed to skip the off-diagonal entries
            in the predictive covariance and only compute the predictive variance, whenever it's deemed more efficient
            by the underlying implementation. In that case, the off-diagonal entries in the covariance matrix of the
            returned :class:`~gpytorch.distributions.MultivariateNormal` could be arbitrary dummy values. If this
            argument is false, then this method computes the full covariance matrix even in train mode. This argument
            is ignored if this module is in eval mode, in which case the full covariance matrix is always computed.

        :rtype: :obj:`~gpytorch.distributions.MultivariateNormal` (`~qpytorch.distributions.MultivariateQExponential`)
        :return: The distribution :math:`q( \mathbf f(\mathbf X))`
        """
        raise NotImplementedError

    def kl_divergence(self) -> Tensor:
        r"""
        Compute the KL divergence between the variational inducing distribution :math:`q(\mathbf u)`
        and the prior inducing distribution :math:`p(\mathbf u)`.
        """
        with settings.max_preconditioner_size(0):
            variational_dist, prior_dist = self.variational_distribution, self.prior_distribution
            kl_divergence = torch.distributions.kl.kl_divergence(variational_dist, prior_dist)
        return _count_shared_mixing_once(kl_divergence, variational_dist, prior_dist, self._variational_tilt_shape())

    def _variational_tilt_shape(self) -> Optional[torch.Size]:
        r"""
        The shape of the tilt of the variational mixing law :math:`q(\xi)` (consistent Q-EP), before it is broadcast to
        the batch shape of the latent functions; `None` if :math:`q(\xi)` has no tilt.
        """
        vd = getattr(self, "_variational_distribution", None)
        if vd is None:  # e.g. an LMC strategy: the variational distribution of its base strategy
            vd = getattr(getattr(self, "base_variational_strategy", None), "_variational_distribution", None)
        tilt = getattr(vd, "mixing_tilt", {}) if vd is not None else {}
        if not tilt:
            return None
        return torch.broadcast_shapes(tilt["nu"].shape, tilt["rho"].shape)

    @cached(name="amortized_exact_")
    def amortized_exact_(
        self, mean_module: Optional[Module] = None, covar_module: Optional[Module] = None
    ) -> Union[ExactGP, ExactQEP]:
        mean_module = self.model.mean_module if mean_module is None else mean_module
        covar_module = self.model.covar_module if covar_module is None else covar_module

        with torch.no_grad():
            # from here on down, we refer to the inducing points as pseudo_inputs
            pseudo_target_covar, pseudo_target_mean = self.pseudo_points
            pseudo_inputs = self.inducing_points.detach()
            if pseudo_inputs.ndim < pseudo_target_mean.ndim:
                pseudo_inputs = pseudo_inputs.expand(*pseudo_target_mean.shape[:-2], *pseudo_inputs.shape)
            # TODO: add flag for conditioning into SGPR after building fantasy strategy for SGPR
            new_covar_module = deepcopy(covar_module)

            # update inducing mean if necessary
            pseudo_target_mean = pseudo_target_mean.squeeze() + mean_module(pseudo_inputs)

            if 'Gaussian' in self.model.likelihood.__class__.__name__:
                inducing_exact_model = _BaseExactGP(
                    pseudo_inputs,
                    pseudo_target_mean,
                    mean_module=deepcopy(mean_module),
                    covar_module=new_covar_module,
                    likelihood=deepcopy(self.model.likelihood),
                )
            elif 'QExponential' in self.model.likelihood.__class__.__name__:
                inducing_exact_model = _BaseExactQEP(
                    pseudo_inputs,
                    pseudo_target_mean,
                    mean_module=deepcopy(mean_module),
                    covar_module=new_covar_module,
                    likelihood=deepcopy(self.model.likelihood),
                )
            else:
                raise RuntimeError("Exact model can only handle Gaussian or Q-Exponential likelihoods")

            # now fantasize around this model: build its prediction strategy on the pseudo points directly (a general
            # strategy, whatever the kernel: the structured ones assume the likelihood's noise covariance), then
            # replace the covariance of the (pseudo) targets by the pseudo-point covariance: every solve of the
            # prediction strategy (mean, covariance, tilt; also of its fantasy strategies) uses it
            inducing_exact_model.eval()
            train_inputs = list(inducing_exact_model.train_inputs)
            train_prior_dist = inducing_exact_model.forward(*train_inputs)
            prior_covar = train_prior_dist.lazy_covariance_matrix
            if isinstance(prior_covar, LazyEvaluatedKernelTensor):
                prior_covar = prior_covar.evaluate_kernel()
            train_prior_dist = train_prior_dist.__class__(
                train_prior_dist.mean, prior_covar, **_prior_kwargs(train_prior_dist)
            )
            pred_strat = DefaultPredictionStrategy(
                train_inputs=train_inputs,
                train_prior_dist=train_prior_dist,
                train_labels=inducing_exact_model.train_targets,
                likelihood=inducing_exact_model.likelihood,
            )
            pred_strat.replace_train_covar(prior_covar + pseudo_target_covar)
            pred_strat._tilt_shift = self._pseudo_tilt_shift(pred_strat)

            inducing_exact_model.prediction_strategy = pred_strat
        return inducing_exact_model

    def pseudo_points(self) -> tuple[Tensor, Tensor]:
        raise NotImplementedError("Each variational strategy must implement its own pseudo points method")

    def _pseudo_tilt_shift(self, pred_strat):
        r"""
        Consistent Q-EP: given the mixing variable :math:`\xi`, the pseudo targets reproduce :math:`q(\mathbf u\mid\xi)
        =\mathcal N(\mathbf m,\mathbf S/\xi)`; the law of :math:`\xi` is the variational :math:`q(\xi)=F_q^{(\nu_q,
        \rho_q)}`, not the tilt :math:`(\nu_0+M,\rho_0+r)` that exact conditioning on :math:`M` pseudo targets would
        give. This is the shift of the posterior tilt that turns the latter into the former; after conditioning on
        :math:`N` new targets with residual :math:`r_{new}` the posterior tilt is :math:`(\nu_q+N,\rho_q+r_{new})`.
        `None` unless the model is a consistent Q-EP with a learned tilt.
        """
        tilt = getattr(self._variational_distribution, "mixing_tilt", {})
        prior = pred_strat.train_prior_dist
        if not tilt or not isinstance(prior, MultivariateQExponential) or prior.is_gaussian:
            return None
        lik = pred_strat.likelihood(prior, pred_strat.train_inputs)
        r, n = pred_strat._train_inv_quad(lik, settings.observation_nan_policy.value())
        base = lik.mixing_kwargs
        nu_q, rho_q = tilt["nu"].detach(), tilt["rho"].detach()
        return nu_q - base["nu"] - n, rho_q - base["rho"] - r.clamp_min(0.0)

    def get_fantasy_model(
        self,
        inputs: Tensor,
        targets: Tensor,
        mean_module: Module | None = None,
        covar_module: Module | None = None,
        **kwargs,
    ) -> Union[ExactGP, ExactQEP]:
        r"""
        Performs the online variational conditioning (OVC) strategy of Maddox et al, '21 to return
        an exact GP (QEP) model that incorporates the inputs and targets alongside the variational model's inducing
        points and targets.

        Currently, instead of directly updating the variational parameters (and inducing points), we instead
        return an ExactGP (ExactQEP) model rather than an updated variational GP (QEP) model. This is done primarily for
        numerical stability.

        Unlike the ExactGP's (ExactQEP's) call for get_fantasy_model, we enable options for mean_module and covar_module
        that allow specification of the mean / covariance. We expect that either the mean and covariance
        modules are attributes of the model itself called mean_module and covar_module respectively OR that you
        pass them into this method explicitly.

        :param inputs: (`b1 x ... x bk x m x d` or `f x b1 x ... x bk x m x d`) Locations of fantasy
            observations.
        :param targets: (`b1 x ... x bk x m` or `f x b1 x ... x bk x m`) Labels of fantasy observations.
        :param mean_module: torch module describing the mean function of the GP (QEP) model. Optional if
            `mean_module` is already an attribute of the variational GP (QEP).
        :param covar_module: torch module describing the covariance function of the GP (QEP) model. Optional
            if `covar_module` is already an attribute of the variational GP (QEP).
        :return: An `ExactGP` (`ExactQEP`) model with `k + m` training examples, where the `m` fantasy examples have been added
            and all test-time caches have been updated. We assume that there are `k` inducing points in this variational
            GP (QEP). Note that we return an `ExactGP` rather than a variational GP (QEP).

        Reference: "Conditioning Sparse Variational Gaussian Processes for Online Decision-Making,"
            Maddox, Stanton, Wilson, NeurIPS, '21
            https://papers.nips.cc/paper/2021/hash/325eaeac5bef34937cfdc1bd73034d17-Abstract.html
        """

        # currently, we only support fantasization for CholeskyVariationalDistribution and
        # whitened / unwhitened variational strategies
        if not self.has_fantasy_strategy:
            raise NotImplementedError(
                f"No fantasy model support for {self.__class__.__name__}. "
                "Only VariationalStrategy and UnwhitenedVariationalStrategy are currently supported."
            )
        else:
            from . import CholeskyVariationalDistribution  # Circular import otherwise

            if not isinstance(self._variational_distribution, CholeskyVariationalDistribution):
                raise NotImplementedError(
                    "Fantasy models are only support for variational models with CholeskyVariationalDistribution."
                )

        if not isinstance(self.model.likelihood, (GaussianLikelihood, QExponentialLikelihood)):
            raise NotImplementedError(
                f"No fantasy model support for {self.model.likelihood.__class__.__name__}. "
                "Only GaussianLikelihoods and QExponentialLikelihoods are currently supported."
            )
        # we assume that either the user has given the model a mean_module and a covar_module
        # or that it will be passed into the get_fantasy_model function. we check for these.
        if mean_module is None:
            mean_module = getattr(self.model, "mean_module", None)
            if mean_module is None:
                raise ModuleNotFoundError(
                    "Either you must provide a mean_module as input to get_fantasy_model "
                    "or it must be an attribute of the model called mean_module."
                )
        if covar_module is None:
            covar_module = getattr(self.model, "covar_module", None)
            if covar_module is None:
                # raise an error
                raise ModuleNotFoundError(
                    "Either you must provide a covar_module as input to get_fantasy_model "
                    "or it must be an attribute of the model called covar_module."
                )

        # first we construct an exact model over the inducing points with the inducing covariance
        # matrix
        inducing_exact_model = self.amortized_exact_(mean_module=mean_module, covar_module=covar_module)

        # then we update this model by adding in the inputs and pseudo targets
        # finally we fantasize wrt targets
        fantasy_model = inducing_exact_model.get_fantasy_model(inputs, targets, **kwargs)
        fant_pred_strat = fantasy_model.prediction_strategy

        # the fantasy strategy keeps the pseudo-point covariance (bordered with the new targets), its caches and the
        # shift of the posterior tilt

        fantasy_model.prediction_strategy = fant_pred_strat
        return fantasy_model

    def __call__(self, x: Tensor, prior: bool = False, diag: bool = True, **kwargs) -> Union[MultivariateNormal, MultivariateQExponential]:
        # If we're in prior mode, then we're done!
        if prior:
            if isinstance(self.model, _VariationalStrategy):
                # If the model is itself a variational strategy, we need to force it to compute the full covariance in
                # case that the model is in train mode.
                return self.model.forward(x, diag=False, **kwargs)
            else:
                # Otherwise, the model is `ApproximateGP`. So we can just call forward.
                return self.model.forward(x, **kwargs)

        # Delete previously cached items from the training distribution
        if self.training:
            self._clear_cache()

        # (Maybe) initialize variational distribution
        if not self.variational_params_initialized.item():
            prior_dist = self.prior_distribution
            self._variational_distribution.initialize_variational_distribution(prior_dist)
            self.variational_params_initialized.fill_(1)

        # Ensure inducing_points and x are the same size
        inducing_points = self.inducing_points
        if inducing_points.shape[:-2] != x.shape[:-2]:
            x, inducing_points = self._expand_inputs(x, inducing_points)

        # Get p(u)/q(u)
        variational_dist_u = self.variational_distribution

        # Get q(f)
        if isinstance(variational_dist_u, (MultivariateNormal, MultivariateQExponential, LegacyMultivariateQExponential)):
            return super().__call__(
                x,
                inducing_points,
                inducing_values=variational_dist_u.mean,
                variational_inducing_covar=variational_dist_u.lazy_covariance_matrix,
                diag=diag,
                **kwargs,
            )
        elif isinstance(variational_dist_u, Delta):
            return super().__call__(
                x,
                inducing_points,
                inducing_values=variational_dist_u.mean,
                variational_inducing_covar=None,
                diag=diag,
                **kwargs,
            )
        else:
            raise RuntimeError(
                f"Invalid variational distribution ({type(variational_dist_u)}). "
                "Expected a multivariate normal (q-exponential) or a delta distribution."
            )
