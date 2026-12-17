#!/usr/bin/env python3

import functools
import string
import warnings

import torch
from linear_operator import to_dense, to_linear_operator
from linear_operator.operators import (
    AddedDiagLinearOperator,
    BatchRepeatLinearOperator,
    ConstantMulLinearOperator,
    InterpolatedLinearOperator,
    LinearOperator,
    LowRankRootAddedDiagLinearOperator,
    MaskedLinearOperator,
    MatmulLinearOperator,
    RootLinearOperator,
    ZeroLinearOperator,
)
from linear_operator.utils.cholesky import psd_safe_cholesky
from linear_operator.utils.interpolation import left_interp, left_t_interp
from torch import Tensor

from .. import settings
from ..distributions import MultitaskMultivariateNormal, MultitaskMultivariateQExponential, MultivariateQExponential
from ..legacy.distributions import (
    MultitaskMultivariateQExponential as LegacyMultitaskMultivariateQExponential,
    MultivariateQExponential as LegacyMultivariateQExponential,
)
from ..lazy import _LazyEvaluatedKernelTensor, LazyEvaluatedKernelTensor
from gpytorch.utils.memoize import add_to_cache, cached, clear_cache_hook, pop_from_cache


_MULTITASK_DISTS = (MultitaskMultivariateNormal, MultitaskMultivariateQExponential, LegacyMultitaskMultivariateQExponential)


def _prior_kwargs(dist):
    r"""
    The keyword arguments that rebuild the law of `dist` from a mean and a covariance: the mixing law (power and
    tilt) of a consistent :class:`~qpytorch.distributions.MultivariateQExponential`, the power of a
    :class:`qpytorch.legacy.distributions.MultivariateQExponential`, nothing for a Gaussian.
    """
    if isinstance(dist, MultivariateQExponential):
        return dist.mixing_kwargs
    if isinstance(dist, LegacyMultivariateQExponential):
        return {"power": dist.power}
    return {}


def prediction_strategy(train_inputs, train_prior_dist, train_labels, likelihood):
    train_train_covar = train_prior_dist.lazy_covariance_matrix
    if isinstance(train_train_covar, LazyEvaluatedKernelTensor):
        cls = train_train_covar.kernel.prediction_strategy
    else:
        cls = DefaultPredictionStrategy
    strategy = cls(train_inputs, train_prior_dist, train_labels, likelihood)
    if not isinstance(strategy, DefaultPredictionStrategy):
        # GPyTorch kernels return GPyTorch strategies: use the QPyTorch strategy of the same name, which keeps the
        # mixing law (power and tilt) of the Q-EP prior and provides the exact posterior mixing law.
        qcls = globals().get(type(strategy).__name__)
        if isinstance(qcls, type) and issubclass(qcls, DefaultPredictionStrategy):
            kwargs = {}
            if issubclass(qcls, InterpolatedPredictionStrategy):
                kwargs["uses_wiski"] = getattr(strategy, "uses_wiski", False)
            strategy = qcls(train_inputs, train_prior_dist, train_labels, likelihood, **kwargs)
    return strategy


def posterior_mixing_kwargs(strategy) -> dict:
    r"""
    The keyword arguments of the mixing law of the exact posterior of a Q-EP (see
    :attr:`DefaultPredictionStrategy.posterior_mixing_kwargs`). A strategy that is not a QPyTorch strategy
    only passes on the mixing law of the prior, with a warning, since it cannot provide the posterior tilt.
    """
    if isinstance(strategy, DefaultPredictionStrategy):
        return strategy.posterior_mixing_kwargs
    kwargs = _prior_kwargs(strategy.train_prior_dist)
    if isinstance(strategy.train_prior_dist, MultivariateQExponential) and not strategy.train_prior_dist.is_gaussian:
        warnings.warn(
            f"{type(strategy).__name__} is not a QPyTorch prediction strategy, so the posterior of the Q-EP is "
            "returned with the mixing law of the prior instead of the exact (tilted) posterior mixing law.",
            RuntimeWarning,
        )
    return kwargs


def _fantasy_likelihood(
    likelihood, train_batch_shape: torch.Size, fantasy_batch_shape: torch.Size, **kwargs
):
    r"""
    The likelihood of a fantasy model. A multitask likelihood with fixed noise also gets the batch shapes of the
    training and the fantasy outputs, to tell the batch and task dimensions of the old and the new noise apart.
    """
    if getattr(likelihood, "_fantasy_noise_needs_batch_shapes", False) and "noise" in kwargs:
        kwargs = dict(kwargs, train_batch_shape=train_batch_shape, fantasy_batch_shape=fantasy_batch_shape)
    return likelihood.get_fantasy_likelihood(**kwargs)


def _broadcast_batch(train_train_covar: LinearOperator, fant_train_covar: Tensor) -> LinearOperator:
    r"""
    The training covariance expanded to the batch shape of the fantasy covariances when both have the same number
    of batch dimensions but differ in size (a singleton batch of the model with a batch of fantasies).
    """
    batch_shape = torch.broadcast_shapes(train_train_covar.batch_shape, fant_train_covar.shape[:-2])
    if train_train_covar.batch_shape != batch_shape and len(train_train_covar.batch_shape) == len(batch_shape):
        return train_train_covar.expand(*batch_shape, *train_train_covar.matrix_shape)
    return train_train_covar


class DefaultPredictionStrategy:
    def __init__(
        self,
        train_inputs,
        train_prior_dist,
        train_labels,
        likelihood,
        root=None,
        inv_root=None,
    ):
        # Get training shape
        self._train_shape = train_prior_dist.event_shape

        # Flatten the training labels
        try:
            train_labels = train_labels.reshape(
                *train_labels.shape[: -len(self.train_shape)], self._train_shape.numel()
            )
        except RuntimeError:
            raise RuntimeError(
                "Flattening the training labels failed. The most common cause of this error is "
                + "that the shapes of the prior mean and the training labels are mismatched. "
                + f"The shape of the train targets is {train_labels.shape}, "
                + f"while the reported shape of the mean is {train_prior_dist.mean.shape}."
            )

        self.train_inputs = train_inputs
        self.train_prior_dist = train_prior_dist
        self.train_labels = train_labels
        self.likelihood = likelihood
        self._last_test_train_covar = None
        # A shift of the posterior tilt (nu, rho) (consistent Q-EP): set by the online conditioning of a variational
        # model, whose pseudo targets carry the variational mixing law q(xi) rather than N and r of real data.
        self._tilt_shift = None
        self._replaced_train_covar = False
        lik = self.likelihood(train_prior_dist, train_inputs)
        # The covariance of the training targets. Every solve (mean, covariance, tilt) uses it, so that it can be
        # replaced (e.g. by the pseudo-point covariance of online variational conditioning).
        self.lik_train_train_covar = lik.lazy_covariance_matrix

        if root is not None:
            add_to_cache(
                self.lik_train_train_covar,
                "root_decomposition",
                RootLinearOperator(root),
            )

        if inv_root is not None:
            add_to_cache(
                self.lik_train_train_covar,
                "root_inv_decomposition",
                RootLinearOperator(inv_root),
            )

    def __deepcopy__(self, memo):
        # deepcopying prediction strategies of a model evaluated on inputs that require gradients fails
        # with RuntimeError (Only Tensors created explicitly by the user (graph leaves) support the deepcopy
        # protocol at the moment). Overwriting this method make sure that the prediction strategies of a
        # model are set to None upon deepcopying.
        pass

    def _exact_predictive_covar_inv_quad_form_cache(self, train_train_covar_inv_root, test_train_covar):
        """
        Computes a cache for K_X*X (K_XX + sigma^2 I)^-1 K_X*X if possible. By default, this does no work and returns
        the first argument.

        Args:
            train_train_covar_inv_root (:obj:`torch.tensor`): a root of (K_XX + sigma^2 I)^-1
            test_train_covar (:obj:`torch.tensor`): the observed noise (from the likelihood)

        Returns
            A precomputed cache
        """
        res = train_train_covar_inv_root
        if settings.detach_test_caches.on():
            res = res.detach()

        if res.grad_fn is not None:
            wrapper = functools.partial(clear_cache_hook, self)
            functools.update_wrapper(wrapper, clear_cache_hook)
            res.grad_fn.register_hook(wrapper)

        return res

    def _exact_predictive_covar_inv_quad_form_root(self, precomputed_cache, test_train_covar):
        r"""
        Computes :math:`K_{X^{*}X} S` given a precomputed cache
        Where :math:`S` is a tensor such that :math:`SS^{\top} = (K_{XX} + \sigma^2 I)^{-1}`

        Args:
            precomputed_cache (:obj:`torch.tensor`): What was computed in _exact_predictive_covar_inv_quad_form_cache
            test_train_covar (:obj:`torch.tensor`): The observed noise (from the likelihood)

        Returns
            :obj:`~linear_operator.operators.LinearOperator`: :math:`K_{X^{*}X} S`
        """
        # Here the precomputed cache represents S,
        # where S S^T = (K_XX + sigma^2 I)^-1
        return test_train_covar.matmul(precomputed_cache)

    def get_fantasy_strategy(self, inputs, targets, full_inputs, full_targets, full_output, **kwargs):
        """
        Returns a new PredictionStrategy that incorporates the specified inputs and targets as new training data.

        This method is primary responsible for updating the mean and covariance caches. To add fantasy data to a
        GP (QEP) model, use the :meth:`~gpytorch.models.ExactGP.get_fantasy_model` (:meth:`~qpytorch.models.ExactQEP.get_fantasy_model`) method.

        Args:
            inputs (Tensor `b1 x ... x bk x m x d` or `f x b1 x ... x bk x m x d`): Locations of fantasy
                observations.
            targets (Tensor `b1 x ... x bk x m` or `f x b1 x ... x bk x m`): Labels of fantasy observations.
            full_inputs (Tensor `b1 x ... x bk x n+m x d` or `f x b1 x ... x bk x n+m x d`): Training data
                concatenated with fantasy inputs
            full_targets (Tensor `b1 x ... x bk x n+m` or `f x b1 x ... x bk x n+m`): Training labels
                concatenated with fantasy labels.
            full_output (:class:`gpytorch.distributions.MultivariateNormal` or :class:`qpytorch.distributions.MultivariateQExponential`): Prior called on full_inputs

        Returns:
            A `DefaultPredictionStrategy` model with `n + m` training examples, where the `m` fantasy examples have
            been added and all test-time caches have been updated.
        """
        multitask = isinstance(full_output, _MULTITASK_DISTS)
        # the batch shape of the joint targets (fantasies, and a model batch that may come from its parameters)
        target_batch_shape = full_targets.shape[: full_targets.dim() - (2 if multitask else 1)]

        full_mean, full_covar = full_output.mean, full_output.lazy_covariance_matrix

        # the batch shape of the joint output (also a batch of model parameters at shared, unbatched inputs)
        batch_shape = full_output.batch_shape

        num_train = self.num_train
        labels = full_targets  # the new strategy flattens the labels itself

        if multitask:
            # the flattened event of an (interleaved) multitask distribution is the row-major flattening of its
            # `n x t` mean: flatten the fantasy targets and means in the same order as the training labels
            num_tasks = full_output.event_shape[-1]
            full_mean = full_mean.reshape(*batch_shape, -1, num_tasks)
            fant_mean = full_mean[..., (num_train // num_tasks) :, :]
            full_targets = full_targets.reshape(*target_batch_shape, -1)
            flat_targets = targets.reshape(*targets.shape[:-2], -1)
            flat_fant_mean = fant_mean.reshape(*fant_mean.shape[:-2], -1)
        else:
            full_mean = full_mean.reshape(*batch_shape, -1)
            fant_mean = full_mean[..., num_train:]
            flat_targets, flat_fant_mean = targets, fant_mean

        # Evaluate fant x train and fant x fant covariance matrices, leave train x train unevaluated.
        fant_fant_covar = full_covar[..., num_train:, num_train:]
        train_batch_shape = self.train_prior_dist.batch_shape
        fant_batch_shape = torch.broadcast_shapes(train_batch_shape, target_batch_shape)
        dist = self.train_prior_dist.__class__(fant_mean, fant_fant_covar, **_prior_kwargs(self.train_prior_dist))
        fant_likelihood = _fantasy_likelihood(self.likelihood, train_batch_shape, fant_batch_shape, **kwargs)
        fant_obs = fant_likelihood(dist, inputs, **kwargs)

        fant_fant_covar = fant_obs.covariance_matrix
        fant_train_covar = to_dense(full_covar[..., num_train:, :num_train])

        self.fantasy_inputs = inputs
        self.fantasy_targets = targets

        # With missing (old or fantasy) targets the posterior conditions on the observed targets only (under the
        # 'mask' and 'fill' policies): the fantasy strategy then computes its caches from the combined data instead
        # of updating them (the covariance of the training targets, possibly replaced, is still bordered).
        nan_policy = settings.observation_nan_policy.value()
        missing = nan_policy != "ignore" and bool(
            torch.isnan(self.train_labels).any() or torch.isnan(targets).any()
        )
        new_lt = new_root = new_covar_cache = fant_mean_cache = None
        if not missing:
            r"""
            Compute a new mean cache given the old mean cache.

            We have \alpha = K^{-1}y, and we want to solve [K U; U' S][a; b] = [y; y_f], where U' is fant_train_covar,
            S is fant_fant_covar, and y_f is (targets - fant_mean)

            To do this, we solve the bordered linear system of equations for [a; b]:
                AQ = U  # Q = fant_solve
                [S - U'Q]b = y_f - U'\alpha   ==> b = [S - U'Q]^{-1}(y_f - U'\alpha)
                a = \alpha - Qb
            """
            # Get cached K inverse decomp. (or compute if we somehow don't already have the covariance cache)
            K_inverse = self.lik_train_train_covar.root_inv_decomposition()
            fant_solve = K_inverse.matmul(fant_train_covar.transpose(-2, -1))

            # Solve for "b", the lower portion of the *new* \\alpha corresponding to the fantasy points.
            schur_complement = fant_fant_covar - fant_train_covar.matmul(fant_solve)

            # we'd like to use a less hacky approach for the following, but einsum can be much faster than
            # than unsqueezing/squeezing here (esp. in backward passes), unfortunately it currenlty has some
            # issues with broadcasting: https://github.com/pytorch/pytorch/issues/15671
            mean_cache = self.mean_cache
            prefix = string.ascii_lowercase[: max(fant_train_covar.dim() - mean_cache.dim() - 1, 0)]
            ftcm = torch.einsum(prefix + "...yz,...z->" + prefix + "...y", [fant_train_covar, mean_cache])

            small_system_rhs = flat_targets - flat_fant_mean - ftcm
            small_system_rhs = small_system_rhs.unsqueeze(-1)
            # Schur complement of a spd matrix is guaranteed to be positive definite
            schur_cholesky = psd_safe_cholesky(schur_complement)
            fant_cache_lower = torch.cholesky_solve(small_system_rhs, schur_cholesky)

            # Get "a", the new upper portion of the cache corresponding to the old training points.
            fant_cache_upper = mean_cache.unsqueeze(-1) - fant_solve.matmul(fant_cache_lower)

            fant_cache_upper = fant_cache_upper.squeeze(-1)
            fant_cache_lower = fant_cache_lower.squeeze(-1)

            # New mean cache.
            fant_mean_cache = torch.cat((fant_cache_upper, fant_cache_lower), dim=-1)

            # now update the root and root inverse
            new_lt = _broadcast_batch(self.lik_train_train_covar, fant_train_covar).cat_rows(
                fant_train_covar, fant_fant_covar
            )
            new_root = new_lt.root_decomposition().root
            if settings.detach_test_caches.on():
                new_covar_cache = new_lt.root_inv_decomposition().root.detach()
            else:
                new_covar_cache = new_lt.root_inv_decomposition().root
        elif self._replaced_train_covar:
            new_lt = _broadcast_batch(self.lik_train_train_covar, fant_train_covar).cat_rows(
                fant_train_covar, fant_fant_covar, generate_roots=False, generate_inv_roots=False
            )

        # Expand inputs accordingly if necessary (for fantasies at the same points)
        repeat_shape = None
        if full_inputs[0].dim() <= full_targets.dim():
            fant_batch_shape = full_targets.shape[:1]
            repeat_shape = fant_batch_shape + torch.Size([1] * len(batch_shape))
            full_inputs = [fi.expand(fant_batch_shape + fi.shape) for fi in full_inputs]
            full_mean = full_mean.expand(fant_batch_shape + full_mean.shape)
            full_covar = BatchRepeatLinearOperator(full_covar, repeat_shape)
            if new_root is not None:
                new_root = BatchRepeatLinearOperator(new_root, repeat_shape)
            # no need to repeat the covar cache, broadcasting will do the right thing

        if multitask:
            full_mean = full_mean.reshape(*target_batch_shape, -1, num_tasks)

        # Create new DefaultPredictionStrategy object
        fant_strat = self.__class__(
            train_inputs=full_inputs,
            train_prior_dist=self.train_prior_dist.__class__(
                full_mean, full_covar, **_prior_kwargs(self.train_prior_dist)
            ),
            train_labels=labels,
            likelihood=fant_likelihood,
            root=new_root,
            inv_root=new_covar_cache,
        )
        if self._replaced_train_covar:
            # the training covariance is not the likelihood's (pseudo targets): keep the bordered covariance of the
            # old and the fantasy targets
            fant_lt = new_lt
            if repeat_shape is not None and new_lt.dim() < fant_strat.lik_train_train_covar.dim():
                fant_lt = BatchRepeatLinearOperator(new_lt, repeat_shape)  # fantasies at the same points
            if new_root is not None:
                add_to_cache(fant_lt, "root_decomposition", RootLinearOperator(new_root))
                add_to_cache(fant_lt, "root_inv_decomposition", RootLinearOperator(new_covar_cache))
            fant_strat.replace_train_covar(fant_lt)
        fant_strat._tilt_shift = self._tilt_shift
        if fant_mean_cache is not None:
            fant_strat._set_mean_cache(fant_mean_cache)
            add_to_cache(fant_strat, "covar_cache", new_covar_cache.to_dense())
        return fant_strat

    def replace_train_covar(self, train_train_covar: LinearOperator, tilt_shift=None) -> None:
        r"""
        Replace the covariance of the training targets (e.g. by the pseudo-point covariance of online variational
        conditioning) and clear the test caches: the mean, covariance and tilt are then computed against it, also in
        the fantasy strategies derived from this one. `tilt_shift` is an optional shift :math:`(\Delta\nu,
        \Delta\rho)` of the posterior tilt of a consistent Q-EP.
        """
        self._memoize_cache = {}
        self.lik_train_train_covar = train_train_covar
        self._replaced_train_covar = True
        if tilt_shift is not None:
            self._tilt_shift = tilt_shift

    def _set_mean_cache(self, mean_cache: Tensor, nan_policy: str | None = None) -> None:
        r"""Store :attr:`mean_cache` for an observation NaN policy (default: the current one)."""
        nan_policy = settings.observation_nan_policy.value() if nan_policy is None else nan_policy
        add_to_cache(self, "mean_cache", mean_cache, nan_policy)

    @property
    @cached(name="covar_cache")
    def covar_cache(self):
        train_train_covar = self.lik_train_train_covar
        train_train_covar_inv_root = to_dense(train_train_covar.root_inv_decomposition().root)
        return self._exact_predictive_covar_inv_quad_form_cache(train_train_covar_inv_root, self._last_test_train_covar)

    def _observed_mask(self, nan_policy: str) -> Tensor | None:
        r"""
        The training targets that the posterior conditions on, under the observation NaN policy: `None` if every
        target is observed (or the policy is 'ignore'); under 'mask' a mask (`n`) shared by the batch (a target
        that is missing in any batch element is left out of every batch element); under 'fill' a mask
        (`... x n`) for each batch element. The mean, the covariance and the tilt of the posterior all use it.
        """
        if nan_policy == "ignore":
            return None
        missing = torch.isnan(self.train_labels)
        if not bool(missing.any()):
            return None
        if nan_policy == "mask":
            return settings.observation_nan_policy._get_observed(
                self.train_labels, torch.Size((self.train_labels.shape[-1],))
            )
        return ~missing

    @property
    def mean_cache(self):
        return self._mean_cache(settings.observation_nan_policy.value())

    @cached(name="mean_cache")
    def _mean_cache(self, nan_policy: str) -> Tensor:
        lik = self.likelihood(self.train_prior_dist, self.train_inputs)
        train_mean, train_train_covar = lik.loc, self.lik_train_train_covar
        if not isinstance(train_train_covar, LinearOperator):
            train_train_covar = to_linear_operator(train_train_covar)

        train_labels_offset = (self.train_labels - train_mean).unsqueeze(-1)

        if nan_policy == "ignore":
            mean_cache = train_train_covar.evaluate_kernel().solve(train_labels_offset).squeeze(-1)
        elif nan_policy == "mask":
            # Mask all rows and columns in the kernel matrix corresponding to the missing observations.
            observed = settings.observation_nan_policy._get_observed(
                self.train_labels, torch.Size((self.train_labels.shape[-1],))
            )
            mean_cache = torch.full_like(self.train_labels, torch.nan)
            if bool(observed.any()):  # otherwise nothing is observed: the posterior is the prior
                kernel = MaskedLinearOperator(
                    train_train_covar.evaluate_kernel(),
                    observed.reshape(-1),
                    observed.reshape(-1),
                )
                mean_cache[..., observed] = kernel.solve(train_labels_offset[..., observed, :]).squeeze(-1)
        else:  # 'fill'
            # Fill all rows and columns in the kernel matrix corresponding to the missing observations with 0.
            # Don't touch the corresponding diagonal elements to ensure a unique solution.
            # This ensures that missing data is ignored during solving.
            warnings.warn(
                "Observation NaN policy 'fill' makes the kernel matrix dense during exact prediction.",
                RuntimeWarning,
            )
            kernel = train_train_covar.evaluate_kernel()
            missing = torch.isnan(self.train_labels)
            kernel_mask = (~missing).to(torch.float)
            kernel_mask = kernel_mask[..., None] * kernel_mask[..., None, :]
            torch.diagonal(kernel_mask, dim1=-2, dim2=-1)[...] = 1
            kernel = kernel * kernel_mask  # Unfortunately, this makes the kernel dense at the moment.
            train_labels_offset = settings.observation_nan_policy._fill_tensor(train_labels_offset)
            mean_cache = kernel.solve(train_labels_offset).squeeze(-1)
            # Ensure that nobody expects these values to be valid (out of place: the solve is needed by backward).
            mean_cache = mean_cache.masked_fill(missing, torch.nan)
        if settings.detach_test_caches.on():
            mean_cache = mean_cache.detach()

        if mean_cache.grad_fn is not None:
            wrapper = functools.partial(clear_cache_hook, self)
            functools.update_wrapper(wrapper, clear_cache_hook)
            mean_cache.grad_fn.register_hook(wrapper)

        return mean_cache

    def _train_inv_quad(self, lik, nan_policy: str) -> tuple[Tensor, Tensor]:
        r"""
        :math:`r_y=(\mathbf y-\boldsymbol\mu)^\top\mathbf K^{-1}(\mathbf y-\boldsymbol\mu)` with
        :math:`\mathbf K` the covariance of the likelihood's marginal on the training data, and the number of
        observed training targets. Uses the mean cache
        :math:`\boldsymbol\alpha=\mathbf K^{-1}(\mathbf y-\boldsymbol\mu)` (over the observed targets).
        """
        offset = self.train_labels - lik.loc
        mask = self._observed_mask(nan_policy)
        observed = ~torch.isnan(self.train_labels) if mask is None else mask.expand_as(self.train_labels)
        # zero both factors of a missing target before the product (NaN * 0 has NaN gradients)
        alpha = self._mean_cache(nan_policy)
        prod = offset.masked_fill(~observed, 0.0) * alpha.masked_fill(~observed, 0.0)
        return prod.sum(-1), observed.sum(-1).to(prod.dtype)

    @property
    def posterior_mixing_kwargs(self) -> dict:
        r"""
        The keyword arguments of the mixing law of the posterior (predictive) distribution of the latent function.
        For the consistent Q-EP, if the training marginal is :math:`\mathbf y\sim\mathrm{q\text{-}ED}_N
        (\boldsymbol\mu,\mathbf K;\nu,\rho)`, the posterior is
        :math:`\mathrm{q\text{-}ED}(\boldsymbol\mu^*,\mathbf C^*;\nu+N,\rho+r_y)` with
        :math:`r_y=(\mathbf y-\boldsymbol\mu)^\top\mathbf K^{-1}(\mathbf y-\boldsymbol\mu)` (exact
        posterior prediction); `N` counts the observed targets. For the legacy Q-EP only the power is passed on,
        and nothing for a GP.
        """
        return self._posterior_mixing_kwargs(settings.observation_nan_policy.value())

    @cached(name="posterior_mixing_kwargs")
    def _posterior_mixing_kwargs(self, nan_policy: str) -> dict:
        prior = self.train_prior_dist
        if not isinstance(prior, MultivariateQExponential):
            return _prior_kwargs(prior)
        lik = self.likelihood(prior, self.train_inputs)
        if not isinstance(lik, MultivariateQExponential):
            return _prior_kwargs(prior)
        kwargs = dict(lik.mixing_kwargs)
        if lik.is_gaussian:
            return kwargs
        r, n = self._train_inv_quad(lik, nan_policy)
        if settings.detach_test_caches.on():
            r = r.detach()
        kwargs["nu"] = kwargs["nu"] + n
        kwargs["rho"] = kwargs["rho"] + r.clamp_min(0.0)
        if self._tilt_shift is not None:
            kwargs["nu"] = kwargs["nu"] + self._tilt_shift[0]
            kwargs["rho"] = (kwargs["rho"] + self._tilt_shift[1]).clamp_min(0.0)
        return kwargs

    @property
    def num_train(self):
        return self._train_shape.numel()

    @property
    def train_shape(self):
        return self._train_shape

    def exact_prediction(
        self,
        test_mean: Tensor,
        test_test_covar: Tensor | LinearOperator,
        test_train_covar: Tensor | LinearOperator,
    ) -> tuple[Tensor, Tensor | LinearOperator]:
        """
        Computes the exact posterior distribution of the GP evaluated at test points.

        This method computes the posterior predictive mean and covariance using the
        standard GP conditioning formula.

        Note on batch dimensions: The test covariances (test_test_covar, test_train_covar)
        may have additional leading batch dimensions beyond the model's batch_shape.
        For example, additive models may pass covariances with shape
        (num_components, *batch_shape, n, n) to enable inference of individual additive
        components. The method will handle broadcasting appropriately.

        Note on masking: If observations contain NaN values that require masking, the
        masking should be applied to test_train_covar before calling this method.
        Override `_get_test_prior_mean_and_covariances` in your model to handle masking.

        :param test_mean: The test prior mean (shape: ... x num_test)
        :param test_test_covar: Covariance matrix between test inputs
            (shape: extra_batch x ... x num_test x num_test)
        :param test_train_covar: Covariance matrix between test and train inputs
            (shape: extra_batch x ... x num_test x num_train)
        :return: A tuple (posterior_predictive_mean, posterior_predictive_covar), with shapes
            (extra_batch x ... x num_test), and (extra_batch x ... x num_test x num_test)
        """
        # sum(test_train_covar.shape[-2:]) = joint_covar.size(-1)
        if sum(test_train_covar.shape[-2:]) <= settings.max_eager_kernel_size.value():
            test_train_covar = test_train_covar.to_dense()
            test_test_covar = test_test_covar.to_dense()

        return (
            self.exact_predictive_mean(test_mean, test_train_covar),
            self.exact_predictive_covar(test_test_covar, test_train_covar),
        )

    def exact_predictive_mean(self, test_mean: Tensor, test_train_covar: LinearOperator) -> Tensor:
        """
        Computes the posterior predictive mean of a GP (QEP).

        Note: If observations contain NaN values that require masking, the masking
        should be applied to test_train_covar before calling this method. Override
        `_get_test_prior_mean_and_covariances` in your model to handle masking.

        :param Tensor test_mean: The test prior mean
        :param ~linear_operator.operators.LinearOperator test_train_covar:
            Covariance matrix between test and train inputs (pre-masked if needed)
        :return: The predictive posterior mean of the test points
        """
        # NOTE TO FUTURE SELF:
        # You **cannot* use addmv here, because test_train_covar may not actually be a non lazy tensor even for an exact
        # GP, and using addmv requires you to to_dense test_train_covar, which is obviously a huge no-no!

        # see https://github.com/cornellius-gp/gpytorch/pull/2317#discussion_r1157994719
        mean_cache = self.mean_cache
        if len(mean_cache.shape) == 4:
            mean_cache = mean_cache.squeeze(1)

        # Handle NaNs
        nan_policy = settings.observation_nan_policy.value()
        if nan_policy == "ignore":
            res = (test_train_covar @ mean_cache.unsqueeze(-1)).squeeze(-1)
        elif nan_policy == "mask":
            # Restrict train dimension to observed values
            observed = settings.observation_nan_policy._get_observed(mean_cache, torch.Size((mean_cache.shape[-1],)))
            if not bool(observed.any()):  # nothing observed: the prior mean
                return test_mean.expand(*torch.broadcast_shapes(test_mean.shape[:-1], mean_cache.shape[:-1]), -1)
            full_mask = torch.ones(test_mean.shape[-1], dtype=torch.bool, device=test_mean.device)
            test_train_covar = MaskedLinearOperator(
                to_linear_operator(test_train_covar), full_mask, observed.reshape(-1)
            )
            res = (test_train_covar @ mean_cache[..., observed].unsqueeze(-1)).squeeze(-1)
        else:  # 'fill'
            # Set the columns corresponding to missing observations to 0 to ignore them during matmul.
            mask = (~torch.isnan(mean_cache)).to(torch.float)[..., None, :]
            test_train_covar = test_train_covar * mask
            mean = settings.observation_nan_policy._fill_tensor(mean_cache)
            res = (test_train_covar @ mean.unsqueeze(-1)).squeeze(-1)
        res = res + test_mean
        return res

    def exact_predictive_covar(
        self, test_test_covar: LinearOperator, test_train_covar: LinearOperator
    ) -> LinearOperator:
        """
        Computes the posterior predictive covariance of a GP (QEP)

        :param ~linear_operator.operators.LinearOperator test_train_covar:
            Covariance matrix between test and train inputs
        :param ~linear_operator.operators.LinearOperator test_test_covar: Covariance matrix between test inputs
        :return: A LinearOperator representing the predictive posterior covariance of the test points
        """
        if settings.fast_pred_var.on():
            self._last_test_train_covar = test_train_covar

        if settings.skip_posterior_variances.on():
            return ZeroLinearOperator(*test_test_covar.size())

        nan_policy = settings.observation_nan_policy.value()
        observed = self._observed_mask(nan_policy)
        if observed is not None:
            return self._masked_predictive_covar(test_test_covar, test_train_covar, observed, nan_policy)

        if settings.fast_pred_var.off():
            train_train_covar = to_linear_operator(self.lik_train_train_covar)
            if isinstance(train_train_covar, LazyEvaluatedKernelTensor):
                train_train_covar = train_train_covar.evaluate_kernel()
            if settings.detach_test_caches.on():
                train_train_covar = train_train_covar.detach()

            test_train_covar = to_dense(test_train_covar)
            train_test_covar = test_train_covar.transpose(-1, -2)
            # TODO: Use just a single triangular solve for dense inference
            # A Cholesky solve requires two triangular solves.
            covar_correction_rhs = train_train_covar.solve(train_test_covar)
            # For efficiency
            if torch.is_tensor(test_test_covar):
                # We can use addmm in the 2d case
                if test_test_covar.dim() == 2:
                    return to_linear_operator(
                        torch.addmm(
                            test_test_covar,
                            test_train_covar,
                            covar_correction_rhs,
                            beta=1,
                            alpha=-1,
                        )
                    )
                else:
                    return to_linear_operator(test_test_covar + test_train_covar @ covar_correction_rhs.mul(-1))
            # In other cases - we'll use the standard infrastructure
            else:
                return test_test_covar + MatmulLinearOperator(test_train_covar, covar_correction_rhs.mul(-1))

        precomputed_cache = self.covar_cache
        covar_inv_quad_form_root = self._exact_predictive_covar_inv_quad_form_root(precomputed_cache, test_train_covar)
        if torch.is_tensor(test_test_covar):
            return to_linear_operator(
                torch.add(
                    test_test_covar,
                    covar_inv_quad_form_root @ covar_inv_quad_form_root.transpose(-1, -2),
                    alpha=-1,
                )
            )
        else:
            return test_test_covar + MatmulLinearOperator(
                covar_inv_quad_form_root,
                covar_inv_quad_form_root.transpose(-1, -2).mul(-1),
            )

    def _masked_predictive_covar(
        self,
        test_test_covar: Tensor | LinearOperator,
        test_train_covar: Tensor | LinearOperator,
        observed: Tensor,
        nan_policy: str,
    ) -> LinearOperator:
        r"""
        The predictive covariance conditioned on the observed training targets only (the same targets as
        :attr:`mean_cache` and the tilt). Missing targets are not used by the fast predictive variances: this is an
        exact solve against the covariance of the observed targets.
        """
        train_train_covar = self.lik_train_train_covar
        if isinstance(train_train_covar, LazyEvaluatedKernelTensor):
            train_train_covar = train_train_covar.evaluate_kernel()
        if settings.detach_test_caches.on():
            train_train_covar = train_train_covar.detach()
        test_train = to_dense(test_train_covar)
        if nan_policy == "mask":
            if not bool(observed.any()):
                return to_linear_operator(test_test_covar)
            kernel = MaskedLinearOperator(to_linear_operator(train_train_covar), observed, observed)
            test_train = test_train[..., observed]
        else:  # 'fill': decouple the missing targets (as in the mean cache) and zero their columns
            mask = observed.to(test_train.dtype)
            kernel_mask = mask[..., None] * mask[..., None, :]
            torch.diagonal(kernel_mask, dim1=-2, dim2=-1)[...] = 1
            kernel = to_linear_operator(to_dense(train_train_covar) * kernel_mask)
            test_train = test_train * mask[..., None, :]
        correction = test_train @ kernel.solve(test_train.transpose(-1, -2))
        return to_linear_operator(to_dense(test_test_covar) - correction)


class InterpolatedPredictionStrategy(DefaultPredictionStrategy):
    def __init__(self, train_inputs, train_prior_dist, train_labels, likelihood, uses_wiski=False):
        train_prior_dist = train_prior_dist.__class__(
            train_prior_dist.mean,
            train_prior_dist.lazy_covariance_matrix.evaluate_kernel(),
            **_prior_kwargs(train_prior_dist),
        )
        super().__init__(train_inputs, train_prior_dist, train_labels, likelihood)
        self.uses_wiski = uses_wiski

    def replace_train_covar(self, train_train_covar: LinearOperator, tilt_shift=None) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} assumes the covariance of the training targets is an interpolated prior "
            "covariance plus the likelihood's noise; use DefaultPredictionStrategy to replace it."
        )

    def _exact_predictive_covar_inv_quad_form_cache(self, train_train_covar_inv_root, test_train_covar):
        train_interp_indices = test_train_covar.right_interp_indices
        train_interp_values = test_train_covar.right_interp_values
        base_linear_op = test_train_covar.base_linear_op
        base_size = base_linear_op.size(-1)
        res = base_linear_op.matmul(
            left_t_interp(
                train_interp_indices,
                train_interp_values,
                train_train_covar_inv_root,
                base_size,
            )
        )
        return res

    def _exact_predictive_covar_inv_quad_form_root(self, precomputed_cache, test_train_covar):
        # Here the precomputed cache represents K_UU W S,
        # where S S^T = (K_XX + sigma^2 I)^-1
        test_interp_indices = test_train_covar.left_interp_indices
        test_interp_values = test_train_covar.left_interp_values
        res = left_interp(test_interp_indices, test_interp_values, precomputed_cache)
        return res

    def get_fantasy_strategy(self, inputs, targets, full_inputs, full_targets, full_output, **kwargs):
        r"""
        Implements the fantasy strategy described in https://arxiv.org/abs/2103.01454.

        With missing (old or fantasy) targets under the 'mask' or 'fill' observation NaN policy, the fantasy strategy
        is instead an interpolated strategy of the combined data (which conditions on the observed targets).
        """
        if settings.observation_nan_policy.value() != "ignore" and bool(
            torch.isnan(self.train_labels).any() or torch.isnan(targets).any()
        ):
            fant_strat = self.__class__(
                train_inputs=full_inputs,
                train_prior_dist=self.train_prior_dist.__class__(
                    full_output.mean, full_output.lazy_covariance_matrix, **_prior_kwargs(self.train_prior_dist)
                ),
                train_labels=full_targets,
                likelihood=self.likelihood.get_fantasy_likelihood(**kwargs),
            )
            fant_strat._tilt_shift = self._tilt_shift
            return fant_strat

        full_mean, full_covar = full_output.mean, full_output.lazy_covariance_matrix

        # the batch shape of the joint output (also a batch of model parameters at shared, unbatched inputs)
        batch_shape = full_output.batch_shape

        full_mean = full_mean.view(*batch_shape, -1)
        num_train = self.num_train

        # Evaluate fant x train and fant x fant covariance matrices, leave train x train unevaluated.
        fant_fant_covar = full_covar[..., num_train:, num_train:].evaluate_kernel()
        fant_mean = full_mean[..., num_train:]

        fant_wmat = self.prepare_dense_wmat(fant_fant_covar)

        fant_likelihood = self.likelihood.get_fantasy_likelihood(**kwargs)
        fant_noise = fant_likelihood.noise_covar(fant_wmat.transpose(-1, -2) if len(fant_wmat.shape) > 2 else fant_wmat)
        fant_root_vector = fant_noise.sqrt_inv_matmul(fant_wmat.transpose(-1, -2)).transpose(-1, -2)

        new_wmat = self.interp_inner_prod.add_low_rank(fant_root_vector.to_dense())
        mean_diff = (targets - fant_mean).unsqueeze(-1)
        new_interp_response_cache = self.interp_response_cache + fant_wmat.matmul(fant_noise.solve(mean_diff))

        # Create new DefaultPredictionStrategy object
        fant_strat = self.__class__(
            train_inputs=full_inputs,
            train_prior_dist=self.train_prior_dist.__class__(
                full_mean, full_covar, **_prior_kwargs(self.train_prior_dist)
            ),
            train_labels=full_targets,
            likelihood=fant_likelihood,
            uses_wiski=True,
        )
        add_to_cache(fant_strat, "interp_inner_prod", new_wmat)
        add_to_cache(fant_strat, "interp_response_cache", new_interp_response_cache)
        fant_strat._tilt_shift = self._tilt_shift
        return fant_strat

    def prepare_dense_wmat(self, covar=None):
        # prepare the w matrix which is batch shape x m x n, where n = covar.shape[-2]
        if covar is None:
            covar = self.train_prior_dist.lazy_covariance_matrix
        wmat = covar._sparse_left_interp_t(covar.left_interp_indices, covar.left_interp_values).to_dense()
        return to_linear_operator(wmat)

    @property
    @cached(name="interp_inner_prod")
    def interp_inner_prod(self):
        # the W'W cache
        wmat = self.prepare_dense_wmat()
        noise_term = self.likelihood.noise_covar(wmat.transpose(-1, -2) if len(wmat.shape) > 2 else wmat)
        interp_inner_prod = wmat.matmul(noise_term.solve(wmat.transpose(-1, -2)))
        return interp_inner_prod

    @property
    @cached(name="interp_response_cache")
    def interp_response_cache(self):
        wmat = self.prepare_dense_wmat()
        noise_term = self.likelihood.noise_covar(wmat.transpose(-1, -2) if len(wmat.shape) > 2 else wmat)
        demeaned_train_targets = self.train_labels - self.train_prior_dist.mean
        dinv_y = noise_term.solve(demeaned_train_targets.unsqueeze(-1))
        return wmat.matmul(dinv_y)

    @property
    def mean_cache(self):
        r"""
        :math:`\mathbf K_{UU}\mathbf W^\top\boldsymbol\alpha`, with :math:`\boldsymbol\alpha=\mathbf K^{-1}
        (\mathbf y-\boldsymbol\mu)` over the targets that the posterior conditions on (under the observation NaN
        policy; a missing target contributes nothing).
        """
        return self._interp_mean_cache(settings.observation_nan_policy.value())

    @cached(name="interp_mean_cache")
    def _interp_mean_cache(self, nan_policy: str) -> Tensor:
        train_train_covar = self.train_prior_dist.lazy_covariance_matrix
        train_interp_indices = train_train_covar.left_interp_indices
        train_interp_values = train_train_covar.left_interp_values

        alpha = self._mean_cache(nan_policy)
        observed = self._observed_mask(nan_policy)
        if observed is not None:
            alpha = alpha.masked_fill(~observed, 0.0)
        train_train_covar_inv_labels = alpha.unsqueeze(-1)

        # New root factor
        base_size = train_train_covar.base_linear_op.size(-1)
        mean_cache = train_train_covar.base_linear_op.matmul(
            left_t_interp(
                train_interp_indices,
                train_interp_values,
                train_train_covar_inv_labels,
                base_size,
            )
        )

        # Prevent backprop through this variable
        if settings.detach_test_caches.on():
            return mean_cache.detach()
        else:
            return mean_cache

    @property
    @cached(name="fantasy_mean_cache")
    def fantasy_mean_cache(self):
        # first construct K_UU
        train_train_covar = self.train_prior_dist.lazy_covariance_matrix
        inducing_covar = train_train_covar.base_linear_op

        # now get L such that LL' \approx WD^{-1}W'
        interp_inner_prod_root = self.interp_inner_prod.root_decomposition(method="cholesky").root
        # M = KL
        inducing_compression_matrix = inducing_covar.matmul(interp_inner_prod_root)

        # Q = L'KL + 1
        current_qmatrix = interp_inner_prod_root.transpose(-1, -2).matmul(inducing_compression_matrix).add_jitter(1.0)

        # m = K_UU WD^{-1}(y - \mu)
        inducing_covar_response = inducing_covar.matmul(self.interp_response_cache)

        # L' m
        root_space_projection = interp_inner_prod_root.transpose(-1, -2).matmul(inducing_covar_response)
        # Q^{-1} (L' m)
        qmat_solve = current_qmatrix.solve(root_space_projection)

        mean_cache = inducing_covar_response - inducing_compression_matrix @ qmat_solve

        # Prevent backprop through this variable
        if settings.detach_test_caches.on():
            return mean_cache.detach()
        else:
            return mean_cache

    @property
    @cached(name="fantasy_covar_cache")
    def fantasy_covar_cache(self):
        train_train_covar = self.train_prior_dist.lazy_covariance_matrix
        inducing_covar = train_train_covar.base_linear_op

        # we need to enforce a cholesky here for numerical stability
        interp_inner_prod_root = self.interp_inner_prod.root_decomposition(method="cholesky").root
        inducing_compression_matrix = inducing_covar.matmul(interp_inner_prod_root)

        current_qmatrix = interp_inner_prod_root.transpose(-1, -2).matmul(inducing_compression_matrix).add_jitter(1.0)

        if settings.fast_pred_var.on():
            qmat_inv_root = current_qmatrix.root_inv_decomposition()
            # to to_linear_operator you have to evaluate the inverse root which is slow
            # otherwise, you can't backprop your way through it
            inner_cache = RootLinearOperator(inducing_compression_matrix.matmul(qmat_inv_root.root.to_dense()))
        else:
            inner_cache = inducing_compression_matrix.matmul(
                current_qmatrix.solve(inducing_compression_matrix.transpose(-1, -2))
            )

        # Precomputed factor
        if settings.fast_pred_samples.on():
            predictive_covar_cache = inducing_covar - inner_cache
            inside_root = predictive_covar_cache.root_decomposition(method="cholesky").root
            # Prevent backprop through this variable
            if settings.detach_test_caches.on():
                inside_root = inside_root.detach()
            covar_cache = inside_root, None
        else:
            root = inner_cache.root_decomposition(method="cholesky").root

            # Prevent backprop through this variable
            if settings.detach_test_caches.on():
                root = root.detach()
            covar_cache = None, root

        return covar_cache

    @property
    @cached(name="covar_cache")
    def covar_cache(self):
        # Get inverse root
        train_train_covar = self.train_prior_dist.lazy_covariance_matrix
        train_interp_indices = train_train_covar.left_interp_indices
        train_interp_values = train_train_covar.left_interp_values

        # Get probe vectors for inverse root
        num_probe_vectors = settings.fast_pred_var.num_probe_vectors()
        num_inducing = train_train_covar.base_linear_op.size(-1)
        vector_indices = torch.randperm(num_inducing).type_as(train_interp_indices)
        probe_vector_indices = vector_indices[:num_probe_vectors]
        test_vector_indices = vector_indices[num_probe_vectors : 2 * num_probe_vectors]

        probe_interp_indices = probe_vector_indices.unsqueeze(1)
        probe_test_interp_indices = test_vector_indices.unsqueeze(1)
        dtype = train_train_covar.dtype
        device = train_train_covar.device
        probe_interp_values = torch.ones(num_probe_vectors, 1, dtype=dtype, device=device)

        batch_shape = train_train_covar.base_linear_op.batch_shape
        probe_vectors = InterpolatedLinearOperator(
            train_train_covar.base_linear_op,
            train_interp_indices.expand(*batch_shape, *train_interp_indices.shape[-2:]),
            train_interp_values.expand(*batch_shape, *train_interp_values.shape[-2:]),
            probe_interp_indices.expand(*batch_shape, *probe_interp_indices.shape[-2:]),
            probe_interp_values.expand(*batch_shape, *probe_interp_values.shape[-2:]),
        ).to_dense()
        test_vectors = InterpolatedLinearOperator(
            train_train_covar.base_linear_op,
            train_interp_indices.expand(*batch_shape, *train_interp_indices.shape[-2:]),
            train_interp_values.expand(*batch_shape, *train_interp_values.shape[-2:]),
            probe_test_interp_indices.expand(*batch_shape, *probe_test_interp_indices.shape[-2:]),
            probe_interp_values.expand(*batch_shape, *probe_interp_values.shape[-2:]),
        ).to_dense()

        # Put data through the likelihood
        dist = self.train_prior_dist.__class__(
            torch.zeros_like(self.train_prior_dist.mean),
            self.train_prior_dist.lazy_covariance_matrix,
            **_prior_kwargs(self.train_prior_dist),
        )
        train_train_covar_plus_noise = self.likelihood(dist, self.train_inputs).lazy_covariance_matrix

        # Get inverse root
        train_train_covar_inv_root = train_train_covar_plus_noise.root_inv_decomposition(
            initial_vectors=probe_vectors, test_vectors=test_vectors
        ).root
        train_train_covar_inv_root = train_train_covar_inv_root.to_dense()

        # New root factor
        root = self._exact_predictive_covar_inv_quad_form_cache(train_train_covar_inv_root, self._last_test_train_covar)

        # Precomputed factor
        if settings.fast_pred_samples.on():
            inside = train_train_covar.base_linear_op + RootLinearOperator(root).mul(-1)
            inside_root = inside.root_decomposition().root.to_dense()
            # Prevent backprop through this variable
            if settings.detach_test_caches.on():
                inside_root = inside_root.detach()
            covar_cache = inside_root, None
        else:
            # Prevent backprop through this variable
            if settings.detach_test_caches.on():
                root = root.detach()
            covar_cache = None, root

        return covar_cache

    def exact_prediction(
        self,
        test_mean: Tensor,
        test_test_covar: Tensor | LinearOperator,
        test_train_covar: Tensor | LinearOperator,
    ) -> tuple[Tensor, LinearOperator]:
        """
        Computes the posterior predictive distribution for interpolated (e.g. KISS) models.

        Unlike the default strategy, this method preserves the linear algebraic structure
        of the covariance matrices by avoiding calls to `to_dense()`, which is critical
        for the efficiency of KISS-GP models that rely on Kronecker and Toeplitz structure.

        :param test_mean: Prior mean at test points. Shape: ``(*batch_shape, num_test)`` or
            ``(*batch_shape, num_test, num_tasks)`` for multitask.
        :param test_test_covar: Prior covariance between test points. Shape:
            ``(*batch_shape, num_test, num_test)`` or
            ``(*batch_shape, num_test * num_tasks, num_test * num_tasks)`` for multitask.
        :param test_train_covar: Prior covariance between test and training points.
            Must be an InterpolatedLinearOperator to access interpolation indices/values.
            Shape: ``(*batch_shape, num_test, num_train)`` or
            ``(*batch_shape, num_test * num_tasks, num_train * num_tasks)`` for multitask.
        :return: A tuple of ``(predictive_mean, predictive_covar)`` where:
            - ``predictive_mean``: ``(*batch_shape, num_test)`` or
              ``(*batch_shape, num_test, num_tasks)``
            - ``predictive_covar``: LinearOperator with same shape as ``test_test_covar``
        """
        return (
            self.exact_predictive_mean(test_mean, test_train_covar),
            self.exact_predictive_covar(test_test_covar, test_train_covar),
        )

    def exact_predictive_mean(self, test_mean, test_train_covar):
        # the WISKI cache uses every training target: with missing targets, the cache of the observed targets
        missing = self._observed_mask(settings.observation_nan_policy.value()) is not None
        precomputed_cache = self.fantasy_mean_cache if self.uses_wiski and not missing else self.mean_cache
        test_interp_indices = test_train_covar.left_interp_indices
        test_interp_values = test_train_covar.left_interp_values
        res = left_interp(test_interp_indices, test_interp_values, precomputed_cache).squeeze(-1) + test_mean
        return res

    def exact_predictive_covar(self, test_test_covar, test_train_covar):
        if settings.fast_pred_var.off() and settings.fast_pred_samples.off():
            return super().exact_predictive_covar(test_test_covar, test_train_covar)
        if self._observed_mask(settings.observation_nan_policy.value()) is not None:
            # the fast (interpolated) caches use every training target: condition on the observed targets exactly
            return super().exact_predictive_covar(test_test_covar, test_train_covar)

        self._last_test_train_covar = test_train_covar
        test_interp_indices = test_train_covar.left_interp_indices
        test_interp_values = test_train_covar.left_interp_values

        if self.uses_wiski:
            precomputed_cache = self.fantasy_covar_cache
            fps = settings.fast_pred_samples.on()
            if fps:
                root = left_interp(
                    test_interp_indices,
                    test_interp_values,
                    precomputed_cache[0].to_dense(),
                )
                res = RootLinearOperator(root)
            else:
                root = left_interp(
                    test_interp_indices,
                    test_interp_values,
                    precomputed_cache[1].to_dense(),
                )
                res = test_test_covar + RootLinearOperator(root).mul(-1)
            return res
        else:
            precomputed_cache = self.covar_cache
            fps = settings.fast_pred_samples.on()
            if (fps and precomputed_cache[0] is None) or (not fps and precomputed_cache[1] is None):
                pop_from_cache(self, "covar_cache")
                precomputed_cache = self.covar_cache

            # Compute the exact predictive posterior
            if settings.fast_pred_samples.on():
                res = self._exact_predictive_covar_inv_quad_form_root(precomputed_cache[0], test_train_covar)
                res = RootLinearOperator(res)
            else:
                root = left_interp(test_interp_indices, test_interp_values, precomputed_cache[1])
                res = test_test_covar + RootLinearOperator(root).mul(-1)
            return res


class LinearPredictionStrategy(DefaultPredictionStrategy):
    def __init__(self, train_inputs, train_prior_dist, train_labels, likelihood):
        train_prior_dist = train_prior_dist.__class__(
            train_prior_dist.mean,
            train_prior_dist.lazy_covariance_matrix.evaluate_kernel(),
            **_prior_kwargs(train_prior_dist),
        )
        super().__init__(train_inputs, train_prior_dist, train_labels, likelihood)

    def _train_inv_quad(self, lik, nan_policy: str) -> tuple[Tensor, Tensor]:
        r"""
        :math:`r_y=(\mathbf y-\boldsymbol\mu)^\top(\mathbf X\mathbf X^\top+\mathbf D)^{-1}(\mathbf y-\boldsymbol\mu)`
        over the observed targets, by the Woodbury identity in the feature space (see :attr:`mean_covar_cache`).
        """
        terms = self._feature_terms(nan_policy)
        offset, noise, observed = terms["offset"], terms["noise"], terms["observed"]
        rhs = terms["rhs"]  # X^T D^{-1} (y - mu)
        chol = terms["chol"]  # L L^T = I + X^T D^{-1} X
        half = torch.linalg.solve_triangular(chol, rhs, upper=False)
        r = (offset.square() / noise).sum(-1) - half.square().sum((-1, -2))
        n = observed.expand_as(offset).sum(-1).to(offset.dtype)
        return r, n

    @cached(name="feature_terms")
    def _feature_terms(self, nan_policy: str) -> dict:
        r"""
        The training terms of the feature-space (Woodbury) formulas, over the targets the posterior conditions on
        (the rows of a missing target are removed from the features :math:`\mathbf X` and the residuals): the
        prior covariance of the training data is :math:`\mathbf X\mathbf X^\top` and :math:`\mathbf D` is the
        diagonal noise covariance.
        """
        train_mean = self.train_prior_dist.mean
        lt = self.train_prior_dist.lazy_covariance_matrix
        if isinstance(lt, ConstantMulLinearOperator):
            constant = lt.expanded_constant
            lt = lt.base_linear_op
        else:
            constant = torch.tensor(1.0, dtype=lt.dtype, device=lt.device)

        train_factor = lt.root.to_dense() * constant.sqrt()
        noise = self.lik_train_train_covar._diag_tensor.diagonal(dim1=-1, dim2=-2)
        offset = self.train_labels - train_mean
        observed = self._observed_mask(nan_policy)
        if observed is None:
            observed = torch.ones_like(offset, dtype=torch.bool)
        else:
            train_factor = train_factor * observed.unsqueeze(-1).to(train_factor.dtype)
            offset = offset.masked_fill(~observed, 0.0)

        # the scatter matrix X^T D^{-1} X and the Cholesky factor of I + X^T D^{-1} X
        d_sqrt_inv_train_factor = train_factor / noise.sqrt().unsqueeze(-1)
        scatter_matrix = d_sqrt_inv_train_factor.mT @ d_sqrt_inv_train_factor
        d = scatter_matrix.size(-1)
        eye = torch.eye(d, dtype=scatter_matrix.dtype, device=scatter_matrix.device)
        chol = psd_safe_cholesky(eye + scatter_matrix, upper=False)
        rhs = train_factor.mT @ (offset / noise).unsqueeze(-1)
        return {"offset": offset, "noise": noise, "observed": observed, "rhs": rhs, "chol": chol}

    def exact_prediction(
        self,
        test_mean: Tensor,
        test_test_covar: Tensor | LinearOperator,
        test_train_covar: Tensor | LinearOperator,
    ) -> tuple[Tensor, LinearOperator]:
        """
        Computes the exact moments of the posterior distribution of the GP
        evaluated on the test points.

        For low-rank kernels (e.g., LinearKernel, RFFKernel), the test_train_covar
        is not used because the test features can be extracted from test_test_covar.root
        and the training features are already baked into the mean_cache. This is an
        efficiency optimization using the Searle identity to work in d-dimensional
        feature space rather than n-dimensional data space.

        :param test_mean: The test prior mean (shape: ... x num_test)
        :param test_test_covar: Covariance matrix between test inputs
            (shape: ... x num_test x num_test)
        :param test_train_covar: Covariance matrix between test and train inputs
            (shape: ... x num_test x num_train). Not used for low-rank kernels.
        :return: A tuple (posterior_predictive_mean, posterior_predictive_covar), with shapes
            (... x num_test), and (... x num_test x num_test) respectively.
        """
        # NOTE: test_train_covar is intentionally not used for low-rank kernels.
        # The test features phi(x*) are extracted from test_test_covar.root, and
        # the training features are already baked into mean_cache = Phi^T (Phi Phi^T + D)^{-1} (y - mu).
        # Therefore: posterior_mean = phi(x*) @ mean_cache = K(x*, X) (K(X,X) + D)^{-1} (y - mu)

        # Evaluate kernel if needed
        if hasattr(test_test_covar, "evaluate_kernel"):
            test_test_covar = test_test_covar.evaluate_kernel()

        # Get rid of any constant multipliers
        if isinstance(test_test_covar, ConstantMulLinearOperator):
            constant = test_test_covar.expanded_constant
            test_test_covar = test_test_covar.base_linear_op
        else:
            constant = torch.tensor(1.0, dtype=test_test_covar.dtype, device=test_test_covar.device)

        # Extract features phi(x*) from the test_test_covar.
        # For low-rank kernels, test_test_covar = phi(x*) @ phi(x*)^T.
        #
        # The covariance may have different structures depending on how it was obtained:
        # 1. Direct kernel call: RootLinearOperator with .root = phi(x*)
        # 2. Sliced from joint with equal indices: RootLinearOperator with .root = phi(x*)
        # 3. Sliced from joint with different indices (shouldn't happen for test_test_covar)
        #    but handle MatmulLinearOperator(left, right.mT) where left = phi(x*)
        #
        # If we can't extract the feature matrix, fall back to DefaultPredictionStrategy.
        if hasattr(test_test_covar, "root"):
            # Cases 1 & 2: RootLinearOperator or LowRankRootLinearOperator
            features = test_test_covar.root.to_dense() * constant.sqrt()
        elif isinstance(test_test_covar, MatmulLinearOperator):
            # Case 3: When slicing creates MatmulLinearOperator(left, right.mT),
            # the left factor is the sliced root phi(x*)
            features = test_test_covar.left_linear_op.to_dense() * constant.sqrt()
        else:
            # Fall back to default prediction strategy if we can't extract features
            return super().exact_prediction(test_mean, test_test_covar, test_train_covar)

        # Get cached computations of the expensive components of the posterior
        mean_cache, covar_cache = self.mean_covar_cache
        # mean_cache: X^T (X X^T + D)^{-1} y, ... x num_features x 1
        # covar_cache: chol( (I - X^T (X X^T + D)^{-1} X)^{-1} ), ... x num_features x num_features
        posterior_predictive_mean = (features @ mean_cache).squeeze(-1) + test_mean
        posterior_predictive_covar = RootLinearOperator(
            torch.linalg.solve_triangular(covar_cache, features.mT, upper=False).mT
        )
        return (posterior_predictive_mean, posterior_predictive_covar)

    @property
    def mean_covar_cache(self) -> tuple[Tensor, Tensor]:
        return self._mean_covar_cache(settings.observation_nan_policy.value())

    @cached(name="mean_covar_cache")
    def _mean_covar_cache(self, nan_policy: str) -> tuple[Tensor, Tensor]:
        # The prior covariance of the training data is X X^T (X: the features, scaled by any constant multiplier) and
        # the noise covariance D is diagonal; the targets that the posterior does not condition on (missing, under the
        # observation NaN policy) are removed (their rows of X and residuals are zero).
        terms = self._feature_terms(nan_policy)
        # The covar cache is L, L L^T = I + X^T D^{-1} X
        # By the Woodbury formula
        # L^{-T} L^{-1} = (I + X^T D^{-1} X)^{-1} = I - X^T (D + X X^T)^{-1} X
        # and the posterior covariance at a point x is x^T (I - X^T (D + X X^T)^{-1} X) x
        covar_cache = terms["chol"]
        # The mean cache is X^T (D + X X^T)^{-1} (y - \mu)
        # By the Searle identity
        # X^T (D + X X^T)^{-1} y = (I + X^T D^{-1} X)^{-1} X^T D^{-1} y = L^{-T} L^{-1} X^T D^{-1} y
        mean_cache = torch.cholesky_solve(terms["rhs"], covar_cache, upper=False)
        return mean_cache, covar_cache

    @property
    def mean_cache(self):
        # For finite-basis GPs with d < n features,
        # it is more efficient to compute mean and covar caches together (as they rely on the same
        # intermediate computations; cached for each observation NaN policy).
        mean_cache, _ = self.mean_covar_cache
        return mean_cache

    @property
    def covar_cache(self):
        # For finite-basis GPs with d < n features,
        # it is more efficient to compute mean and covar caches together (as they rely on the same
        # intermediate computations; cached for each observation NaN policy).
        _, covar_cache = self.mean_covar_cache
        return covar_cache

    def replace_train_covar(self, train_train_covar: LinearOperator, tilt_shift=None) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} assumes the covariance of the training targets is a low-rank prior covariance "
            "plus diagonal noise; use DefaultPredictionStrategy to replace it."
        )

    def get_fantasy_strategy(self, inputs, targets, full_inputs, full_targets, full_output, **kwargs):
        r"""Implements fantasy observation updates for linear models.

        .. note::

            Unlike other fantasy strategies, we do not update the mean/covar caches; instead, we recompute them
            from scratch.

            The mean/covar caches essentially rely on the Cholesky factorization of the scatter matrix
            $\boldsymbol X^\top \boldsymbol X \in \mathbb R^{d \times d}$, where $d$ is the number of features.
            While we can update this Cholesky factorization using rank-one updates, we only obtain wall-clock
            speedups when the number of fantasy points is small (e.g. 1-2).
            With more fantasy points, a recomputation of the Cholesky factorization is faster than applying
            multiple sequential rank-one updates.

        :param Tensor inputs: The fantasy inputs
        :param Tensor targets: The fantasy targets
        :param List[Tensor] full_inputs: The full training inputs (including fantasies)
        :param Tensor full_targets: The full training targets (including fantasies)
        :param MultivariateNormal full_output: The output of the model on the full training data
        :return: A new prediction strategy incorporating the fantasy data
        """
        res = self.__class__(
            train_inputs=full_inputs,
            train_prior_dist=self.train_prior_dist.__class__(
                full_output.mean, full_output.lazy_covariance_matrix, **_prior_kwargs(self.train_prior_dist)
            ),
            train_labels=full_targets,
            likelihood=self.likelihood.get_fantasy_likelihood(**kwargs),
        )
        res._tilt_shift = self._tilt_shift
        _, _ = res.mean_covar_cache  # populate the cache
        return res

    def exact_predictive_mean(self, *args, **kwargs):
        # For finite-basis GPs with d < n features,
        # it is more efficient to compute the posterior mean and covariance together
        # (as they both rely on multiplying the input features `x` by a vector/matrix),
        # and both rely on the same precomputation (i.e. pulling out the outputscale constant,
        # as in `exact_prediction`).
        # Therefore, we prevent users from calling these methods separately.
        raise RuntimeError("This method should not be called (use exact_prediction instead)!")

    def exact_predictive_covar(self, *args, **kwargs):
        # For finite-basis GPs with d < n features,
        # it is more efficient to compute the posterior mean and covariance together
        # (as they both rely on multiplying the input features `x` by a vector/matrix),
        # and both rely on the same precomputation (i.e. pulling out the outputscale constant,
        # as in `exact_prediction`).
        # Therefore, we prevent users from calling these methods separately.
        raise RuntimeError("This method should not be called (use exact_prediction instead)!")


class SQEPRPredictionStrategy(DefaultPredictionStrategy):
    @property
    @cached(name="covar_cache")
    def covar_cache(self):
        # Here, the covar_cache is going to be K_{UU}^{-1/2} K_{UX}( K_{XX} + \sigma^2 I )^{-1} K_{XU} K_{UU}^{-1/2}
        # This is easily computed using Woodbury
        # K_{XX} + \sigma^2 I = R R^T + \sigma^2 I
        #                     = \sigma^{-2} ( I - \sigma^{-2} R (I + \sigma^{-2} R^T R)^{-1} R^T  )
        train_train_covar = self.lik_train_train_covar.evaluate_kernel()

        # Get terms needed for woodbury
        root = train_train_covar._linear_op.root_decomposition().root.to_dense()  # R
        inv_diag = train_train_covar._diag_tensor.inverse()  # \sigma^{-2}

        # Form LT using woodbury
        ones = torch.tensor(1.0, dtype=root.dtype, device=root.device)
        chol_factor = to_linear_operator(root.transpose(-1, -2) @ (inv_diag @ root)).add_diagonal(
            ones
        )  # (I + \sigma^{-2} R^T R)^{-1}
        woodbury_term = inv_diag @ torch.linalg.solve_triangular(
            chol_factor.cholesky().to_dense(), root.transpose(-1, -2), upper=False
        ).transpose(-1, -2)
        # woodbury_term @ woodbury_term^T = \sigma^{-2} R (I + \sigma^{-2} R^T R)^{-1} R^T \sigma^{-2}

        inverse = AddedDiagLinearOperator(
            inv_diag,
            MatmulLinearOperator(-woodbury_term, woodbury_term.transpose(-1, -2)),
        )
        # \sigma^{-2} ( I - \sigma^{-2} R (I + \sigma^{-2} R^T R)^{-1} R^T  )

        return root.transpose(-1, -2) @ (inverse @ root)

    def get_fantasy_strategy(self, inputs, targets, full_inputs, full_targets, full_output, **kwargs):
        raise NotImplementedError(
            "Fantasy observation updates not yet supported for models using SQEPRPredictionStrategy"
        )

    def replace_train_covar(self, train_train_covar: LinearOperator, tilt_shift=None) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} assumes the covariance of the training targets is a low-rank prior covariance "
            "plus diagonal noise; use DefaultPredictionStrategy to replace it."
        )

    def exact_prediction(
        self,
        test_mean: Tensor,
        test_test_covar: Tensor | LinearOperator,
        test_train_covar: Tensor | LinearOperator,
    ) -> tuple[Tensor, Tensor | LinearOperator]:
        from ..kernels import InducingPointKernel

        # If we're in lazy evaluation mode, let's use the base kernel of the SQEPR output to compute the prior covar
        if isinstance(test_test_covar, LazyEvaluatedKernelTensor) and isinstance(
            test_test_covar.kernel, InducingPointKernel
        ):
            test_test_covar = _LazyEvaluatedKernelTensor(
                test_test_covar.x1,
                test_test_covar.x2,
                test_test_covar.kernel.base_kernel,
                test_test_covar.last_dim_is_batch,
                **test_test_covar.params,
            )

        return (
            self.exact_predictive_mean(test_mean, test_train_covar),
            self.exact_predictive_covar(test_test_covar, test_train_covar),
        )

    def exact_predictive_covar(self, test_test_covar, test_train_covar):
        covar_cache = self.covar_cache
        # covar_cache = K_{UU}^{-1/2} K_{UX}( K_{XX} + \sigma^2 I )^{-1} K_{XU} K_{UU}^{-1/2}

        # Decompose test_train_covar = l, r
        # Main case: test_x and train_x are different - test_train_covar is a MatmulLinearOperator
        if isinstance(test_train_covar, MatmulLinearOperator):
            L = test_train_covar.left_linear_op.to_dense()
        # Edge case: test_x and train_x are the same - test_train_covar is a LowRankRootAddedDiagLinearOperator
        elif isinstance(test_train_covar, LowRankRootAddedDiagLinearOperator):
            L = test_train_covar._linear_op.root.to_dense()
        else:
            # We should not hit this point of the code - this is to catch potential bugs in QPyTorch
            raise ValueError(
                "Expected SQEPR output to be a MatmulLinearOperator or AddedDiagLinearOperator. "
                f"Got {test_train_covar.__class__.__name__} instead. "
                "This is likely a bug in QPyTorch."
            )

        res = test_test_covar - MatmulLinearOperator(L, covar_cache @ L.mT)
        return res

class SGPRPredictionStrategy(SQEPRPredictionStrategy):
    pass