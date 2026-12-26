#!/usr/bin/env python3

from __future__ import annotations

import math
import warnings
from numbers import Number
from typing import Optional, Tuple, Union

import torch
from linear_operator import to_dense, to_linear_operator
from linear_operator.operators import DiagLinearOperator, LinearOperator, RootLinearOperator
from torch import Tensor
from torch.distributions import MultivariateNormal as TMultivariateNormal
from torch.distributions.kl import register_kl
from torch.distributions.utils import _standard_normal, lazy_property

from gpytorch.distributions.distribution import Distribution

from .. import settings
from ..utils.warnings import NumericalWarning
from .qexponential import _ZERO_TILT_RHO
from .qexponential_mixing import QExponentialMixing, _as_power, _is_two, log_M


def _as_tilt(value: Union[Tensor, Number], like: Tensor) -> Tensor:
    """A tilt as a tensor on the device of `like` (a number in double precision; a tensor keeps its dtype and
    gradient)."""
    if isinstance(value, Tensor):
        return value if value.device == like.device else value.to(like.device)
    return torch.tensor(float(value), dtype=torch.float64, device=like.device)


def _same_tensor(a: Tensor, b: Tensor) -> bool:
    """`a` and `b` are the same tensor, or views of the same memory in the same layout."""
    return a is b or (
        a.dtype == b.dtype
        and a.device == b.device
        and a.shape == b.shape
        and a.stride() == b.stride()
        and a.data_ptr() == b.data_ptr()
    )


class MultivariateQExponential(TMultivariateNormal, Distribution):
    r"""
    Constructs a (consistent) multivariate q-exponential random variable :math:`\mathbf u\sim\mathrm{cq\text{-}ED}_N
    (\boldsymbol\mu,\mathbf C)`, defined as a Gaussian scale mixture

    .. math::

        \mathbf u = \boldsymbol\mu + \mathbf L\mathbf z/\sqrt{\xi}, \qquad \mathbf z\sim\mathcal N(\mathbf 0,
        \mathbf I_N),\quad \xi\sim F_q\ \perp\ \mathbf z,\qquad \mathbf L\mathbf L^\top=\mathbf C,

    where the mixing law :math:`F_q` (:class:`~qpytorch.distributions.QExponentialMixing`) does not depend on
    :math:`N`. Its density is

    .. math::

        p(\mathbf u;\boldsymbol\mu,\mathbf C) = (2\pi)^{-\frac N2}|\mathbf C|^{-\frac12} M_N(r), \qquad
        M_\nu(\rho)=\mathbb E_{F_q}\big[\xi^{\nu/2}e^{-\rho\xi/2}\big],\quad
        r = (\mathbf u-\boldsymbol\mu)^\top\mathbf C^{-1}(\mathbf u-\boldsymbol\mu),

    and for :math:`N=1` it is exactly the q-exponential density :math:`\propto e^{-|u-\mu|^q/(2C)^{q/2}}`.
    Unlike the legacy q-exponential distribution
    (:class:`qpytorch.legacy.distributions.MultivariateQExponential`, Li et al., 2023), this family is
    consistent (Kano, 1994): its marginals are again consistent q-exponential with the sub-matrices of
    :math:`\mathbf C`, so it defines a genuine stochastic process, the consistent Q-EP. It requires
    :math:`0<q\le 2`; :math:`q=2` is the Gaussian.

    The optional tilt :math:`(\nu,\rho)` replaces :math:`F_q` by
    :math:`F_q^{(\nu,\rho)}(d\xi)\propto\xi^{\nu/2}e^{-\rho\xi/2}F_q(d\xi)`. Conditionals of consistent
    q-exponential vectors are tilted: given :math:`d` observed coordinates with Mahalanobis distance :math:`r`,
    the remaining coordinates are :math:`\mathrm{cq\text{-}ED}(\boldsymbol\mu_{1\cdot2},\mathbf C_{11\cdot 2};
    \nu+d,\rho+r)`, which is how exact QEP posteriors are represented.

    As for the legacy distribution, `covariance_matrix`, `variance` and `stddev` refer to the scale matrix
    :math:`\mathbf C`. The covariance of :math:`\mathbf u` is :math:`\mathbb E[\xi^{-1}]\,\mathbf C`
    (:math:`\kappa_q\mathbf C` for the untilted law, :math:`\kappa_q=2^{2/q}\Gamma(3/q)/\Gamma(1/q)`);
    multiply by :attr:`rescalor` (the square root of :math:`\mathbb E[\xi^{-1}]`) to get standard deviations.

    :param mean: `... x N` mean of the QEP distribution.
    :param covariance_matrix: `... x N x N` (scale) covariance matrix of the QEP distribution.
    :param power: (scalar) power :math:`q\in(0,2]` of the QEP distribution. (Default: 2.)
    :param nu: Tilt :math:`\nu` of the mixing law, a scalar or a tensor of the batch shape. (Default: 0.)
    :param rho: Tilt :math:`\rho\ge0` of the mixing law, a scalar or a tensor of the batch shape. (Default: 0.)
    :param validate_args: If True, validate `mean` and `covariance_matrix` arguments. (Default: False.)
    :param mixing: The mixing law (:class:`~qpytorch.distributions.QExponentialMixing`), e.g. the :attr:`mixing` of
        another distribution, in place of `power`, `nu` and `rho`. It is used as it is (with its quadrature, computed
        once for all the distributions that use it) if its tilt is scalar or has the batch shape of this
        distribution; otherwise a law with its power and tilt is built. (Default: None.)

    :ivar torch.Size base_sample_shape: The shape of a base sample (without
        batching) that is used to generate a single sample.
    :ivar torch.Tensor covariance_matrix: The (scale) covariance matrix, as a dense :class:`torch.Tensor`
    :ivar ~linear_operator.LinearOperator lazy_covariance_matrix: The (scale) covariance matrix, represented
        as a :class:`~linear_operator.LinearOperator`.
    :ivar torch.Tensor mean: The mean.
    :ivar torch.Tensor stddev: The square root of the diagonal of the scale matrix.
    :ivar torch.Tensor variance: The diagonal of the scale matrix.
    :ivar ~qpytorch.distributions.QExponentialMixing mixing: The (tilted) mixing law of :math:`\xi`.
    """

    def __init__(
        self,
        mean: Tensor,
        covariance_matrix: Union[Tensor, LinearOperator],
        power: Union[Tensor, Number] = torch.tensor(2.0),
        nu: Union[Tensor, Number] = 0.0,
        rho: Union[Tensor, Number] = 0.0,
        validate_args: bool = False,
        mixing: Optional[QExponentialMixing] = None,
    ):
        if mixing is not None:
            if not isinstance(mixing, QExponentialMixing):
                raise TypeError(f"mixing must be a QExponentialMixing, not {type(mixing).__name__}.")
            power, nu, rho = mixing.power, mixing.nu, mixing.rho
        self._islazy = isinstance(mean, LinearOperator) or isinstance(covariance_matrix, LinearOperator)
        if self._islazy:
            if validate_args:
                ms = mean.size(-1)
                cs1 = covariance_matrix.size(-1)
                cs2 = covariance_matrix.size(-2)
                if not (ms == cs1 and ms == cs2):
                    raise ValueError(f"Wrong shapes in {self._repr_sizes(mean, covariance_matrix)}")
            self.loc = mean
            self._covar = covariance_matrix
            self.__unbroadcasted_scale_tril = None
            self._validate_args = validate_args
            batch_shape = torch.broadcast_shapes(self.loc.shape[:-1], covariance_matrix.shape[:-2])

            event_shape = self.loc.shape[-1:]

            # TODO: Integrate argument validation for LinearOperators into torch.distribution validation logic
            super(TMultivariateNormal, self).__init__(batch_shape, event_shape, validate_args=False)
        else:
            super().__init__(loc=mean, covariance_matrix=covariance_matrix, validate_args=validate_args)
        self._mixing = None
        self._power = power
        self._set_tilt(nu, rho)
        if mixing is not None and _same_tensor(self._nu, mixing.nu) and _same_tensor(self._rho, mixing.rho):
            self._mixing = mixing

    # ------------------------------------------------------------------------------------------------ mixing law
    def _set_tilt(self, nu, rho) -> None:
        like = self.loc
        nu, rho = _as_tilt(nu, like), _as_tilt(rho, like)
        # keep scalar tilts 0-dimensional; otherwise broadcast them to the batch shape
        if nu.numel() == 1 and rho.numel() == 1:
            nu, rho = nu.reshape(()), rho.reshape(())
        else:
            shape = torch.broadcast_shapes(nu.shape, rho.shape, self.batch_shape)
            nu, rho = nu.expand(shape), rho.expand(shape)
        self._nu, self._rho = nu, rho
        self._mixing = None

    @property
    def power(self) -> Tensor:
        return self._power

    @power.setter
    def power(self, value) -> None:
        self._power = value
        self._mixing = None

    @property
    def nu(self) -> Tensor:
        return self._nu

    @nu.setter
    def nu(self, value) -> None:
        self._set_tilt(value, self._rho)

    @property
    def rho(self) -> Tensor:
        return self._rho

    @rho.setter
    def rho(self, value) -> None:
        self._set_tilt(self._nu, value)

    @property
    def mixing(self) -> QExponentialMixing:
        r"""The (tilted) mixing law :math:`F_q^{(\nu,\rho)}` of the precision :math:`\xi`."""
        if self._mixing is None:
            self._mixing = QExponentialMixing(self.power, self.nu, self.rho)
        return self._mixing

    def _share_mixing(self, other: "MultivariateQExponential") -> None:
        r"""
        Use the mixing law of `other`, a distribution built from the same power and tilt (the same tensors, or views of
        them), so that the quadrature of the mixing law is computed once for both (e.g. a variational distribution
        :math:`q(\mathbf u)` and its predictive distribution). Nothing changes if they differ.
        """
        if self.power is other.power and _same_tensor(self.nu, other.nu) and _same_tensor(self.rho, other.rho):
            self._mixing = other.mixing

    @property
    def is_gaussian(self) -> bool:
        """True if the power is 2 (then the distribution is Gaussian, whatever the tilt)."""
        return _is_two(_as_power(self.power))

    @property
    def mixing_kwargs(self) -> dict:
        """The keyword arguments that define the mixing law: power, nu and rho."""
        return {"power": self.power, "nu": self.nu, "rho": self.rho}

    def _batch_tilt(self, idx) -> Tuple[Tensor, Tensor]:
        """The tilt of a distribution whose batch is indexed by idx."""
        if self.nu.dim() == 0:
            return self.nu, self.rho
        return self.nu[idx], self.rho[idx]

    def _event_unsqueeze(self, x: Tensor) -> Tensor:
        """Reshape a tensor of the shape of the mixing batch so that it broadcasts against `... x event_shape`."""
        return x.reshape(*x.shape, *(1 for _ in self.event_shape))

    # ------------------------------------------------------------------------------------------------ basic
    def _extended_shape(self, sample_shape: torch.Size = torch.Size()) -> torch.Size:
        """
        Returns the size of the sample returned by the distribution, given
        a `sample_shape`. Note, that the batch and event shapes of a distribution
        instance are fixed at the time of construction. If this is empty, the
        returned shape is upcast to (1,).

        :param sample_shape: the size of the sample to be drawn.
        """
        if not isinstance(sample_shape, torch.Size):
            sample_shape = torch.Size(sample_shape)
        return sample_shape + self._batch_shape + self.base_sample_shape

    @staticmethod
    def _repr_sizes(mean: Tensor, covariance_matrix: Union[Tensor, LinearOperator]) -> str:
        return f"MultivariateQExponential(loc: {mean.size()}, scale: {covariance_matrix.size()})"

    @property
    def _unbroadcasted_scale_tril(self) -> Tensor:
        if self.islazy and self.__unbroadcasted_scale_tril is None:
            # cache root decoposition
            ust = to_dense(self.lazy_covariance_matrix.cholesky())
            self.__unbroadcasted_scale_tril = ust
        return self.__unbroadcasted_scale_tril

    @_unbroadcasted_scale_tril.setter
    def _unbroadcasted_scale_tril(self, ust: Tensor):
        if self.islazy:
            raise NotImplementedError("Cannot set _unbroadcasted_scale_tril for lazy QEP distributions")
        else:
            self.__unbroadcasted_scale_tril = ust

    def add_jitter(self, noise: float = 1e-4) -> MultivariateQExponential:
        r"""
        Adds a small constant diagonal to the QEP (scale) covariance matrix for numerical stability.

        :param noise: The size of the constant diagonal.
        """
        return self.__class__(self.mean, self.lazy_covariance_matrix.add_jitter(noise), **self.mixing_kwargs)

    @property
    def base_sample_shape(self) -> torch.Size:
        base_sample_shape = self.event_shape
        if isinstance(self.lazy_covariance_matrix, RootLinearOperator):
            base_sample_shape = self.lazy_covariance_matrix.root.shape[-1:]

        return base_sample_shape

    @lazy_property
    def covariance_matrix(self) -> Tensor:
        if self.islazy:
            return self._covar.to_dense()
        else:
            return super().covariance_matrix

    @property
    def rescalor(self) -> Tensor:
        r"""
        :math:`\sqrt{\mathbb E[\xi^{-1}]}` (:math:`\sqrt{\kappa_q}` for the untilted law): the factor between the
        standard deviations of :math:`\mathbf u` and the square roots of the diagonal of the scale matrix.
        Its shape broadcasts against `... x event_shape`.
        """
        if self.is_gaussian:
            return torch.ones((), dtype=self.loc.dtype, device=self.loc.device)
        return self._event_unsqueeze(self.mixing.mean_inverse.sqrt().to(device=self.loc.device, dtype=self.loc.dtype))

    def confidence_region(self, rescale: bool = False) -> Tuple[Tensor, Tensor]:
        """
        Returns 2 standard deviations above and below the mean.

        :param rescale: If True, use the standard deviations of the distribution; otherwise use the square roots
            of the diagonal of the scale matrix (the default, as for the legacy distribution).
        :return: Pair of tensors of size `... x N`, where N is the
            dimensionality of the random variable. The first (second) Tensor is the
            lower (upper) end of the confidence region.
        """
        std2 = self.stddev.mul(2)
        if rescale:
            std2 = std2.mul(self.rescalor)
        mean = self.mean
        return mean.sub(std2), mean.add(std2)

    def expand(self, batch_size: torch.Size) -> MultivariateQExponential:
        r"""
        See :py:meth:`torch.distributions.Distribution.expand
        <torch.distributions.distribution.Distribution.expand>`.
        """
        # NOTE: Pyro may call this method with list[int] instead of torch.Size.
        batch_size = torch.Size(batch_size)
        new_loc = self.loc.expand(batch_size + self.loc.shape[-1:])
        nu, rho = self.nu, self.rho
        if nu.dim() > 0:
            nu, rho = nu.expand(batch_size), rho.expand(batch_size)
        if self.islazy:
            new_covar = self._covar.expand(batch_size + self._covar.shape[-2:])
            new = self.__class__(mean=new_loc, covariance_matrix=new_covar, power=self.power, nu=nu, rho=rho)
            if self.__unbroadcasted_scale_tril is not None:
                # Reuse the scale tril if available.
                new.__unbroadcasted_scale_tril = self.__unbroadcasted_scale_tril.expand(
                    batch_size + self.__unbroadcasted_scale_tril.shape[-2:]
                )
        else:
            # Non-lazy QEP is represented using scale_tril in PyTorch.
            # Constructing it from scale_tril will avoid unnecessary computation.
            # Initialize using  __new__, so that we can skip __init__ and use scale_tril.
            new = self.__new__(type(self))
            new._islazy = False
            new_scale_tril = self.__unbroadcasted_scale_tril.expand(
                batch_size + self.__unbroadcasted_scale_tril.shape[-2:]
            )
            super(MultivariateQExponential, new).__init__(loc=new_loc, scale_tril=new_scale_tril)
            new._mixing = None
            new._power = self.power
            new._set_tilt(nu, rho)
            # Set the covar matrix, since it is always available for QPyTorch QEP.
            new.covariance_matrix = self.covariance_matrix.expand(batch_size + self.covariance_matrix.shape[-2:])
        return new

    def unsqueeze(self, dim: int) -> MultivariateQExponential:
        r"""
        Constructs a new MultivariateQExponential with the batch shape unsqueezed
        by the given dimension.
        For example, if `self.batch_shape = torch.Size([2, 3])` and `dim = 0`, then
        the returned MultivariateQExponential will have `batch_shape = torch.Size([1, 2, 3])`.
        If `dim = -1`, then the returned MultivariateQExponential will have
        `batch_shape = torch.Size([2, 3, 1])`.
        """
        if dim > len(self.batch_shape) or dim < -len(self.batch_shape) - 1:
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                f"[{-len(self.batch_shape) - 1}, {len(self.batch_shape)}], but got {dim})."
            )
        if dim < 0:
            # If dim is negative, get the positive equivalent.
            dim = len(self.batch_shape) + dim + 1

        new_loc = self.loc.unsqueeze(dim)
        nu, rho = self.nu, self.rho
        if nu.dim() > 0:
            nu, rho = nu.unsqueeze(dim), rho.unsqueeze(dim)
        if self.islazy:
            new_covar = self._covar.unsqueeze(dim)
            new = self.__class__(mean=new_loc, covariance_matrix=new_covar, power=self.power, nu=nu, rho=rho)
            if self.__unbroadcasted_scale_tril is not None:
                # Reuse the scale tril if available.
                new.__unbroadcasted_scale_tril = self.__unbroadcasted_scale_tril.unsqueeze(dim)
        else:
            # Non-lazy QEP is represented using scale_tril in PyTorch.
            # Constructing it from scale_tril will avoid unnecessary computation.
            # Initialize using  __new__, so that we can skip __init__ and use scale_tril.
            new = self.__new__(type(self))
            new._islazy = False
            new_scale_tril = self.__unbroadcasted_scale_tril.unsqueeze(dim)
            super(MultivariateQExponential, new).__init__(loc=new_loc, scale_tril=new_scale_tril)
            new._mixing = None
            new._power = self.power
            new._set_tilt(nu, rho)
            # Set the covar matrix, since it is always available for QPyTorch QEP.
            new.covariance_matrix = self.covariance_matrix.unsqueeze(dim)
        return new

    # ------------------------------------------------------------------------------------------------ sampling
    def sample_mixing(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        r"""
        Draws the precision :math:`\xi`, one for each sample and each batch element (shared across the event
        dimensions). Reparameterized (implicit gradients on the quadrature grid) when the power or the tilt
        requires a gradient, exact otherwise.

        :return: A `*sample_shape x *batch_shape` tensor.
        """
        shape = torch.Size(sample_shape) + self.batch_shape
        if self.is_gaussian:
            return torch.ones(shape, dtype=self.loc.dtype, device=self.loc.device)
        mixing = self.mixing
        if mixing.batch_shape == torch.Size():
            xi = mixing.rsample(shape)
        else:
            xi = mixing.expand(self.batch_shape).rsample(torch.Size(sample_shape))
        return xi.to(device=self.loc.device, dtype=self.loc.dtype)

    def get_base_samples(
        self, sample_shape: torch.Size = torch.Size(), rescale: bool = False, mixing_samples: Optional[Tensor] = None
    ) -> Tensor:
        r"""
        Returns standard (zero mean, identity scale) consistent q-exponential samples
        :math:`\mathbf z/\sqrt{\xi}` with the mixing law of this distribution, to be used with
        :py:meth:`MultivariateQExponential.rsample(base_samples=base_samples)
        <qpytorch.distributions.MultivariateQExponential.rsample>`. Their coordinates are marginally identical
        but uncorrelated (m.i.u.), not independent (they share :math:`\xi`).

        :param sample_shape: The number of samples to generate. (Default: `torch.Size([])`.)
        :param rescale: If True, divide by :attr:`rescalor` so that the samples have unit variance.
        :param mixing_samples: Optional `*sample_shape x *batch_shape` draws of :math:`\xi` to use.
        :return: A `*sample_shape x *batch_shape x N` tensor of m.i.u. standard q-exponential samples.
        """
        shape = self._extended_shape(sample_shape)
        base_samples = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        if mixing_samples is None:
            mixing_samples = self.sample_mixing(sample_shape)
        mixing_samples = mixing_samples.to(device=base_samples.device, dtype=base_samples.dtype)
        base_samples = base_samples / self._event_unsqueeze(mixing_samples).sqrt()
        if rescale:
            base_samples = base_samples / self.rescalor
        return base_samples

    @lazy_property
    def lazy_covariance_matrix(self) -> LinearOperator:
        if self.islazy:
            return self._covar
        else:
            return to_linear_operator(super().covariance_matrix)

    def _inv_quad_logdet(self, diff: Tensor) -> Tuple[Tensor, Tensor]:
        covar = self.lazy_covariance_matrix
        # Repeat the covar to match the batch shape of diff
        if diff.shape[:-1] != covar.batch_shape:
            if len(diff.shape[:-1]) < len(covar.batch_shape):
                diff = diff.expand(covar.shape[:-1])
            else:
                padded_batch_shape = (*(1 for _ in range(diff.dim() + 1 - covar.dim())), *covar.batch_shape)
                covar = covar.repeat(
                    *(diff_size // covar_size for diff_size, covar_size in zip(diff.shape[:-1], padded_batch_shape)),
                    1,
                    1,
                )
        if settings.fast_computations.log_prob.off():
            chol = torch.linalg.cholesky(to_dense(covar))
            solve = torch.linalg.solve_triangular(chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
            inv_quad = solve.square().sum(-1)
            logdet = 2.0 * torch.diagonal(chol, dim1=-2, dim2=-1).log().sum(-1)
            return inv_quad, logdet
        covar = covar.evaluate_kernel()
        return covar.inv_quad_logdet(inv_quad_rhs=diff.unsqueeze(-1), logdet=True)

    def log_prob(self, value: Tensor) -> Tensor:
        r"""
        :math:`\log p(\mathbf u)=-\frac N2\log 2\pi-\frac12\log|\mathbf C|+\log M_{\nu+N}(\rho+r)-\log M_\nu(\rho)`,
        computed by one-dimensional quadrature over the mixing law (in closed form for :math:`q=2`).
        See :py:meth:`torch.distributions.Distribution.log_prob
        <torch.distributions.distribution.Distribution.log_prob>`.
        """
        if self._validate_args:
            self._validate_sample(value)

        diff = value - self.loc
        if diff.size(-1) == 0:  # an empty event (every coordinate masked out): its log density is 0
            shape = torch.broadcast_shapes(diff.shape[:-1], self.batch_shape)
            return diff.new_zeros(shape) + 0.0 * (diff.sum(-1) + self.loc.sum(-1))
        inv_quad, logdet = self._inv_quad_logdet(diff)
        d = diff.size(-1)
        res = -0.5 * (logdet + d * math.log(2 * math.pi))
        if self.is_gaussian:
            return res - 0.5 * inv_quad
        mixing = self.mixing
        log_ratio = log_M(self.power, self.nu + d, self.rho + inv_quad) - mixing.log_normalizer()
        return res + log_ratio.to(res.dtype)

    def entropy(self, num_nodes: int = 24) -> Tensor:
        r"""
        :math:`H(\mathbf u)=\frac12\log|2\pi\mathbf C|-\mathbb E\log M_{\nu+N}(\rho+r)+\log M_\nu(\rho)`, where
        :math:`r=R/\xi` with :math:`R\sim\chi^2_N` and :math:`\xi\sim F_q^{(\nu,\rho)}`, computed by a product
        Gauss rule with `num_nodes` nodes in each variable.
        See :py:meth:`torch.distributions.Distribution.entropy
        <torch.distributions.distribution.Distribution.entropy>`.
        """
        d = self._event_shape.numel()
        logdet = self.lazy_covariance_matrix.logdet()
        res = 0.5 * (d * math.log(2 * math.pi) + logdet)
        if self.is_gaussian:
            return res + 0.5 * d
        rho = self.rho
        if rho.requires_grad and torch.is_grad_enabled() and bool((rho.detach() == 0).any()):
            # the derivatives of a Gauss rule in log(xi) are not defined at rho = 0 (the moments of log(xi) have
            # unbounded derivatives in rho there): the value at rho = 0, the derivatives at rho = 1e-8 (an
            # approximation of the right derivative)
            with torch.no_grad():
                value = self._entropy_terms(num_nodes, d, self.mixing, rho)
            shifted = rho + _ZERO_TILT_RHO * (rho.detach() == 0)
            terms = self._entropy_terms(num_nodes, d, QExponentialMixing(self.power, self.nu, shifted), shifted)
            terms = terms + (value - terms).detach()
        else:
            terms = self._entropy_terms(num_nodes, d, self.mixing, rho)
        return res + terms.to(res.dtype)

    def _entropy_terms(self, num_nodes: int, d: int, mixing: QExponentialMixing, rho: Tensor) -> Tensor:
        r""":math:`\log M_\nu(\rho)-\mathbb E\log M_{\nu+N}(\rho+r)` of :meth:`entropy` (double precision)."""
        from scipy.special import roots_genlaguerre, roots_hermite

        xi, log_w = mixing.gauss_rule(num_nodes)  # mix_batch x K
        if d <= 400:
            x, w = roots_genlaguerre(num_nodes, d / 2.0 - 1.0)  # R/2 ~ Gamma(d/2)
            R = torch.as_tensor(2.0 * x, dtype=torch.float64)
            log_wR = torch.as_tensor(math.log(1.0) + torch.log(torch.as_tensor(w)).numpy() - math.lgamma(d / 2.0))
        else:
            x, w = roots_hermite(num_nodes)  # normal approximation of the chi-square
            R = torch.as_tensor(d + math.sqrt(4.0 * d) * x, dtype=torch.float64).clamp_min(1e-8)
            log_wR = torch.log(torch.as_tensor(w / math.sqrt(math.pi), dtype=torch.float64))
        R, log_wR = R.to(xi.device), log_wR.to(xi.device)
        nu = self.nu.to(torch.float64).unsqueeze(-1).unsqueeze(-1)
        rho = rho.to(torch.float64).unsqueeze(-1).unsqueeze(-1)
        r = R / xi.to(torch.float64).unsqueeze(-1)  # mix_batch x K x G
        lm = log_M(self.power, nu + d, rho + r)
        w = torch.exp(log_w.to(torch.float64).unsqueeze(-1) + log_wR)
        e_lm = (w * lm).sum((-1, -2))
        return mixing.log_normalizer().to(torch.float64) - e_lm

    def zero_mean_qep_samples(
        self,
        op: LinearOperator,
        num_samples: int,
        rescale: bool = False,
        mixing_samples: Optional[Tensor] = None,
        **kwargs,
    ) -> Tensor:
        r"""
        Assumes that the LinearOpeator :math:`\mathbf A` is a (scale) covariance
        matrix, or a batch of covariance matrices.
        Returns samples from a zero-mean QEP, defined by :math:`\mathcal Q( \mathbf 0, \mathbf A)` with the mixing
        law of this distribution.

        :param num_samples: Number of samples to draw.
        :param rescale: If True, divide the samples by :attr:`rescalor`.
        :param mixing_samples: Optional `num_samples x *batch_shape` draws of :math:`\xi` to use.
        :return: Samples from QEP :math:`\mathcal Q( \mathbf 0, \mathbf A)`.
        """
        from linear_operator.utils.contour_integral_quad import contour_integral_quad

        if mixing_samples is None:
            mixing_samples = self.sample_mixing(torch.Size([num_samples]))
        mixing_samples = mixing_samples.to(device=self.loc.device)
        if settings.ciq_samples.on():
            base_samples = _standard_normal(
                torch.Size([num_samples]) + self._batch_shape + self.base_sample_shape,
                dtype=self.loc.dtype,
                device=self.loc.device,
            )
            if len(self.event_shape) == 2:  # multitask case
                if not self._interleaved:
                    base_samples = base_samples.transpose(-1, -2)
                base_samples = base_samples.reshape(base_samples.shape[:-2] + op.shape[-1:])
            base_samples = base_samples.unsqueeze(-1)
            solves, weights, _, _ = contour_integral_quad(
                op.evaluate_kernel(),
                base_samples,
                inverse=False,
                num_contour_quadrature=settings.num_contour_quadrature.value(),
            )
            samples = (solves * weights).sum(0).squeeze(-1)
        else:
            if op.size()[-2:] == torch.Size([1, 1]):
                covar_root = op.to_dense().sqrt()
            else:
                covar_root = op.root_decomposition().root

            base_samples = _standard_normal(
                torch.Size([num_samples]) + op.shape[:-2] + covar_root.shape[-1:],
                dtype=self.loc.dtype,
                device=self.loc.device,
            )
            base_samples = base_samples.permute(*range(1, base_samples.dim()), 0)
            samples = covar_root.matmul(base_samples).permute(-1, *range(base_samples.dim() - 1)).contiguous()
        # divide each sample (and batch element) by the square root of its own xi
        batch_dims = mixing_samples.dim() - 1
        if samples.dim() - 2 < batch_dims:
            samples = samples.reshape(
                samples.shape[0], *(1 for _ in range(batch_dims - samples.dim() + 2)), *samples.shape[1:]
            )
        samples = samples / mixing_samples.to(samples.dtype).unsqueeze(-1).sqrt()
        if rescale:
            samples = samples / self._flat_rescalor()
        return samples

    def _flat_rescalor(self) -> Tensor:
        """The rescalor, shaped to broadcast against `... x N` with the event dimensions flattened."""
        rescalor = self.rescalor
        if rescalor.dim() == 0:
            return rescalor
        return rescalor.reshape(*rescalor.shape[: rescalor.dim() - len(self.event_shape)], 1)

    def rsample(
        self,
        sample_shape: torch.Size = torch.Size(),
        base_samples: Optional[Tensor] = None,
        rescale: bool = False,
        **kwargs,
    ) -> Tensor:
        r"""
        Generates a `sample_shape` shaped reparameterized sample or `sample_shape`
        shaped batch of reparameterized samples if the distribution parameters
        are batched.

        For the MultivariateQExponential distribution, this is accomplished through:

        .. math::
            \boldsymbol \mu + \mathbf L \boldsymbol \epsilon, \qquad \boldsymbol\epsilon=\mathbf z/\sqrt\xi,

        where :math:`\boldsymbol \mu \in \mathcal R^N` is the QEP mean,
        :math:`\mathbf L \in \mathcal R^{N \times N}` is a "root" of the
        (scale) covariance matrix :math:`\mathbf C` (i.e. :math:`\mathbf L \mathbf
        L^\top = \mathbf C`), and :math:`\boldsymbol \epsilon \in \mathcal R^N` is a
        vector of m.i.u. standard consistent q-exponential random variables.

        :param sample_shape: The number of samples to generate. (Default: `torch.Size([])`.)
        :param base_samples: The `*sample_shape x *batch_shape x N` tensor of
            m.i.u. standard q-exponential samples (see :meth:`get_base_samples`) to
            reparameterize. (Default: None.)
        :param rescale: If True (and no base samples are given), divide by :attr:`rescalor` so that the
            samples have covariance :math:`\mathbf C`.
        :return: A `*sample_shape x *batch_shape x N` tensor of m.i.u. reparameterized samples.
        """
        covar = self.lazy_covariance_matrix
        # the mean broadcast to the batch shape (a batch of covariances may share one mean)
        loc = self.loc
        loc = loc.expand(*torch.broadcast_shapes(loc.shape[:-1], covar.shape[:-2]), loc.shape[-1])
        if base_samples is None:
            # Create some samples
            sample_shape = torch.Size(sample_shape)
            num_samples = sample_shape.numel() or 1
            mixing_samples = kwargs.pop("mixing_samples", None)
            if mixing_samples is not None:
                mixing_samples = mixing_samples.reshape(num_samples, *self.batch_shape)
            res = self.zero_mean_qep_samples(
                covar, num_samples, rescale=rescale, mixing_samples=mixing_samples, **kwargs
            )
            res = res + loc.unsqueeze(0)
            res = res.view(sample_shape + loc.shape)

        else:
            covar_root = covar.root_decomposition().root

            # Make sure that the base samples agree with the distribution
            if (
                loc.shape != base_samples.shape[-loc.dim() :]
                and covar_root.shape[-1] < base_samples.shape[-1]
            ):
                raise RuntimeError(
                    "The size of base_samples (minus sample shape dimensions) should agree with the size "
                    "of loc. Expected ...{} but got {}".format(loc.shape, base_samples.shape)
                )

            # Determine what the appropriate sample_shape parameter is
            sample_shape = base_samples.shape[: base_samples.dim() - loc.dim()]

            # Reshape samples to be batch_size x num_dim x num_samples
            # or num_bim x num_samples
            base_samples = base_samples.view(-1, *loc.shape[:-1], covar_root.shape[-1])
            base_samples = base_samples.permute(*range(1, loc.dim() + 1), 0)

            # Now reparameterize those base samples
            # If necessary, adjust base_samples for rank of root decomposition
            if covar_root.shape[-1] < base_samples.shape[-2]:
                base_samples = base_samples[..., : covar_root.shape[-1], :]
            elif covar_root.shape[-1] > base_samples.shape[-2]:
                covar_root = covar_root.transpose(-2, -1)
            res = covar_root.matmul(base_samples) + loc.unsqueeze(-1)

            # Permute and reshape new samples to be original size
            res = res.permute(-1, *range(loc.dim())).contiguous()
            res = res.view(sample_shape + loc.shape)

        return res

    def sample(
        self, sample_shape: torch.Size = torch.Size(), base_samples: Optional[Tensor] = None, **kwargs
    ) -> Tensor:
        r"""
        Generates a `sample_shape` shaped sample or `sample_shape`
        shaped batch of samples if the distribution parameters
        are batched.

        Note that these samples are not reparameterized and therefore cannot be backpropagated through.

        :param sample_shape: The number of samples to generate. (Default: `torch.Size([])`.)
        :param base_samples: The `*sample_shape x *batch_shape x N` tensor of
            m.i.u. standard q-exponential samples to
            reparameterize. (Default: None.)
        :return: A `*sample_shape x *batch_shape x N` tensor of m.i.u. samples.
        """
        with torch.no_grad():
            return self.rsample(sample_shape=sample_shape, base_samples=base_samples, **kwargs)

    @property
    def stddev(self) -> Tensor:
        # self.variance is guaranteed to be positive, because we do clamping.
        return self.variance.sqrt()

    def to_data_uncorrelated_dist(self) -> MultivariateQExponential:
        """
        Convert a `... x N` QEP distribution into a QEP distribution with a diagonal (scale) covariance.
        This throws away all covariance information; the coordinates of the result are marginally identical
        but uncorrelated (m.i.u.): they share the mixing variable.

        :returns: A (data-uncorrelated) QEP distribution with batch shape `*batch_shape` and event shape `N`.
        """
        new_cov = DiagLinearOperator(self.lazy_covariance_matrix.diagonal(dim1=-1, dim2=-2))
        return self.__class__(mean=self.mean, covariance_matrix=new_cov, **self.mixing_kwargs)

    to_data_independent_dist = to_data_uncorrelated_dist  # alias to the same function with a more appropriate name

    def to_marginal_dist(self):
        r"""
        The univariate marginals: a :class:`~qpytorch.distributions.QExponential` with batch shape
        `*batch_shape x N` and the mixing law of this distribution.
        """
        from .qexponential import QExponential

        nu, rho = self.nu, self.rho
        if nu.dim() > 0:
            nu, rho = self._event_unsqueeze(nu), self._event_unsqueeze(rho)
        return QExponential(self.mean, self.stddev, self.power, nu=nu, rho=rho)

    @property
    def variance(self) -> Tensor:
        if self.islazy:
            # overwrite this since torch uses unbroadcasted_scale_tril for this
            diag = self.lazy_covariance_matrix.diagonal(dim1=-1, dim2=-2)
            diag = diag.view(diag.shape[:-1] + self._event_shape)
            variance = diag.expand(self._batch_shape + self._event_shape)
        else:
            variance = super().variance

        # Check to make sure that variance isn't lower than minimum allowed value (default 1e-6).
        # This ensures that all variances are positive
        min_variance = settings.min_variance.value(variance.dtype)
        if variance.lt(min_variance).any():
            warnings.warn(
                f"Negative variance values detected. "
                "This is likely due to numerical instabilities. "
                f"Rounding negative variances up to {min_variance}.",
                NumericalWarning,
            )
            variance = variance.clamp_min(min_variance)
        return variance

    def __add__(self, other: MultivariateQExponential) -> MultivariateQExponential:
        r"""
        Sum of two QEP distributions that share the mixing variable :math:`\xi` (so the result is again a
        consistent QEP with the sum of the means and of the scale matrices), or shift by a constant.
        """
        if isinstance(other, MultivariateQExponential):
            return self.__class__(
                mean=self.mean + other.mean,
                covariance_matrix=(self.lazy_covariance_matrix + other.lazy_covariance_matrix),
                **self.mixing_kwargs,
            )
        elif isinstance(other, int) or isinstance(other, float):
            return self.__class__(self.mean + other, self.lazy_covariance_matrix, **self.mixing_kwargs)
        else:
            raise RuntimeError("Unsupported type {} for addition w/ MultivariateQExponential".format(type(other)))

    def __getitem__(self, idx) -> MultivariateQExponential:
        r"""
        Constructs a new MultivariateQExponential that represents a random variable
        modified by an indexing operation.

        The mean and covariance matrix arguments are indexed accordingly.

        :param idx: Index to apply to the mean. The covariance matrix is indexed accordingly.
        """

        if not isinstance(idx, tuple):
            idx = (idx,)
        if len(idx) > self.mean.dim() and Ellipsis in idx:
            idx = tuple(i for i in idx if i != Ellipsis)
            if len(idx) < self.mean.dim():
                raise IndexError("Multiple ambiguous ellipsis in index!")

        rest_idx = idx[:-1]
        last_idx = idx[-1]
        new_mean = self.mean[idx]

        if len(idx) <= self.mean.dim() - 1 and (Ellipsis not in rest_idx):
            # We are only indexing the batch dimensions in this case
            new_cov = self.lazy_covariance_matrix[idx]
            nu, rho = self._batch_tilt(idx)
        elif len(idx) > self.mean.dim():
            raise IndexError(f"Index {idx} has too many dimensions")
        else:
            nu, rho = self._batch_tilt(rest_idx) if Ellipsis not in rest_idx else (self.nu, self.rho)
            # In this case we know last_idx corresponds to the last dimension
            # of mean and the last two dimensions of lazy_covariance_matrix
            if isinstance(last_idx, int):
                new_cov = DiagLinearOperator(
                    self.lazy_covariance_matrix.diagonal(dim1=-1, dim2=-2)[(*rest_idx, last_idx)]
                )
                if nu.dim() > 0:  # the event dimension was removed and becomes a trailing batch dimension
                    nu, rho = nu.unsqueeze(-1), rho.unsqueeze(-1)
            elif isinstance(last_idx, slice):
                new_cov = self.lazy_covariance_matrix[(*rest_idx, last_idx, last_idx)]
            elif last_idx is (...):
                new_cov = self.lazy_covariance_matrix[rest_idx]
            else:
                new_cov = self.lazy_covariance_matrix[(*rest_idx, last_idx, slice(None, None, None))][..., last_idx]
        return self.__class__(mean=new_mean, covariance_matrix=new_cov, power=self.power, nu=nu, rho=rho)

    def __mul__(self, other: Number) -> MultivariateQExponential:
        if not (isinstance(other, int) or isinstance(other, float)):
            raise RuntimeError("Can only multiply by scalars")
        if other == 1:
            return self
        return self.__class__(
            mean=self.mean * other, covariance_matrix=self.lazy_covariance_matrix * (other**2), **self.mixing_kwargs
        )

    def __radd__(self, other: MultivariateQExponential) -> MultivariateQExponential:
        if other == 0:
            return self
        return self.__add__(other)

    def __truediv__(self, other: Number) -> MultivariateQExponential:
        return self.__mul__(1.0 / other)


@register_kl(MultivariateQExponential, MultivariateQExponential)
def kl_qep_qep(p_dist: MultivariateQExponential, q_dist: MultivariateQExponential) -> Tensor:
    r"""
    KL divergence between two consistent QEP distributions with the same power, for the joint laws of
    :math:`(\mathbf u,\xi)` under the shared-mixing coupling :math:`\mathbf u|\xi\sim\mathcal N(\boldsymbol\mu,
    \mathbf C/\xi)`:

    .. math::

        \mathrm{KL}\big(F^{(\nu_p,\rho_p)}\Vert F^{(\nu_q,\rho_q)}\big)
        + \frac12\Big[\mathrm{tr}(\mathbf C_q^{-1}\mathbf C_p)-N+\log\frac{|\mathbf C_q|}{|\mathbf C_p|}\Big]
        + \frac{\mathbb E_p[\xi]}2(\boldsymbol\mu_p-\boldsymbol\mu_q)^\top\mathbf C_q^{-1}(\boldsymbol\mu_p-\boldsymbol\mu_q).

    It is an upper bound of the KL divergence between the marginal laws of :math:`\mathbf u` (equal to it for
    :math:`q=2`), so variational objectives built with it remain lower bounds; it is the KL term of the
    augmented variational family :math:`q(\mathbf u,\xi)=q(\xi)\,\mathcal N(\mathbf m,\mathbf S/\xi)`.
    """
    output_shape = torch.broadcast_shapes(p_dist.batch_shape, q_dist.batch_shape)
    if output_shape != p_dist.batch_shape:
        p_dist = p_dist.expand(output_shape)
    if output_shape != q_dist.batch_shape:
        q_dist = q_dist.expand(output_shape)

    q_mean = q_dist.loc
    q_covar = q_dist.lazy_covariance_matrix

    p_mean = p_dist.loc
    p_covar = p_dist.lazy_covariance_matrix
    root_p_covar = p_covar.root_decomposition().root.to_dense()

    mean_diffs = p_mean - q_mean
    if isinstance(root_p_covar, LinearOperator):
        # right now this just catches if root_p_covar is a DiagLinearOperator,
        # but we may want to be smarter about this in the future
        root_p_covar = root_p_covar.to_dense()
    dim = float(mean_diffs.size(-1))
    inv_quad_rhs = torch.cat([mean_diffs.unsqueeze(-1), root_p_covar], -1)
    logdet_p_covar = p_covar.logdet()
    # one solve for the mean and the trace terms (the mean term is weighted by E[xi] below)
    inv_quad_terms, logdet_q_covar = q_covar.inv_quad_logdet(
        inv_quad_rhs=inv_quad_rhs, logdet=True, reduce_inv_quad=False
    )
    inv_quad, trace = inv_quad_terms[..., 0], inv_quad_terms[..., 1:].sum(-1)

    res = 0.5 * (trace - dim + logdet_q_covar - logdet_p_covar)
    if p_dist.is_gaussian and q_dist.is_gaussian:
        return res + 0.5 * inv_quad
    if not torch.equal(_as_power(p_dist.power).detach(), _as_power(q_dist.power).detach()):
        raise ValueError("The KL divergence between consistent QEPs with different powers is not supported.")
    from torch.distributions.kl import kl_divergence

    p_mix, q_mix = p_dist.mixing, q_dist.mixing
    e_xi = p_mix.mean.to(res.dtype)
    quad_term = torch.where(inv_quad == 0, torch.zeros_like(inv_quad), 0.5 * e_xi * inv_quad)
    return res + quad_term + kl_divergence(p_mix, q_mix).to(res.dtype)
