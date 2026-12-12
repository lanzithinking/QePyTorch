#!/usr/bin/env python3

r"""
The local (grouped) consistent q-exponential distribution: one mixing variable per group of coordinates.

A consistent q-exponential vector has a single mixing variable :math:`\xi`, which rescales all its coordinates
together. For a field expanded in a basis :math:`u=\mu+\sum_j w_j\psi_j` whose amplitude should adapt locally (edges
of an image, changes of volatility of a time series), the coefficients are partitioned into groups
:math:`g=1,\dots,G` that have mixing variables of their own,

.. math::

    \mathbf w_g\mid\xi_g\sim\mathcal N\big(\boldsymbol\mu_g,\operatorname{diag}(\boldsymbol\sigma_g^2)/\xi_g\big),
    \qquad \xi_g\overset{iid}\sim F_q,

that is, independent blocks :math:`\mathbf w_g\sim\mathrm{cq\text{-}ED}_{n_g}(\boldsymbol\mu_g,
\operatorname{diag}(\boldsymbol\sigma_g^2))` (local mixing, paragraph "Local mixing" of the consistent Q-EP
paper). A sum of independent consistent Q-EP fields is a valid process. One group gives the consistent
q-exponential distribution with a diagonal scale; one coordinate per group gives i.i.d. univariate q-exponential
coordinates (a Besov-type prior); groups in between let the amplitude follow the data locally while keeping the
dependence within a group. How to group: :mod:`qpytorch.utils.local_mixing` (windows in the physical domain,
frequency bands in the spectral domain, wavelet orientations).
"""

from __future__ import annotations

import math
from numbers import Number
from typing import Dict, Optional, Union

import numpy
import torch
from torch import Tensor
from torch.distributions import constraints
from torch.distributions.utils import _standard_normal

from gpytorch.distributions.distribution import Distribution

from .qexponential_mixing import (
    LogMTable,
    QExponentialMixing,
    _as_power,
    _check_power,
    _is_two,
    log_M,
    qexponential_kappa,
)


def group_index(groups: Union[Tensor, numpy.ndarray, list], device=None) -> Tensor:
    """Relabel group labels (any integers, one per coordinate) as 0, ..., G-1 (in increasing order of the labels)."""
    groups = torch.as_tensor(groups, device=device).reshape(-1)
    if groups.is_floating_point():
        raise ValueError("Group labels must be integers.")
    _, gid = torch.unique(groups, return_inverse=True)
    return gid.long()


class LocalQExponential(Distribution):
    r"""
    Local consistent q-exponential distribution of a vector :math:`\mathbf x\in\mathbb R^L` whose coordinates are
    partitioned into :math:`G` groups (`groups`: the group label of each coordinate):

    .. math::

        x_i=\mu_i+\sigma_i z_i/\sqrt{\xi_{g(i)}},\qquad z\sim\mathcal N(\mathbf 0,\mathbf I_L),\quad
        \xi_g\overset{iid}\sim F_q .

    Its density is

    .. math::

        \log p(\mathbf x)=\sum_{g=1}^G\Big[\log M_{n_g}(r_g)-\frac{n_g}2\log(2\pi)\Big]-\sum_i\log\sigma_i,\qquad
        r_g=\sum_{i\in g}\Big(\frac{x_i-\mu_i}{\sigma_i}\Big)^2,

    with :math:`M_\nu(\rho)=\mathbb E_{F_q}[\xi^{\nu/2}e^{-\rho\xi/2}]` looked up in tables
    (:class:`~qpytorch.distributions.qexponential_mixing.LogMTable`, one per distinct group size), or computed by
    quadrature (:func:`~qpytorch.distributions.qexponential_mixing.log_M`) when the power requires a gradient.
    Given :math:`\mathbf x`, the mixing variables are independent,
    :math:`\xi_g\mid\mathbf x\sim F_q^{(n_g,r_g)}` (:meth:`posterior_mixing`), with means :meth:`mixing_weights` (the
    weights of an EM algorithm for a MAP estimate). As for
    :class:`~qpytorch.distributions.MultivariateQExponential`, `scale` is the scale, not the standard deviation:
    the variance of :math:`x_i` is :math:`\kappa_q\sigma_i^2` (:attr:`variance`), :math:`\kappa_q=\mathbb E[\xi^{-1}]`.

    :param loc: `... x L` location :math:`\boldsymbol\mu`.
    :param scale: Scale :math:`\boldsymbol\sigma>0`, broadcastable to `loc`.
    :param groups: Group label of each of the :math:`L` coordinates (integers; relabelled 0, ..., G-1).
    :param power: The power :math:`q\in(0,2]` (scalar). :math:`q=2` is the Gaussian :math:`\mathcal N(\mu,
        \operatorname{diag}\sigma^2)` for any grouping.
    """

    arg_constraints = {"loc": constraints.real_vector, "scale": constraints.positive}
    support = constraints.real_vector
    has_rsample = True

    def __init__(
        self,
        loc: Tensor,
        scale: Union[Tensor, Number],
        groups: Union[Tensor, numpy.ndarray, list],
        power: Union[Tensor, Number] = 1.0,
        validate_args: bool = False,
    ):
        loc = torch.as_tensor(loc)
        if loc.dim() == 0:
            raise ValueError("loc must be at least one-dimensional (the L coordinates).")
        scale = torch.as_tensor(scale, dtype=loc.dtype, device=loc.device)
        self.loc, self.scale = torch.broadcast_tensors(loc, scale)
        self.gid = group_index(groups, device=loc.device)
        if self.gid.numel() != self.loc.shape[-1]:
            raise ValueError(f"groups has {self.gid.numel()} labels for {self.loc.shape[-1]} coordinates.")
        self.num_groups = int(self.gid.max()) + 1
        self.group_sizes = torch.bincount(self.gid, minlength=self.num_groups)
        power = _as_power(power)
        _check_power(power)
        self.power = power
        self._tables: Dict[tuple, LogMTable] = {}
        super().__init__(self.loc.shape[:-1], self.loc.shape[-1:], validate_args=validate_args)

    # ------------------------------------------------------------------------------------------------ basics
    @property
    def is_gaussian(self) -> bool:
        return _is_two(self.power)

    @property
    def mixing(self) -> QExponentialMixing:
        """The (untilted) mixing law :math:`F_q` of each :math:`\\xi_g`."""
        return QExponentialMixing(self.power)

    @property
    def rescalor(self) -> Tensor:
        """:math:`\\sqrt{\\kappa_q}`: the ratio of the standard deviation to the scale."""
        if self.is_gaussian:
            return torch.ones((), dtype=self.loc.dtype, device=self.loc.device)
        return qexponential_kappa(self.power).sqrt().to(self.loc.dtype)

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def variance(self) -> Tensor:
        """:math:`\\kappa_q\\sigma_i^2` (the coordinates are uncorrelated)."""
        return self.scale.square() * self.rescalor.square()

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(LocalQExponential, _instance)
        batch_shape = torch.Size(batch_shape)
        new.loc = self.loc.expand(batch_shape + self.event_shape)
        new.scale = self.scale.expand(batch_shape + self.event_shape)
        new.gid, new.num_groups, new.group_sizes = self.gid, self.num_groups, self.group_sizes
        new.power, new._tables = self.power, self._tables
        super(LocalQExponential, new).__init__(batch_shape, self.event_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    # ------------------------------------------------------------------------------------------------ groups
    def group_sum(self, values: Tensor) -> Tensor:
        """Sums over the coordinates of each group: `... x L` -> `... x G`."""
        out = torch.zeros(*values.shape[:-1], self.num_groups, dtype=values.dtype, device=values.device)
        return out.index_add(-1, self.gid, values)

    def expand_groups(self, values: Tensor) -> Tensor:
        """Per-group values `... x G` -> per-coordinate values `... x L`."""
        return values[..., self.gid]

    def mahalanobis(self, value: Tensor) -> Tensor:
        """:math:`r_g=\\sum_{i\\in g}((x_i-\\mu_i)/\\sigma_i)^2` (`... x G`)."""
        return self.group_sum(((value - self.loc) / self.scale).square())

    def _table(self, size: int, device) -> LogMTable:
        key = (float(self.power.detach()), size, str(device))
        if key not in self._tables:
            self._tables[key] = LogMTable(key[0], size, device=device)
        return self._tables[key]

    def log_M_groups(self, r: Tensor) -> Tensor:
        """:math:`\\log M_{n_g}(r_g)` for the Mahalanobis distances `r` (`... x G`), differentiable in `r`."""
        if self.is_gaussian:
            return -0.5 * r
        sizes = self.group_sizes.to(r.device)
        if self.power.requires_grad and torch.is_grad_enabled():  # quadrature, differentiable in q
            return log_M(self.power, sizes.to(torch.float64), r.to(torch.float64)).to(r.dtype)
        out = torch.zeros_like(r)
        for size in torch.unique(sizes).tolist():
            sel = sizes == size
            out = torch.where(sel, self._table(int(size), r.device).log_M(r), out)
        return out

    # ------------------------------------------------------------------------------------------------ density
    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        r = self.mahalanobis(value)
        L = self.event_shape[0]
        return self.log_M_groups(r).sum(-1) - 0.5 * L * math.log(2 * math.pi) - self.scale.log().sum(-1)

    def posterior_mixing(self, value: Tensor) -> QExponentialMixing:
        """The conditional law of the mixing variables given :math:`\\mathbf x`: :math:`F_q^{(n_g,r_g)}` (`... x G`)."""
        r = self.mahalanobis(value)
        return QExponentialMixing(self.power, nu=self.group_sizes.to(r.dtype).expand_as(r), rho=r)

    def mixing_weights(self, value: Optional[Tensor] = None, r: Optional[Tensor] = None) -> Tensor:
        """
        :math:`\\mathbb E[\\xi_g\\mid\\mathbf x]=M_{n_g+2}(r_g)/M_{n_g}(r_g)` (`... x G`), from `value` or from the
        Mahalanobis distances `r`. These are the weights of EM for the mode of a posterior with this prior.
        """
        if r is None:
            r = self.mahalanobis(value)
        if self.is_gaussian:
            return torch.ones_like(r)
        sizes = self.group_sizes.to(r.device)
        out = torch.ones_like(r)
        for size in torch.unique(sizes).tolist():
            sel = sizes == size
            out = torch.where(sel, self._table(int(size), r.device).mean(r), out)
        return out

    # ------------------------------------------------------------------------------------------------ sampling
    def sample_mixing(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draws of the mixing variables :math:`\\xi_g`: a `*sample_shape x *batch_shape x G` tensor."""
        shape = torch.Size(sample_shape) + self.batch_shape + torch.Size([self.num_groups])
        if self.is_gaussian:
            return torch.ones(shape, dtype=self.loc.dtype, device=self.loc.device)
        return self.mixing.rsample(shape).to(device=self.loc.device, dtype=self.loc.dtype)

    def rsample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        if not self.is_gaussian:
            eps = eps / self.expand_groups(self.sample_mixing(sample_shape)).sqrt()
        return self.loc + self.scale * eps

    def sample(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape)

    def __repr__(self) -> str:
        return (
            f"LocalQExponential(power: {float(self.power):.4g}, coordinates: {self.event_shape[0]}, "
            f"groups: {self.num_groups})"
        )
