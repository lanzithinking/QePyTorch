#!/usr/bin/env python3

from __future__ import annotations

import math
from numbers import Number
from typing import Optional, Tuple, Union

import torch
from torch import Tensor
from torch.distributions import constraints
from torch.distributions.kl import kl_divergence, register_kl
from torch.distributions.utils import _standard_normal, broadcast_all

from gpytorch.distributions.distribution import Distribution

from .qexponential_mixing import QExponentialMixing, _as_power, _is_two, log_M, qexponential_kappa

__all__ = ["QExponential"]


def _as_tilt(value: Union[Tensor, Number], like: Tensor) -> Tensor:
    """A tilt as a tensor on the device of `like` (a number in double precision; a tensor keeps its dtype and
    gradient)."""
    if isinstance(value, Tensor):
        return value if value.device == like.device else value.to(like.device)
    return torch.tensor(float(value), dtype=torch.float64, device=like.device)


_ZERO_TILT_RHO = 1e-8  # where the tilt derivatives of the entropy are taken at zero tilt


class QExponential(Distribution):
    r"""
    Creates a (consistent) univariate q-exponential distribution parameterized by :attr:`loc`, :attr:`scale` and
    :attr:`power` :math:`q\in(0,2]`, with density

    .. math::

        p(x; \mu, \sigma) = \frac{1}{2^{1+1/q}\Gamma(1+1/q)\,\sigma}
        \exp\left\{-\frac{1}{2}\left|\frac{x-\mu}{\sigma}\right|^q\right\}.

    It is the Gaussian scale mixture :math:`x=\mu+\sigma z/\sqrt\xi`, :math:`z\sim\mathcal N(0,1)`,
    :math:`\xi\sim F_q` (:class:`~qpytorch.distributions.QExponentialMixing`), and the one-dimensional marginal of
    :class:`~qpytorch.distributions.MultivariateQExponential`. With a tilt :math:`(\nu,\rho)` the mixing law is
    :math:`F_q^{(\nu,\rho)}` and the density is
    :math:`(2\pi\sigma^2)^{-1/2}M_{\nu+1}(\rho+z^2)/M_\nu(\rho)`, :math:`z=(x-\mu)/\sigma`; the marginals of exact
    QEP posteriors are of this form. Each element of a batch has its own mixing variable.

    Unlike the legacy univariate distribution (:class:`qpytorch.legacy.distributions.QExponential`), whose density
    carries a factor :math:`|x-\mu|^{q/2-1}`, this density is exactly the q-exponential (generalized normal) one.
    As for the legacy distribution, `stddev` and `variance` refer to the scale :math:`\sigma`; the standard deviation
    of :math:`x` is :math:`\sigma` times :attr:`rescalor` (:math:`\sqrt{\kappa_q}` for the untilted law).

    Example::

        >>> # xdoctest: +IGNORE_WANT("non-deterministic")
        >>> m = QExponential(torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor(1.0))
        >>> m.sample()  # Laplace distributed with loc=0 and scale 2 (q = 1)
        tensor([ 0.1046])

    Args:
        loc (float or Tensor): mean of the distribution (often referred to as mu)
        scale (float or Tensor): scale of the distribution (often referred to as sigma)
        power (float or Tensor): power :math:`q\in(0,2]` of the distribution (scalar)
        nu (float or Tensor): tilt :math:`\nu` of the mixing law (broadcasts against the batch shape)
        rho (float or Tensor): tilt :math:`\rho\ge0` of the mixing law (broadcasts against the batch shape)
    """

    arg_constraints = {"loc": constraints.real, "scale": constraints.positive}
    support = constraints.real
    has_rsample = True

    def __init__(
        self,
        loc: Union[Tensor, Number],
        scale: Union[Tensor, Number],
        power: Union[Tensor, Number] = torch.tensor(2.0),
        nu: Union[Tensor, Number] = 0.0,
        rho: Union[Tensor, Number] = 0.0,
        validate_args: Optional[bool] = None,
    ):
        self.loc, self.scale = broadcast_all(loc, scale)
        if isinstance(loc, Number) and isinstance(scale, Number):
            batch_shape = torch.Size()
        else:
            batch_shape = self.loc.size()
        self._power = power
        nu, rho = _as_tilt(nu, self.loc), _as_tilt(rho, self.loc)
        if nu.numel() == 1 and rho.numel() == 1:
            nu, rho = nu.reshape(()), rho.reshape(())
        self.nu, self.rho = nu, rho
        self._mixing = None
        super().__init__(batch_shape, validate_args=validate_args)

    # ------------------------------------------------------------------------------------------------ helpers
    @property
    def power(self) -> Tensor:
        return self._power

    @power.setter
    def power(self, value) -> None:
        self._power = value
        self._mixing = None

    @property
    def mixing(self) -> QExponentialMixing:
        r"""The (tilted) mixing law :math:`F_q^{(\nu,\rho)}` of the precision :math:`\xi`."""
        if self._mixing is None:
            self._mixing = QExponentialMixing(self.power, self.nu, self.rho)
        return self._mixing

    @property
    def is_gaussian(self) -> bool:
        return _is_two(_as_power(self.power))

    @property
    def is_tilted(self) -> bool:
        return bool((self.nu.detach() != 0).any() or (self.rho.detach() != 0).any())

    @property
    def _constant_untilted(self) -> bool:
        """Untilted law whose tilt needs no gradient: the closed forms of the untilted law apply."""
        if self.is_tilted:
            return False
        return not (torch.is_grad_enabled() and (self.nu.requires_grad or self.rho.requires_grad))

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def mode(self) -> Tensor:
        return self.loc

    @property
    def stddev(self) -> Tensor:
        return self.scale

    @property
    def variance(self) -> Tensor:
        return self.stddev.pow(2)

    @property
    def rescalor(self) -> Tensor:
        r""":math:`\sqrt{\mathbb E[\xi^{-1}]}`: the standard deviation of :math:`x` is `scale * rescalor`."""
        if self.is_gaussian:
            return torch.ones((), dtype=self.loc.dtype, device=self.loc.device)
        if self._constant_untilted:
            return qexponential_kappa(self.power).sqrt().to(self.loc.dtype)
        return self.mixing.mean_inverse.sqrt().to(device=self.loc.device, dtype=self.loc.dtype)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(QExponential, _instance)
        batch_shape = torch.Size(batch_shape)
        new.loc = self.loc.expand(batch_shape)
        new.scale = self.scale.expand(batch_shape)
        new._power = self.power
        new.nu, new.rho = self.nu, self.rho
        if self.nu.dim() > 0:
            new.nu, new.rho = self.nu.expand(batch_shape), self.rho.expand(batch_shape)
        new._mixing = None
        super(QExponential, new).__init__(batch_shape, validate_args=False)
        new._validate_args = self._validate_args
        return new

    def _log_normalizing_constant(self) -> Tensor:
        q = _as_power(self.power).to(torch.float64)
        return (1.0 + 1.0 / q) * math.log(2.0) + torch.lgamma(1.0 + 1.0 / q)

    # ------------------------------------------------------------------------------------------------ sampling
    def sample_mixing(self, sample_shape: torch.Size = torch.Size()) -> Tensor:
        """Draws of the precision :math:`\\xi`, one for each element: a `*sample_shape x *batch_shape` tensor."""
        shape = self._extended_shape(sample_shape)
        if self.is_gaussian:
            return torch.ones(shape, dtype=self.loc.dtype, device=self.loc.device)
        mixing = self.mixing
        if mixing.batch_shape == torch.Size():
            xi = mixing.rsample(shape)
        else:
            xi = mixing.expand(self.batch_shape).rsample(torch.Size(sample_shape))
        return xi.to(device=self.loc.device, dtype=self.loc.dtype)

    def rsample(self, sample_shape: torch.Size = torch.Size(), rescale: bool = False) -> Tensor:
        r"""
        Reparameterized samples :math:`\mu+\sigma z/\sqrt\xi` (divided by :attr:`rescalor` if `rescale`, so that
        their variance is :math:`\sigma^2`).
        """
        shape = self._extended_shape(sample_shape)
        eps = _standard_normal(shape, dtype=self.loc.dtype, device=self.loc.device)
        if not self.is_gaussian:
            eps = eps / self.sample_mixing(sample_shape).sqrt()
            if rescale:
                eps = eps / self.rescalor
        return self.loc + eps * self.scale

    def sample(self, sample_shape: torch.Size = torch.Size(), rescale: bool = False) -> Tensor:
        with torch.no_grad():
            return self.rsample(sample_shape, rescale=rescale)

    # ------------------------------------------------------------------------------------------------ density
    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        z = (value - self.loc) / self.scale
        log_scale = self.scale.log()
        if self.is_gaussian:
            return -0.5 * (z.square() + math.log(2 * math.pi)) - log_scale
        if self._constant_untilted:
            q = _as_power(self.power).to(z.dtype)
            return -0.5 * z.abs().pow(q) - self._log_normalizing_constant().to(z.dtype) - log_scale
        lm = log_M(self.power, self.nu + 1.0, self.rho + z.square()) - self.mixing.log_normalizer()
        return lm.to(z.dtype) - 0.5 * math.log(2 * math.pi) - log_scale

    def cdf(self, value: Tensor, num_nodes: int = 64) -> Tensor:
        r"""
        CDF: :math:`\frac12+\frac{\mathrm{sign}(z)}2P\big(\frac1q,\frac{|z|^q}2\big)` for the untilted law
        (:math:`P` the regularized lower incomplete gamma function), and
        :math:`\mathbb E[\Phi(z\sqrt\xi)]` by a `num_nodes`-point Gauss rule over the tilted mixing law.
        """
        if self._validate_args:
            self._validate_sample(value)
        z = (value - self.loc) / self.scale
        if self.is_gaussian:
            return 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        if self._constant_untilted:
            q = _as_power(self.power).to(z.dtype)
            return 0.5 + 0.5 * torch.sign(z) * torch.special.gammainc(1.0 / q, 0.5 * z.abs().pow(q))
        xi, log_w = self.mixing.gauss_rule(num_nodes)
        xi, w = xi.to(z.dtype), log_w.exp().to(z.dtype)
        phi = 0.5 * (1 + torch.erf(z.unsqueeze(-1) * xi.sqrt() / math.sqrt(2)))
        return (w * phi).sum(-1)

    def icdf(self, value: Tensor, num_iterations: int = 80) -> Tensor:
        """Inverse CDF by bisection on :meth:`cdf` (exact for :math:`q=2`)."""
        value = torch.as_tensor(value, dtype=self.loc.dtype, device=self.loc.device)
        if self.is_gaussian:
            return self.loc + self.scale * torch.erfinv(2 * value - 1) * math.sqrt(2)
        shape = torch.broadcast_shapes(value.shape, self.batch_shape)
        std = self.rescalor.detach()
        lo = torch.full(shape, -1.0, dtype=self.loc.dtype, device=self.loc.device) * std
        hi = -lo
        unit = QExponential(
            torch.zeros_like(self.loc), torch.ones_like(self.scale), self.power, nu=self.nu, rho=self.rho
        )
        with torch.no_grad():
            # bracket
            for _ in range(200):
                need = unit.cdf(lo) > value
                if not need.any():
                    break
                lo = torch.where(need, 2 * lo, lo)
            for _ in range(200):
                need = unit.cdf(hi) < value
                if not need.any():
                    break
                hi = torch.where(need, 2 * hi, hi)
            for _ in range(num_iterations):
                mid = 0.5 * (lo + hi)
                below = unit.cdf(mid) < value
                lo = torch.where(below, mid, lo)
                hi = torch.where(below, hi, mid)
        return self.loc + self.scale * 0.5 * (lo + hi)

    def confidence(self, alpha: float = 0.05) -> Tuple[Tensor, Tensor]:
        lower = self.icdf(torch.tensor(alpha / 2))
        upper = self.icdf(torch.tensor(1 - alpha / 2))
        return lower, upper

    def entropy(self, num_nodes: int = 24) -> Tensor:
        r"""
        :math:`\log\sigma+\frac1q+\log\big(2^{1+1/q}\Gamma(1+1/q)\big)` for the untilted law; for a tilted law,
        :math:`-\mathbb E\log p(x)` by a product Gauss rule over :math:`(\xi,z)`.
        """
        log_scale = self.scale.log()
        if self.is_gaussian:
            return 0.5 + 0.5 * math.log(2 * math.pi) + log_scale
        q = _as_power(self.power).to(torch.float64)
        untilted = 1.0 / q + self._log_normalizing_constant()  # the entropy of the standardized law
        if self._constant_untilted:
            return untilted.to(log_scale.dtype) + log_scale
        from scipy.special import roots_genlaguerre

        zero_tilt = not self.is_tilted
        # at zero tilt (with a gradient for the tilt), the Gauss rule gives only the tilt derivatives: the power is
        # detached there (its derivative is that of the exact value), and the rule is built at rho = 1e-8, since the
        # derivatives of a Gauss rule in log(xi) are not defined at rho = 0 (the moments of log(xi) then have
        # unbounded derivatives in rho): an approximation of the right derivative in rho
        power = _as_power(self.power).detach() if zero_tilt else self.power
        rho_t = self.rho + _ZERO_TILT_RHO if zero_tilt else self.rho
        mixing = QExponentialMixing(power, self.nu, rho_t) if zero_tilt else self.mixing
        xi, log_w = mixing.gauss_rule(num_nodes)  # mix_batch x K
        x, w = roots_genlaguerre(num_nodes, -0.5)  # z^2/2 ~ Gamma(1/2)
        z2 = torch.as_tensor(2.0 * x, dtype=torch.float64, device=xi.device)
        log_wz = torch.log(torch.as_tensor(w, dtype=torch.float64, device=xi.device)) - math.lgamma(0.5)
        r = z2 / xi.to(torch.float64).unsqueeze(-1)
        nu = self.nu.to(torch.float64).unsqueeze(-1).unsqueeze(-1)
        rho = rho_t.to(torch.float64).unsqueeze(-1).unsqueeze(-1)
        lm = log_M(power, nu + 1.0, rho + r)
        e_lm = (torch.exp(log_w.to(torch.float64).unsqueeze(-1) + log_wz) * lm).sum((-1, -2))
        h = 0.5 * math.log(2 * math.pi) - e_lm + mixing.log_normalizer().to(torch.float64)  # standardized
        if zero_tilt:  # the exact value, with the tilt derivatives of the Gauss rule
            h = untilted + (h - h.detach())
        return h.to(log_scale.dtype) + log_scale

    def __repr__(self) -> str:
        return f"QExponential(loc: {self.loc.size()}, scale: {self.scale.size()}, power: {self.power})"


@register_kl(QExponential, QExponential)
def _kl_qexponential_qexponential(p: QExponential, q: QExponential) -> Tensor:
    r"""
    KL divergence of the joint laws of :math:`(x,\xi)` under the shared-mixing coupling (an upper bound of the
    KL divergence of the marginals, exact for :math:`q=2`):
    :math:`\mathrm{KL}(F_p\Vert F_q)+\frac12\big[\frac{\sigma_p^2}{\sigma_q^2}-1-\log\frac{\sigma_p^2}{\sigma_q^2}
    +\mathbb E_p[\xi]\frac{(\mu_p-\mu_q)^2}{\sigma_q^2}\big]`.
    """
    var_ratio = (p.scale / q.scale).pow(2)
    t1 = ((p.loc - q.loc) / q.scale).pow(2)
    res = 0.5 * (var_ratio - 1 - var_ratio.log())
    if p.is_gaussian and q.is_gaussian:
        return res + 0.5 * t1
    e_xi = p.mixing.mean.to(res.dtype)
    res = res + torch.where(t1 == 0, torch.zeros_like(t1), 0.5 * e_xi * t1)
    return res + kl_divergence(p.mixing, q.mixing).to(res.dtype)
