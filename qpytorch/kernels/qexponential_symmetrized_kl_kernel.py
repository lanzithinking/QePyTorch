#!/usr/bin/env python3

r"""
Kernel based on the symmetrized KL divergence between (consistent) univariate q-exponential distributions.

The univariate consistent q-exponential distribution :math:`\textrm{q-ED}(\mu,\sigma^2)`
(:class:`~qpytorch.distributions.QExponential`) has density
:math:`\propto\sigma^{-1}\exp\{-\frac12|(x-\mu)/\sigma|^q\}`. For two such distributions with the same power
:math:`q`, writing :math:`Z` for a standard variable (:math:`\mu=0,\sigma=1`) and
:math:`g_q(\delta)=\mathbb E|Z+\delta|^q`,

.. math::
    \mathrm{KL}(p_1\Vert p_2) = \log\frac{\sigma_2}{\sigma_1}
    + \frac12\Big(\frac{\sigma_1}{\sigma_2}\Big)^q g_q\Big(\frac{\mu_1-\mu_2}{\sigma_1}\Big) - \frac1q ,

so the symmetrized divergence is

.. math::
    \mathrm{KL}(p_1\Vert p_2)+\mathrm{KL}(p_2\Vert p_1) = \frac12\Big(\frac{\sigma_1}{\sigma_2}\Big)^q
    g_q\Big(\frac{\mu_1-\mu_2}{\sigma_1}\Big) + \frac12\Big(\frac{\sigma_2}{\sigma_1}\Big)^q
    g_q\Big(\frac{\mu_2-\mu_1}{\sigma_2}\Big) - \frac2q .

For :math:`q=2`, :math:`g_2(\delta)=1+\delta^2` (the Gaussian case), and for :math:`q=1` (Laplace),
:math:`g_1(\delta)=|\delta|+2e^{-|\delta|/2}`. For other powers :math:`g_q` has no closed form; it is computed
once per power by double-exponential quadrature on a grid and interpolated (cubic Hermite, differentiable).
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Tuple

import torch
from torch import Tensor

from gpytorch.kernels.distributional_input_kernel import DistributionalInputKernel

__all__ = ["QExponentialSymmetrizedKLKernel", "qexponential_abs_moment"]

_TABLE_SIZE = 512


def _abs_moment_quadrature(delta: Tensor, q: float, step: float = 1.0 / 32, tau_max: float = 4.5) -> Tensor:
    r"""
    :math:`g_q(\delta)=\mathbb E|Z+\delta|^q` for :math:`\delta\ge0` (float64), :math:`Z` with density
    :math:`c_q e^{-|z|^q/2}`, :math:`c_q=1/(2^{1+1/q}\Gamma(1+1/q))`, by double-exponential quadrature:

    .. math::
        g_q(\delta)/c_q = \int_0^\infty\big[(s+\delta)^q e^{-s^q/2} + s^q e^{-(s+\delta)^q/2}\big]ds
        + \delta^{q+1}\int_0^1 (1-x)^q e^{-(\delta x)^q/2}dx

    (exp-sinh rule for the first integral, tanh-sinh rule for the second).
    """
    tau = torch.arange(-tau_max, tau_max + step / 2, step, dtype=torch.float64, device=delta.device)
    d = delta.unsqueeze(-1)
    # exp-sinh rule on [0, inf)
    log_s = 0.5 * math.pi * torch.sinh(tau)
    s = log_s.exp()
    log_ws = math.log(step) + math.log(0.5 * math.pi) + torch.cosh(tau).log() + log_s
    first = (q * (s + d).log() - 0.5 * s.pow(q) + log_ws).exp()
    second = (q * log_s - 0.5 * (s + d).pow(q) + log_ws).exp()
    half_line = (first + second).sum(-1)
    # tanh-sinh rule on [0, 1]
    y = math.pi * torch.sinh(tau)
    x, one_minus_x = torch.sigmoid(y), torch.sigmoid(-y)
    wx = step * math.pi * torch.cosh(tau) * x * one_minus_x
    segment = delta.pow(q + 1) * (one_minus_x.pow(q) * (-0.5 * (d * x).pow(q)).exp() * wx).sum(-1)
    log_c = -(1 + 1 / q) * math.log(2.0) - math.lgamma(1 + 1 / q)
    return math.exp(log_c) * (half_line + segment)


@lru_cache(maxsize=16)
def _abs_moment_table(q: float) -> Tuple[Tensor, Tensor]:
    r"""
    Values and derivatives of :math:`G(u)=g_q(\delta)/(1+\delta^2)^{q/2}` on the grid :math:`u_k=k/N`,
    :math:`\delta=u/(1-u)`, :math:`k=0,\dots,N` (:math:`G\to1` and :math:`G'\to0` as :math:`u\to1`).
    """
    # interior nodes; G(0)=g_q(0)=2/q and G'(0)=0 since g_q is even (cached normal tensors, also built under
    # torch.inference_mode())
    with torch.inference_mode(False), torch.enable_grad():
        u = torch.linspace(0, 1, _TABLE_SIZE + 1, dtype=torch.float64)[1:-1].requires_grad_(True)
        delta = u / (1 - u)
        G = _abs_moment_quadrature(delta, q) / (1 + delta.square()).pow(q / 2)
        (dG,) = torch.autograd.grad(G.sum(), u)
        one = torch.ones(1, dtype=torch.float64)
        values = torch.cat([one * (2 / q), G.detach(), one])
        derivs = torch.cat([0 * one, dG.detach(), 0 * one])
    return values, derivs


def qexponential_abs_moment(delta: Tensor, power: float) -> Tensor:
    r"""
    :math:`g_q(\delta)=\mathbb E|Z+\delta|^q` for a standard univariate consistent q-exponential variable
    :math:`Z` (density :math:`\propto e^{-|z|^q/2}`), differentiable in :math:`\delta`.
    """
    q = float(power)
    abs_delta = delta.abs()
    if q == 2.0:
        return 1.0 + delta.square()
    if q == 1.0:
        return abs_delta + 2.0 * torch.exp(-0.5 * abs_delta)
    values, derivs = (t.to(device=delta.device, dtype=delta.dtype) for t in _abs_moment_table(q))
    u = abs_delta / (1 + abs_delta)
    pos = u * _TABLE_SIZE
    k = pos.detach().floor().clamp(0, _TABLE_SIZE - 1).long()
    t = pos - k
    h = 1.0 / _TABLE_SIZE
    t2, t3 = t.square(), t.pow(3)
    h00, h10, h01, h11 = 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2
    G = h00 * values[k] + h10 * h * derivs[k] + h01 * values[k + 1] + h11 * h * derivs[k + 1]
    return G * (1 + delta.square()).pow(q / 2)


def _symmetrized_kl(dist1: Tensor, dist2: Tensor, power: float = 1.0, eps: float = 1e-8) -> Tensor:
    r"""
    Symmetrized KL divergence between (products of independent) univariate consistent q-exponential
    distributions. We assume that the first half of the distribution tensors are the locations, and the second
    half are the log scales :math:`\log\sigma^2` (the log variances when :math:`q=2`).

    :param dist1: `batch x n x 2d` tensor: locations (first `d`) and log scales (last `d`).
    :param dist2: `batch x m x 2d` tensor: locations (first `d`) and log scales (last `d`).
    :param power: The power :math:`q\in(0,2]`.
    :param eps: Jitter added to the scales :math:`\sigma^2`.
    """
    q = float(power)
    num_dims = int(dist1.shape[-1] / 2)

    dist1_mean = dist1[..., :num_dims].unsqueeze(-3)
    dist1_var = eps + dist1[..., num_dims:].exp().unsqueeze(-3)

    dist2_mean = dist2[..., :num_dims].unsqueeze(-2)
    dist2_var = eps + dist2[..., num_dims:].exp().unsqueeze(-2)

    loc_diffs = dist1_mean - dist2_mean
    scale_ratio12 = (dist1_var / dist2_var).pow(q / 2)
    # note that the log scale ratio cancels because of the summed KL.
    kl1 = 0.5 * scale_ratio12 * qexponential_abs_moment(loc_diffs / dist1_var.sqrt(), q) - 1 / q
    kl2 = 0.5 * scale_ratio12.reciprocal() * qexponential_abs_moment(loc_diffs / dist2_var.sqrt(), q) - 1 / q
    symmetrized_kl = kl1 + kl2
    return symmetrized_kl.sum(-1).transpose(-1, -2)


class QExponentialSymmetrizedKLKernel(DistributionalInputKernel):
    r"""
    Computes a kernel based on the symmetrized KL divergence, assuming that two (consistent) q-exponential
    distributions with independent coordinates are inputted. Inputs are assumed to be `batch x N x 2d` tensors where
    `d` is the dimension of the distribution. The first `d` dimensions are the location parameters of the
    `batch x N` distributions, while the second `d` dimensions are the log scales :math:`\log\sigma^2` (the log
    variances for :math:`q=2`). Each coordinate is a univariate consistent q-exponential distribution
    (:class:`~qpytorch.distributions.QExponential`), and the divergence is exact (see
    :mod:`qpytorch.kernels.qexponential_symmetrized_kl_kernel`); for :math:`q=2` this is
    :class:`~gpytorch.kernels.GaussianSymmetrizedKLKernel`.

    The kernel of the legacy Q-EP (QPyTorch v0.2), based on an approximate divergence, is
    :class:`~qpytorch.kernels.LegacyQExponentialSymmetrizedKLKernel`.

    Original citation is Moreno et al, '04
    (https://papers.nips.cc/paper/2351-a-kullback-leibler-divergence-based-kernel-for-svm-\
    classification-in-multimedia-applications.pdf) for the symmetrized KL divergence kernel between
    two Gaussian distributions.

    :param power: The power :math:`q\in(0,2]` of the q-exponential distributions (default: 1.0).
    """

    def __init__(self, **kwargs):
        power = float(kwargs.pop("power", 1.0))
        kwargs.pop("exact", None)  # used by the legacy kernel only; the divergence here is exact
        if not 0 < power <= 2:
            raise ValueError(f"power must be in (0, 2], got {power}.")
        distance_function = lambda dist1, dist2: _symmetrized_kl(dist1, dist2, power=power)  # noqa: E731
        super(QExponentialSymmetrizedKLKernel, self).__init__(distance_function=distance_function, **kwargs)
        self.power = power
