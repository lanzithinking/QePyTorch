from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor
from torch.distributions import Poisson
from torch.distributions.utils import broadcast_all

from ..distributions import base_distributions
from .likelihood import _OneDimensionalLikelihood


def _working_log_rate(log_rate: Tensor, max_log_rate: float) -> Tensor:
    r"""
    The log-rate :math:`\min(f,f_{\max})` in at least single precision (half-precision inputs are promoted), with
    :math:`f_{\max}` lowered below the log of the largest finite number of that precision, so that the rate is
    finite.
    """
    if log_rate.dtype in (torch.float16, torch.bfloat16):
        log_rate = log_rate.float()
    return log_rate.clamp_max(min(max_log_rate, math.log(torch.finfo(log_rate.dtype).max) - 1.0))


def _poisson_log_rate_terms(log_rate: Tensor, value: Tensor, max_log_rate: float, zero_rate: bool = True) -> Tensor:
    r"""
    :math:`y f-e^f` with :math:`f=\min(\text{log\_rate},f_{\max})` (:func:`_working_log_rate`): the Poisson log
    density without :math:`-\log y!`, from the log-rate, so that it stays finite where the rate underflows. With
    `zero_rate`, a count of 0 at a zero rate (:math:`f=-\infty`) gives 0 (not :math:`0\cdot(-\infty)`); without it
    (the MCMC samplers, whose states are finite), :math:`f` must be finite. Shared by
    :class:`PoissonLikelihood` (`link='exp'`) and the samplers of :mod:`qpytorch.mcmc`.
    """
    f = _working_log_rate(log_rate, max_log_rate)
    terms = value * f - f.exp()
    if zero_rate:
        terms = torch.where(value == 0, -f.exp(), terms)
    return terms


class _LogRatePoisson(base_distributions.Poisson):
    """
    A Poisson distribution given its log-rate (on the backend of :mod:`qpytorch.distributions`, Pyro's when it is
    installed), whose log density stays finite where the rate underflows to 0.
    """

    def __init__(self, log_rate: Tensor, max_log_rate: float = math.inf, validate_args=None):
        self.log_rate = _working_log_rate(log_rate, max_log_rate)
        super().__init__(self.log_rate.exp(), validate_args=validate_args)

    def expand(self, batch_shape, _instance=None):
        new = self._get_checked_instance(_LogRatePoisson, _instance)
        new = super().expand(batch_shape, _instance=new)
        new.log_rate = self.log_rate.expand(torch.Size(batch_shape))
        return new

    def log_prob(self, value: Tensor) -> Tensor:
        if self._validate_args:
            self._validate_sample(value)
        value, log_rate = broadcast_all(value, self.log_rate)
        value = value.to(log_rate.dtype)  # at least single precision (lgamma has no half-precision CPU kernel)
        return _poisson_log_rate_terms(log_rate, value, math.inf) - (value + 1).lgamma()


class PoissonLikelihood(_OneDimensionalLikelihood):
    r"""
    A Poisson likelihood for regressing over count data.

    The Poisson distribution is parameterized by :math:`\lambda > 0` (rate parameter),
    which represents the expected number of events occurring in a fixed interval.

    The rate parameter is derived from the GP function samples through a softplus transformation (default) or the
    exponential (the log link):

    .. math::
        \begin{equation*}
            \lambda = \text{softplus}(f) \quad\text{or}\quad \lambda = e^{\min(f, f_{\max})}
        \end{equation*}

    where :math:`f` is the GP function sample and :math:`f_{\max}` (`max_log_rate`) keeps the rate finite at
    quadrature nodes far in a heavy tail of a q-exponential :math:`f` (with the log link, the log density
    :math:`y\min(f,f_{\max})-e^{\min(f,f_{\max})}-\log y!` is computed from the log-rate, so it stays finite where the
    rate underflows; half-precision samples are computed in single precision, and :math:`f_{\max}` is lowered to the
    log of the largest finite number of the working precision, less 1).

    The likelihood is then:

    .. math::
        p(y \mid f) = \text{Poisson}(\lambda)

    The expectations over a consistent q-exponential :math:`f` use a Gauss rule over its mixing variable and the
    Gauss-Hermite rule given it (:class:`~qpytorch.utils.quadrature.QExponentialQuadrature1D`).
    This likelihood does not have learnable parameters.

    :param link: `'softplus'` (default) or `'exp'` (the log link).
    :param max_log_rate: The largest log-rate :math:`f_{\max}` with the log link (default: 60).

    :ivar torch.Tensor rate: :math:`\lambda` parameter (rate)
    """

    def __init__(self, link: str = "softplus", max_log_rate: float = 60.0):
        super().__init__()
        if link not in ("softplus", "exp"):
            raise ValueError(f"Unknown link {link!r}: use 'softplus' or 'exp'.")
        if not max_log_rate > 0:
            raise ValueError(f"max_log_rate must be positive, got {max_log_rate}.")
        self.link = link
        self.max_log_rate = float(max_log_rate)

    def forward(self, function_samples: Tensor, *args: Any, **kwargs: Any) -> Poisson:
        if self.link == "exp":
            return _LogRatePoisson(function_samples, self.max_log_rate)
        rates = torch.nn.functional.softplus(function_samples)
        return base_distributions.Poisson(rates)
