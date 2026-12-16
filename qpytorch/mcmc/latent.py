#!/usr/bin/env python3

r"""
Exact posterior and MCMC samplers for latent consistent Q-EP models with fixed hyper-parameters (CPU or GPU).

The model of :class:`LatentQEP`: a latent field :math:`\mathbf u` at :math:`n` sites with a consistent q-exponential
prior, written as a Gaussian scale mixture,

.. math::

    \mathbf u=\boldsymbol\mu+\mathbf L\mathbf z,\qquad \mathbf z\mid\xi\sim\mathcal N(\mathbf 0,\mathbf I_n/\xi),
    \qquad \xi\sim F_q,\qquad \mathbf K=\mathbf L\mathbf L^\top,

(:math:`q=2`: :math:`\xi\equiv1`, the GP), and observations :math:`\mathbf y\mid\mathbf u\sim p(\mathbf y\mid
\mathbf f)` of :math:`\mathbf f=\mathbf H\mathbf u` (:math:`\mathbf H` selects the observed sites or is a dense
operator), with any likelihood. Methods:

* :meth:`LatentQEP.exact` (Gaussian observations): :math:`p(\xi\mid\mathbf y)` by quadrature in the eigenbasis of the
  (whitened) covariance of the observations, then the posterior mean, standard deviation and pointwise band of
  :math:`\mathbf u` and joint draws;
* :meth:`LatentQEP.gibbs`: :math:`\mathbf u\mid\xi,\mathbf y` exactly by Matheron's rule (Gaussian observations) or by
  elliptical slice sampling; :math:`\xi\mid\mathbf u\sim F_q^{(n,\|\mathbf z\|^2)}` (the tilted mixing law: exact
  for :math:`q=1`, on the table grid otherwise); and interweaving random-walk moves on :math:`\log\xi` with the white
  noise :math:`\sqrt\xi\,\mathbf z` fixed;
* :meth:`LatentQEP.wn_pcn`: preconditioned Crank-Nicolson on the white noise
  :math:`(\mathbf x,w)\sim\mathcal N(\mathbf 0,\mathbf I_{n+1})` of
  :math:`\mathbf u=\boldsymbol\mu+\mathbf L\mathbf x/\sqrt{\xi}`, :math:`\xi=F_q^{-1}(\Phi(w))`, with vectorized
  chains and the step size adapted towards a target acceptance rate during burn-in.
"""

from __future__ import annotations

import math
import time
from numbers import Number
from typing import Callable, Dict, Optional, Tuple, Union

import torch
from torch import Tensor

from ..distributions.qexponential_mixing import (
    _draw_log_xi,
    _log_density_table,
    _posterior_nodes,
    _white_noise_map,
    qexponential_kappa,
)
from ..likelihoods import FixedNoiseGaussianLikelihood, GaussianLikelihood, Likelihood, PoissonLikelihood
from ..likelihoods.poisson_likelihood import _poisson_log_rate_terms

__all__ = ["LatentQEP", "elliptical_slice", "robbins_monro"]

_BLOCK = 1024  # random numbers are drawn in blocks of this many iterations


def elliptical_slice(
    x: Tensor,
    prior_draw: Tensor,
    log_likelihood: Callable[[Tensor], float],
    current: float,
    uniform: Callable[[], float],
):
    r"""
    One elliptical slice sampling step (Murray, Adams and MacKay, 2010) for :math:`\mathbf x` with a centred Gaussian
    prior.

    :param x: The current state.
    :param prior_draw: A draw of the prior.
    :param log_likelihood: The log-likelihood of a state, as a float.
    :param current: The log-likelihood of `x`.
    :param uniform: Draws a uniform variate on :math:`(0,1)` as a float.
    :return: The new state and its log-likelihood.
    """
    proposal, value, _ = _elliptical_slice(x, prior_draw, lambda v: (log_likelihood(v), None), current, uniform)
    return proposal, value


def _elliptical_slice(x, prior_draw, log_likelihood, current, uniform):
    """
    :func:`elliptical_slice` for a log-likelihood returning `(value, extra)`; also returns the new extra. Proposals
    with a log-likelihood of :math:`-\infty` (outside the support) are rejected; a NaN log-likelihood, or a bracket
    that shrinks to the current state without an acceptance, raises an error.
    """
    log_y = current + math.log(uniform())
    if not log_y < math.inf:
        raise ValueError(
            f"Elliptical slice sampling needs a log-likelihood below +inf at the current state (got {current})."
        )
    theta = 2.0 * math.pi * uniform()
    lo, hi = theta - 2.0 * math.pi, theta
    while True:
        proposal = x * math.cos(theta) + prior_draw * math.sin(theta)
        value, extra = log_likelihood(proposal)
        if value > log_y:
            return proposal, value, extra
        if value != value:
            raise ValueError("The log-likelihood is NaN at a proposal of elliptical slice sampling.")
        if theta < 0:
            lo = theta
        else:
            hi = theta
        if hi - lo < 1e-12:
            raise RuntimeError(
                "The elliptical slice bracket shrank to the current state without an acceptance: the log-likelihood "
                "does not return the same value at the same state."
            )
        theta = lo + (hi - lo) * uniform()


def _gaussian_noise(likelihood, m: int, dtype, device) -> Optional[Tensor]:
    """The noise variances (`m`) of a Gaussian likelihood, at their current values; `None` for other likelihoods."""
    if not isinstance(likelihood, (GaussianLikelihood, FixedNoiseGaussianLikelihood)):
        return None
    noise = likelihood._shaped_noise_covar(torch.Size([m])).diagonal(dim1=-1, dim2=-2)
    return noise.detach().to(dtype=dtype, device=device).expand(m)


def _observed_targets(
    targets: Optional[Tensor], m: int, likelihood, dtype, device
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    r"""
    The targets of `m` observations, checked: a QPyTorch likelihood needs `m` targets (any shape), finite or NaN; NaN
    marks a missing observation, left out of the model; the targets of a Poisson likelihood must be counts. (A
    log-likelihood function gets no targets: they are returned as given.)

    :return: the targets of the observations kept (a vector) and their positions (`None` if every one is kept)
    """
    if not isinstance(likelihood, Likelihood):
        return (None if targets is None else torch.as_tensor(targets, dtype=dtype, device=device)), None
    if targets is None:
        raise ValueError("A likelihood needs the targets (one per observation).")
    y = torch.as_tensor(targets, dtype=dtype, device=device).detach()
    if y.numel() != m:
        raise ValueError(f"Expected {m} targets (one per observation), got {y.numel()}.")
    y = y.reshape(m)
    if bool(torch.isinf(y).any()):
        raise ValueError("The targets must be finite (NaN marks a missing observation).")
    keep = None
    missing = torch.isnan(y)
    if bool(missing.any()):
        keep = (~missing).nonzero().squeeze(-1)
        if keep.numel() == 0:
            raise ValueError("Every target is missing (NaN).")
        y = y[keep]
    if isinstance(likelihood, PoissonLikelihood) and bool(((y < 0) | (y != y.round())).any()):
        raise ValueError("The targets of a Poisson likelihood must be counts (nonnegative integers).")
    return y, keep


def _check_start(ll: Union[Tensor, float], chains: bool = False) -> None:
    """The log-likelihood at the start of a chain must be finite (chains of pCN: below +inf, not NaN)."""
    bad = (ll != ll) | (ll == math.inf) if chains else not math.isfinite(ll)
    if bool(bad.any() if chains else bad):
        raise ValueError(
            "The log-likelihood at the start of the chain is not finite"
            + (" (NaN or +inf)" if chains else f" ({ll})")
            + ": check the targets and the likelihood."
        )


def _initial_state(
    init: Optional[Tensor], num_chains: int, dim: int, dtype, device, generator: Optional[torch.Generator]
) -> Tensor:
    """
    The starting states of `num_chains` chains of pCN on white noise of dimension `dim`: `init` (`num_chains x dim`,
    or `dim` for all chains), or draws of the prior (standard normal) if it is `None`.
    """
    if init is None:
        return torch.randn(num_chains, dim, dtype=dtype, device=device, generator=generator)
    init = torch.as_tensor(init).detach().to(dtype=dtype, device=device)
    if init.shape == (dim,):
        init = init.expand(num_chains, dim)
    if init.shape != (num_chains, dim):
        raise ValueError(
            f"The starting state must have shape ({num_chains}, {dim}) or ({dim},), got {tuple(init.shape)}."
        )
    if not bool(torch.isfinite(init).all()):
        raise ValueError("The starting state must be finite.")
    return init.clone()


def _likelihood_function(likelihood, targets: Optional[Tensor]) -> Callable[[Tensor], Tensor]:
    r"""The log-likelihood of :math:`\mathbf f` (`... x m`) as a function, for a (non-Gaussian) likelihood."""
    y = targets
    if isinstance(likelihood, PoissonLikelihood) and likelihood.link == "exp":
        top = likelihood.max_log_rate  # the states are finite: no zero rates

        def poisson(f: Tensor) -> Tensor:  # up to the constant -sum log y!
            return _poisson_log_rate_terms(f, y, top, zero_rate=False).sum(-1)

        return poisson
    if isinstance(likelihood, Likelihood):
        return lambda f: likelihood.forward(f).log_prob(y).sum(-1)
    if callable(likelihood):
        return likelihood
    raise TypeError("The likelihood must be a QPyTorch likelihood or a function of f = H u.")


def robbins_monro(
    log_step: float, rate: float, target: float, iteration: int, power: float = 0.5, lo: float = -12.0, hi: float = 0.0
) -> float:
    r"""
    One Robbins-Monro update of a log step size towards the acceptance rate `target`:
    :math:`\log\beta\leftarrow\log\beta+(\text{rate}-\text{target})/(t+1)^{\text{power}}`, clamped to `[lo, hi]`.
    """
    return min(hi, max(lo, log_step + (rate - target) / (iteration + 1) ** power))


class _Uniforms:
    """Uniform variates on (0, 1) as floats, drawn from `generator` in blocks."""

    def __init__(self, generator: Optional[torch.Generator], device, dtype, block: int = 4 * _BLOCK):
        self.generator, self.device, self.dtype, self.block = generator, device, dtype, block
        self.values, self.k = [], 0

    def __call__(self) -> float:
        if self.k == len(self.values):
            values = torch.rand(self.block, dtype=self.dtype, device=self.device, generator=self.generator)
            self.values, self.k = values.clamp_min(1e-300).tolist(), 0
        self.k += 1
        return self.values[self.k - 1]


class LatentQEP:
    r"""
    A latent consistent Q-EP model with fixed hyper-parameters (see the module docstring):
    :math:`\mathbf u=\boldsymbol\mu+\mathbf L\mathbf z`,
    :math:`\mathbf z\mid\xi\sim\mathcal N(\mathbf 0,\mathbf I/\xi)`,
    :math:`\xi\sim F_q`, observations of :math:`\mathbf f=\mathbf H\mathbf u`. The computations run on the device and
    in the precision of `covariance`.

    :param covariance: The scale matrix :math:`\mathbf K` of :math:`\mathbf u` (`n x n`, a tensor or a linear
        operator; :math:`\mathrm{Cov}(\mathbf u)=\mathbb E[\xi^{-1}]\mathbf K`).
    :param mean: The prior mean :math:`\boldsymbol\mu` (a number or `n`).
    :param power: The power :math:`q\in(0,2]`.
    :param targets: The observations :math:`\mathbf y` (`m`); NaN marks a missing one (left out); may be `None` if
        `likelihood` is a function.
    :param likelihood: :class:`~qpytorch.likelihoods.GaussianLikelihood` or
        :class:`~qpytorch.likelihoods.FixedNoiseGaussianLikelihood` (Gaussian observations, with the noise fixed at
        its current value: exact posterior, Matheron's rule), any other likelihood (whose `forward` gives the law of
        :math:`\mathbf y` given :math:`\mathbf f`), or a function of :math:`\mathbf f` (`... x m`) returning the
        log-likelihood (`...`).
    :param index: The observed sites (`m` indices), for :math:`\mathbf f=\mathbf u[\text{index}]`.
    :param operator: A dense observation operator :math:`\mathbf H` (`m x n`). With neither `index` nor `operator`,
        every site is observed.
    :param jitter: Added to the diagonal of :math:`\mathbf K` before its Cholesky factorization.
    """

    def __init__(
        self,
        covariance,
        mean: Union[Tensor, Number],
        power: Union[Tensor, Number],
        targets: Optional[Tensor],
        likelihood: Union[Likelihood, Callable[[Tensor], Tensor]],
        index: Optional[Tensor] = None,
        operator: Optional[Tensor] = None,
        jitter: float = 0.0,
    ):
        K = covariance.to_dense() if hasattr(covariance, "to_dense") else torch.as_tensor(covariance)
        if not K.is_floating_point():
            K = K.to(torch.get_default_dtype())
        K = K.detach()
        self.dtype, self.device = K.dtype, K.device
        self.n = n = K.shape[-1]
        if jitter:
            K = K + jitter * torch.eye(n, dtype=self.dtype, device=self.device)
        self.covariance = K
        self.L = torch.linalg.cholesky(K)
        self.mean = torch.as_tensor(mean, dtype=self.dtype, device=self.device).detach().expand(n).contiguous()
        self.power = float(power)
        if not 0.0 < self.power <= 2.0:
            raise ValueError(f"The power must be in (0, 2] (got {self.power}).")
        self.degenerate = abs(self.power - 2.0) < 1e-12
        self.kappa = 1.0 if self.degenerate else float(qexponential_kappa(self.power))
        if index is not None and operator is not None:
            raise ValueError("Give at most one of index (the observed sites) and operator (a dense operator).")
        self.index = None if index is None else torch.as_tensor(index, dtype=torch.long, device=self.device)
        self.operator = None if operator is None else torch.as_tensor(operator, dtype=self.dtype, device=self.device)
        m = self.observe(self.mean).numel()
        self.targets, keep = _observed_targets(targets, m, likelihood, self.dtype, self.device)
        noise = _gaussian_noise(likelihood, m, self.dtype, self.device)
        if keep is not None:  # missing targets: leave those observations out
            if self.operator is not None:
                self.operator = self.operator[keep]
            else:
                self.index = keep if self.index is None else self.index[keep]
            noise = None if noise is None else noise[keep]
        self.HL = self.observe(self.L.mT).mT.contiguous()  # H L (m x n)
        self.m = self.HL.shape[0]
        self.Hmu = self.observe(self.mean)
        self.gaussian = noise is not None
        if self.gaussian:
            self._setup_gaussian(noise)
        else:
            self._log_likelihood = _likelihood_function(likelihood, self.targets)

    # ---------------------------------------------------------------- the observation model
    def observe(self, u: Tensor) -> Tensor:
        r""":math:`\mathbf f=\mathbf H\mathbf u` for `u` (`... x n`)."""
        if self.index is not None:
            return u[..., self.index]
        if self.operator is not None:
            return u @ self.operator.mT
        return u

    def log_likelihood(self, f: Tensor) -> Tensor:
        r"""The log-likelihood of :math:`\mathbf f=\mathbf H\mathbf u` (`... x m`), up to a constant."""
        if self.gaussian:
            return -0.5 * ((self._w_target - f * self._w) ** 2).sum(-1)
        return self._log_likelihood(f)

    def _setup_gaussian(self, noise: Tensor) -> None:
        r"""
        Whitened Gaussian observations: with :math:`\mathbf W=\mathbf D^{-1/2}` (:math:`\mathbf D` the noise variances),
        :math:`\mathbf W\mathbf H\mathbf K\mathbf H^\top\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^\top`.
        """
        self.noise = noise
        self._w = noise.rsqrt()
        self._w_target = self._w * self.targets
        self._w_res = self._w_target - self._w * self.Hmu  # whitened residual at the prior mean
        self._WHL = self._w.unsqueeze(-1) * self.HL  # W H L (m x n)
        lam, V = torch.linalg.eigh(self._WHL @ self._WHL.mT)
        self._lam, self._V = lam.clamp_min(0.0), V
        self._LiKxV = self._WHL.mT @ V  # L^{-1} K H' W V = L' H' W V (n x m)
        self._y_eig = V.mT @ self._w_res

    def _check_targets(self) -> None:
        if self.targets is None and self.gaussian:
            raise ValueError("Gaussian observations need the targets.")

    # ---------------------------------------------------------------- exact posterior (Gaussian observations)
    def _log_lik_xi(self, s: Tensor) -> Tensor:
        r""":math:`\log p(\mathbf y\mid\xi)` up to a constant at :math:`s=\log\xi` (`J`)."""
        a = self._lam * torch.exp(-s).unsqueeze(-1) + 1.0  # eigenvalues of the whitened covariance, J x m
        return -0.5 * (a.log() + self._y_eig**2 / a).sum(-1)

    def posterior_mixing(self, num_nodes: int = 1024, chunk: int = 2048):
        r"""
        A quadrature rule for :math:`p(\xi\mid\mathbf y)\propto F_q(\xi)\,\mathcal N(\mathbf y;\mathbf H\boldsymbol\mu,
        \mathbf H\mathbf K\mathbf H^\top/\xi+\mathbf D)` (Gaussian observations): the window where the log density of
        :math:`s=\log\xi` is within 50 of its maximum (on the table nodes of :math:`\log p(s)`, extended beyond the
        table where badly scaled data put the mass), then `num_nodes` equally spaced nodes on it (trapezoid rule).

        :return: nodes :math:`\xi_j` and normalized weights (`J`), nodes of negligible weight left out.
        """
        if not self.gaussian:
            raise ValueError("The exact posterior needs Gaussian observations.")
        if self.degenerate:
            one = torch.ones(1, dtype=self.dtype, device=self.device)
            return one, one
        table = _log_density_table(self.power, self.device)

        def log_post(s: Tensor) -> Tensor:
            return table(s.to(torch.float64)).to(self.dtype) + self._log_lik_xi(s)

        nodes, log_w = _posterior_nodes(log_post, self.power, num_nodes, 50.0, self.dtype, self.device, chunk)
        trap = torch.ones_like(nodes)
        trap[0] = trap[-1] = 0.5
        log_w = log_w + trap.log()
        weights = torch.exp(log_w - torch.logsumexp(log_w, 0))
        keep = weights > 1e-12 * weights.max()
        return nodes[keep].exp(), weights[keep] / weights[keep].sum()

    def _matheron(self, z0: Tensor, eps: Tensor, xi: Tensor) -> Tensor:
        r"""
        :math:`\mathbf z=\mathbf L^{-1}(\mathbf u-\boldsymbol\mu)` for draws of :math:`\mathbf u\mid\xi,\mathbf y` by
        Matheron's rule, from standard normal `z0` (`... x n`) and `eps` (`... x m`), :math:`\xi` (`...`).
        """
        root = xi.sqrt().unsqueeze(-1)
        t = (self._w_res - (z0 @ self._WHL.mT) / root - eps) @ self._V
        return z0 / root + (t / (self._lam + xi.unsqueeze(-1))) @ self._LiKxV.mT

    def exact(
        self,
        num_draws: int = 10000,
        level: float = 0.95,
        generator: Optional[torch.Generator] = None,
        num_nodes: int = 1024,
        joint: bool = True,
    ) -> Dict[str, Union[Tensor, float]]:
        r"""
        The posterior of :math:`\mathbf u` for Gaussian observations: a mixture over the nodes of
        :meth:`posterior_mixing` of the Gaussian laws of :math:`\mathbf u\mid\xi,\mathbf y`.

        :param num_draws: Number of draws of :math:`\mathbf u\mid\mathbf y`.
        :param level: Level of the pointwise band.
        :param generator: Random number generator for the draws.
        :param num_nodes: Nodes of the quadrature over :math:`\xi`.
        :param joint: Joint draws (by Matheron's rule); `False`: draws of the marginal laws at each site given the
            drawn :math:`\xi` (cheaper).
        :return: dict with `mean`, `sd`, `lower`, `upper` (`n`), `draws` (`num_draws x n`), `inv_xi`
            (:math:`\mathbb E[\xi^{-1}\mid\mathbf y]`), the rule (`xi`, `weights`) and `time` (seconds).
        """
        self._check_targets()
        start = time.perf_counter()
        xis, W = self.posterior_mixing(num_nodes)
        KxV = self.L @ self._LiKxV  # K H' W V
        b = 1.0 / (self._lam + xis.unsqueeze(-1))  # J x m
        means = self.mean + (b * self._y_eig) @ KxV.mT  # J x n
        var = (self.covariance.diagonal() - b @ (KxV**2).mT) / xis.unsqueeze(-1)
        sds = var.clamp_min(0).sqrt()
        mean = W @ means
        sd = (W @ (sds**2 + means**2) - mean**2).clamp_min(0).sqrt()

        def quantile(p):
            lo, hi = (means - 10 * sds).min(0).values, (means + 10 * sds).max(0).values
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                below = W @ torch.special.ndtr((mid - means) / sds.clamp_min(1e-300)) < p
                lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
            return 0.5 * (lo + hi)

        lower, upper = quantile((1 - level) / 2), quantile((1 + level) / 2)
        j = torch.multinomial(W, num_draws, replacement=True, generator=generator)
        if joint:
            z0 = torch.randn(num_draws, self.n, dtype=self.dtype, device=self.device, generator=generator)
            eps = torch.randn(num_draws, self.m, dtype=self.dtype, device=self.device, generator=generator)
            draws = self.mean + self._matheron(z0, eps, xis[j]) @ self.L.mT
        else:
            draws = torch.randn(num_draws, self.n, dtype=self.dtype, device=self.device, generator=generator)
            draws = draws.mul_(sds[j]).add_(means[j])
        inv_xi = float(W @ (1.0 / xis))
        return dict(
            mean=mean,
            sd=sd,
            lower=lower,
            upper=upper,
            draws=draws,
            inv_xi=inv_xi,
            xi=xis,
            weights=W,
            time=time.perf_counter() - start,
        )

    # ---------------------------------------------------------------- Gibbs
    def gibbs(
        self,
        num_sweeps: int,
        burn: int = 0,
        thin: int = 1,
        generator: Optional[torch.Generator] = None,
        tau: float = 0.7,
        num_mh: int = 2,
    ) -> Dict[str, Union[Tensor, float]]:
        r"""
        Gibbs sampling of :math:`(\mathbf u,\xi)` (Algorithm 2 of the consistent Q-EP paper): each sweep draws
        :math:`\mathbf u\mid\xi,\mathbf y` (exactly by Matheron's rule for Gaussian observations, by elliptical slice
        sampling with the prior :math:`\mathcal N(\boldsymbol\mu,\mathbf K/\xi)` otherwise), then
        :math:`\xi\mid\mathbf u\sim F_q^{(n,r)}`, :math:`r=(\mathbf u-\boldsymbol\mu)^\top\mathbf K^{-1}
        (\mathbf u-\boldsymbol\mu)`, and makes `num_mh` interweaving random-walk Metropolis moves on :math:`\log\xi`
        (step `tau`) with the white noise :math:`\sqrt\xi\,\mathbf L^{-1}(\mathbf u-\boldsymbol\mu)` fixed.

        :param num_sweeps: Number of sweeps.
        :param burn: Sweeps discarded at the start.
        :param thin: Keep every `thin`-th sweep after the burn-in.
        :param generator: Random number generator (on the device of the model).
        :return: dict with the kept draws `u` (`S x n`) and `inv_xi` (:math:`1/\xi`, `S`), `time` (seconds) and
            `acc_mh` (the acceptance rate of the interweaving moves; NaN for :math:`q=2`).
        """
        self._check_targets()
        n, m, dt, dev = self.n, self.m, self.dtype, self.device
        q, mixing = self.power, not self.degenerate
        table = _log_density_table(q, torch.device("cpu")) if mixing else None
        uniform = _Uniforms(generator, dev, dt)
        s = -math.log(self.kappa)  # xi = 1 / kappa_q
        z = torch.zeros(n, dtype=dt, device=dev)
        if not self.gaussian:
            ll = float(self._log_likelihood(self.Hmu))
            _check_start(ll)
        kept_z, kept_s, accepted = [], [], 0
        start = time.perf_counter()
        for it in range(num_sweeps):
            k = it % _BLOCK
            if k == 0:
                size = min(_BLOCK, num_sweeps - it)
                normals = torch.randn(size, n + m, dtype=dt, device=dev, generator=generator)
                steps = torch.randn(size, num_mh, dtype=torch.float64, device=dev, generator=generator)
                steps = steps.mul_(tau).tolist()
            root = math.exp(0.5 * s)
            # u | xi, y
            if self.gaussian:
                z0, eps = normals[k, :n], normals[k, n:]
                t = (self._w_res - (self._WHL @ z0) / root - eps) @ self._V
                z = z0 / root + self._LiKxV @ (t / (self._lam + root * root))
            else:
                z, ll = elliptical_slice(
                    z, normals[k, :n] / root, lambda x: float(self._log_likelihood(self.Hmu + self.HL @ x)), ll, uniform
                )
            if mixing:
                # xi | u
                s = _draw_log_xi(q, float(n), float(z @ z), generator)
                # interweaving moves on s with the white noise e^{s/2} z fixed: z(s') = z e^{(s - s')/2}
                a = self.HL @ z
                if self.gaussian:
                    aw = a * self._w
                    B, C = float(self._w_res @ aw), float(aw @ aw)

                    def log_lik(c):
                        return c * B - 0.5 * c * c * C

                else:

                    def log_lik(c):
                        return float(self._log_likelihood(self.Hmu + c * a))

                s0, c0 = s, 1.0
                l0, p0 = log_lik(1.0) if self.gaussian else ll, table.log_density_float(s)
                for step in steps[k]:
                    s1 = s0 + step
                    c1 = math.exp(0.5 * (s - s1))
                    l1, p1 = log_lik(c1), table.log_density_float(s1)
                    if math.log(uniform()) < l1 - l0 + p1 - p0:
                        s0, c0, l0, p0 = s1, c1, l1, p1
                        accepted += 1
                if c0 != 1.0:
                    z = z * c0
                s = s0
                if not self.gaussian:
                    ll = l0
            if it >= burn and (it - burn) % thin == 0:
                kept_z.append(z)
                kept_s.append(s)
        u = self.mean + torch.stack(kept_z) @ self.L.mT if kept_z else self.mean.new_zeros(0, n)
        inv_xi = torch.exp(-torch.tensor(kept_s, dtype=dt, device=dev))
        elapsed = time.perf_counter() - start
        acc = accepted / max(1, num_mh * num_sweeps) if mixing else float("nan")
        return dict(u=u, inv_xi=inv_xi, time=elapsed, acc_mh=acc)

    # ---------------------------------------------------------------- white-noise pCN
    def wn_pcn(
        self,
        num_iter: int,
        burn: int = 0,
        thin: int = 1,
        generator: Optional[torch.Generator] = None,
        num_chains: int = 10,
        beta: float = 0.05,
        target: float = 0.25,
        init: Optional[Tensor] = None,
    ) -> Dict[str, Union[Tensor, float]]:
        r"""
        Preconditioned Crank-Nicolson on the white noise :math:`(\mathbf x,w)\sim\mathcal N(\mathbf 0,\mathbf I_{n+1})`
        of :math:`\mathbf u=\boldsymbol\mu+\mathbf L\mathbf x/\sqrt\xi`, :math:`\xi=F_q^{-1}(\Phi(w))` (for :math:`q=2`,
        :math:`\xi=1` and :math:`\mathbf x` only): the proposal
        :math:`\sqrt{1-\beta^2}\,(\mathbf x,w)+\beta\,\boldsymbol\epsilon` is accepted with probability
        :math:`\min(1,e^{\ell'-\ell})`. The chains run vectorized; during the burn-in the step size :math:`\beta` is
        adapted by Robbins-Monro towards the acceptance rate `target`.

        :param num_iter: Number of iterations.
        :param burn: Iterations of burn-in (adaptation), then discarded.
        :param thin: Keep every `thin`-th iteration after the burn-in.
        :param generator: Random number generator (on the device of the model).
        :param num_chains: Number of chains.
        :param beta: Initial step size.
        :param target: Target acceptance rate.
        :param init: The starting states of the chains: the white noise :math:`(\mathbf x,w)` (`num_chains x (n+1)`,
            or `n+1` for all chains; :math:`\mathbf x` only, `n`, for :math:`q=2`). Default: draws of the prior.
        :return: dict with the kept draws `u` (`num_chains x S x n`) and `inv_xi` (`num_chains x S`), `time`
            (seconds), `acceptance` (the mean acceptance rate after the burn-in) and `beta` (the final step size).
        """
        self._check_targets()
        n, C, dt, dev = self.n, num_chains, self.dtype, self.device
        mixing = not self.degenerate
        use_numpy = dev.type == "cpu"
        table = _white_noise_map(self.power, dev) if mixing else None

        def log_xi(w: Tensor) -> Tensor:  # s = log F^{-1}(Phi(w))
            if use_numpy:
                return torch.from_numpy(table.numpy(w.numpy())).to(dt)
            return table(w).to(dt)

        gaussian = self.gaussian
        HLt = (self._WHL if gaussian else self.HL).mT.contiguous()  # n x m

        def log_lik(x: Tensor, s: Tensor) -> Tensor:
            g = x[:, :n] @ HLt
            h = torch.exp(-0.5 * s).unsqueeze(-1)
            if gaussian:
                r = torch.addcmul(self._w_res, g, h, value=-1.0)
                return torch.linalg.vecdot(r, r).mul_(-0.5)
            return self._log_likelihood(torch.addcmul(self.Hmu, g, h))

        dim = n + 1 if mixing else n
        x = _initial_state(init, C, dim, dt, dev, generator)
        s = log_xi(x[:, n]) if mixing else torch.zeros(C, dtype=dt, device=dev)
        ll = log_lik(x, s)
        _check_start(ll, chains=True)
        if not 0.0 < beta <= 1.0:
            raise ValueError(f"The step size beta must be in (0, 1], got {beta}.")
        if not 0.0 < target < 1.0:
            raise ValueError(f"The target acceptance rate must be in (0, 1), got {target}.")
        log_beta = math.log(beta)
        kept_x, kept_s, acc, num_kept = [], [], 0.0, 0
        start = time.perf_counter()
        for it in range(num_iter):
            k = it % _BLOCK
            if k == 0:
                size = min(_BLOCK, num_iter - it)
                noise = torch.randn(size, C, dim, dtype=dt, device=dev, generator=generator)
                log_u = torch.rand(size, C, dtype=dt, device=dev, generator=generator).log_()
            b = math.exp(log_beta)
            c = math.sqrt(max(0.0, 1.0 - b * b))
            xp = torch.mul(x, c).add_(noise[k], alpha=b)
            sp = log_xi(xp[:, n]) if mixing else s
            lp = log_lik(xp, sp)
            ok = log_u[k] < lp - ll
            x = torch.where(ok.unsqueeze(-1), xp, x)
            ll = torch.where(ok, lp, ll)
            if mixing:
                s = torch.where(ok, sp, s)
            if it < burn:
                log_beta = robbins_monro(log_beta, int(ok.sum()) / C, target, it)
            elif (it - burn) % thin == 0:
                acc += int(ok.sum()) / C
                num_kept += 1
                kept_x.append(x[:, :n])
                kept_s.append(s)
        if kept_x:
            xs, ss = torch.stack(kept_x, 1), torch.stack(kept_s, 1)  # C x S x ...
            u = self.mean + (xs @ self.L.mT) * torch.exp(-0.5 * ss).unsqueeze(-1)
            inv_xi = torch.exp(-ss)
        else:
            u, inv_xi = self.mean.new_zeros(C, 0, n), self.mean.new_zeros(C, 0)
        elapsed = time.perf_counter() - start
        return dict(u=u, inv_xi=inv_xi, time=elapsed, acceptance=acc / max(1, num_kept), beta=math.exp(log_beta))
