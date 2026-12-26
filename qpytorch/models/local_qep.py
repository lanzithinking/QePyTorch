#!/usr/bin/env python3

r"""
Linear-Gaussian models with a local consistent Q-EP prior on basis coefficients: MAP (EM), variational Bayes and
Gibbs sampling.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional, Union

import numpy as np
import torch
from torch import Tensor

from ..distributions import LocalQExponential, QExponentialMixing

__all__ = ["LocalQEPLinearModel"]


class LocalQEPLinearModel:
    r"""
    A linear model with Gaussian noise and a local consistent Q-EP prior
    (:class:`~qpytorch.distributions.LocalQExponential`) on the coefficients :math:`\mathbf w\in\mathbb R^L`:

    .. math::

        \mathbf y=\mathbf H\mathbf w+\boldsymbol\epsilon,\quad \boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\sigma^2
        \mathbf I_m),\qquad w_j=d_j^{1/2}u_j,\quad \mathbf u_g\mid\xi_g\sim\mathcal N(\mathbf 0,s\mathbf I_{n_g}/
        \xi_g),\ \xi_g\overset{iid}\sim F_q .

    :math:`\mathbf H` maps the coefficients to the data (a design matrix, or a forward operator times a basis, as in
    linear inverse problems), :math:`d_j` are prior variances (e.g. :meth:`~qpytorch.utils.local_mixing.WaveletFrame.
    variances` of a Matern spectrum) and the groups :math:`g` share mixing variables
    (:mod:`qpytorch.utils.local_mixing`). One group with the cosine basis and :math:`d=\lambda` is the consistent
    Q-EP with the Matern kernel; :math:`q=2` is the Gaussian prior. Given :math:`\boldsymbol\xi` everything is
    Gaussian, and the conditional laws of the mixing variables are tilted, :math:`\xi_g\mid\mathbf u\sim
    F_q^{(n_g,r_g)}`, :math:`r_g=|\mathbf u_g|^2/s`. Three inference methods use this:

    * :meth:`map`: the mode of the marginal posterior of :math:`\mathbf u` (:math:`\boldsymbol\xi` integrated out) by
      EM, a sequence of weighted ridge regressions with weights
      :math:`\mathbb E[\xi_g\mid\mathbf u_g]=M_{n_g+2}(r_g)/M_{n_g}(r_g)` (for :math:`q=1` and :math:`n_g=1`, a
      weighted :math:`\ell_1` fit);
    * :meth:`vb`: mean-field variational Bayes :math:`q(\mathbf u)\prod_gq(\xi_g)` by coordinate ascent, with
      :math:`q(\xi_g)=F_q^{(n_g,\bar r_g)}` and an exact evidence lower bound (the log evidence for :math:`q=2`);
      with `learn=True`, :math:`s` and :math:`\sigma^2` are learned by variational EM;
    * :meth:`gibbs`: Gibbs sampling of :math:`(\mathbf u,\boldsymbol\xi)`.

    The model is stored by its sufficient statistics :math:`\mathbf H^\top\mathbf H`, :math:`\mathbf H^\top\mathbf y`,
    :math:`|\mathbf y|^2` and :math:`m`, and every step is a dense `L x L` Cholesky factorization.

    :param gram: :math:`\mathbf H^\top\mathbf H` (`L x L`).
    :param rhs: :math:`\mathbf H^\top\mathbf y` (`L`).
    :param yy: :math:`|\mathbf y|^2`.
    :param num_data: :math:`m`, the number of observations.
    :param groups: Group label of each coefficient (`L`).
    :param power: The power :math:`q\in(0,2]`.
    :param variances: Prior variances :math:`d_j` (`L`; default 1).
    :param noise: A fixed noise variance :math:`\sigma^2` (default: learned by :meth:`vb` with `learn=True`, or given to
        each method).
    """

    def __init__(
        self,
        gram: Tensor,
        rhs: Tensor,
        yy: Union[float, Tensor],
        num_data: int,
        groups,
        power: Union[float, Tensor] = 1.0,
        variances: Optional[Tensor] = None,
        noise: Optional[float] = None,
    ):
        L = rhs.numel()
        self.dtype, self.device = rhs.dtype, rhs.device
        self.L, self.m, self.yy = L, int(num_data), float(yy)
        d = torch.ones(L, dtype=self.dtype, device=self.device) if variances is None else variances.to(rhs)
        self.variances = d
        self.sd = d.sqrt()
        Gu = self.sd[:, None] * gram.to(rhs) * self.sd[None, :]
        self.Gu = 0.5 * (Gu + Gu.T)
        self.bu = self.sd * rhs.reshape(-1)
        self.groups = groups
        self.power = power
        self.noise = noise
        self._unit = LocalQExponential(torch.zeros(L, dtype=self.dtype, device=self.device), 1.0, groups, power)
        self.gid, self.G, self.sizes = self._unit.gid, self._unit.num_groups, self._unit.group_sizes

    @classmethod
    def from_data(cls, H: Tensor, y: Tensor, groups, power=1.0, variances=None, noise=None) -> "LocalQEPLinearModel":
        """The model for data `y` (`m`) and a matrix `H` (`m x L`)."""
        y = y.reshape(-1)
        return cls(H.T @ H, H.T @ y, float(y @ y), y.numel(), groups, power, variances, noise)

    # -------------------------------------------------- helpers
    def prior(self, s: float) -> LocalQExponential:
        r"""The prior of the whitened coefficients :math:`\mathbf u` with scale :math:`s`."""
        return LocalQExponential(
            torch.zeros(self.L, dtype=self.dtype, device=self.device), math.sqrt(s), self.groups, self.power
        )

    def coefficients(self, u: Tensor) -> Tensor:
        r""":math:`\mathbf w=d^{1/2}\odot\mathbf u` for `u` (`... x L`)."""
        return self.sd * u

    def _noise(self, noise):
        if noise is not None:
            return float(noise)
        if self.noise is not None:
            return float(self.noise)
        raise ValueError("Give the noise variance (or learn it with vb(..., learn=True)).")

    def _chol(self, prec: Tensor, s2: float) -> Tensor:
        P = self.Gu / s2
        P.diagonal().add_(prec)
        R, info = torch.linalg.cholesky_ex(P)
        if int(info) != 0:
            raise RuntimeError("The posterior precision is not positive definite.")
        return R

    def _quad(self, u: Tensor) -> float:
        r""":math:`|\mathbf y-\mathbf Hd^{1/2}\mathbf u|^2`."""
        return self.yy - 2 * float(self.bu @ u) + float(u @ (self.Gu @ u))

    def neg_log_posterior(self, u: Tensor, s: float, noise: Optional[float] = None) -> float:
        r"""
        Negative log marginal posterior of :math:`\mathbf u` (:math:`\boldsymbol\xi` integrated out), up to a
        constant.
        """
        s2 = self._noise(noise)
        prior = self.prior(s)
        return 0.5 * self._quad(u) / s2 - float(prior.log_M_groups(prior.mahalanobis(u)).sum())

    # -------------------------------------------------- MAP
    def map(
        self,
        s: float,
        noise: Optional[float] = None,
        u0: Optional[Tensor] = None,
        max_iter: int = 500,
        tol: float = 1e-8,
        verbose: bool = False,
    ) -> dict:
        r"""
        EM for the mode of the marginal posterior of :math:`\mathbf u` at the prior scale `s` and the noise variance,
        from `u0` (default: the ridge solution with unit weights). Returns a dict with `u`, the coefficients `w`, the
        weights :math:`\mathbb E[\xi_g\mid\mathbf u_g]`, the negative log posterior (`nlp`, and its trace), the number
        of iterations.
        """
        s2 = self._noise(noise)
        prior = self.prior(s)
        if u0 is None:
            R = self._chol(torch.full((self.L,), 1.0 / s, dtype=self.dtype, device=self.device), s2)
            u0 = torch.cholesky_solve((self.bu / s2)[:, None], R)[:, 0]
        u = self._start(u0)
        nlps, t0, step = [self.neg_log_posterior(u, s, s2)], time.time(), math.inf
        for it in range(max_iter):
            W = prior.mixing_weights(u)
            R = self._chol(prior.expand_groups(W) / s, s2)
            un = torch.cholesky_solve((self.bu / s2)[:, None], R)[:, 0]
            step = float((un - u).abs().max() / u.abs().max().clamp_min(1e-300))
            u = un
            nlps.append(self.neg_log_posterior(u, s, s2))
            if verbose and (it < 3 or it % 20 == 0):
                print(f"map-em {it}: nlp {nlps[-1]:.4f} step {step:.2e} ({time.time() - t0:.1f}s)")  # noqa: T001
            if step < tol or abs(nlps[-2] - nlps[-1]) < tol * max(1.0, abs(nlps[-1])):
                break
        return dict(
            u=u, w=self.coefficients(u), weights=prior.mixing_weights(u), nlp=nlps[-1], nlp_trace=np.array(nlps),
            iterations=it + 1, seconds=time.time() - t0,
        )

    # -------------------------------------------------- VB
    def vb(
        self,
        s: float,
        noise: Optional[float] = None,
        learn: bool = False,
        max_iter: int = 200,
        tol: float = 1e-3,
        verbose: bool = False,
        Exi: Optional[Tensor] = None,
    ) -> dict:
        r"""
        Mean-field VB at the prior scale `s` and the noise variance `noise`, or variational EM over them from these
        values (`learn=True`; the noise variance of the model, if it was given, stays fixed), starting from
        :math:`\mathbb E_q\xi_g` = `Exi` (`G`; default: ones), e.g. the `Exi` of an earlier result. The ELBO

        .. math::

            \mathbb E_q\log p(\mathbf y\mid\mathbf u)+\mathrm H[q(\mathbf u)]+\sum_g\Big[\log M_{n_g}(\bar r_g)
            -\frac{n_g}2\log(2\pi s)\Big],\qquad \bar r_g=\mathbb E_q|\mathbf u_g|^2/s,

        is exact (the log evidence for :math:`q=2`). Returns a dict with the mean `m` and the marginal variances `S`
        of :math:`q(\mathbf u)`, the mean `w` of the coefficients, :math:`\mathbb E_q\xi_g` (`Exi`), `rbar`, the
        `elbo` (and its trace), `s`, `noise`, the Cholesky factor `R` of the precision of :math:`q(\mathbf u)`. All of
        them belong to the last evaluated iterate (with `learn=True` and no convergence within `max_iter`, the scale
        and noise are those at which `m`, `S` and the ELBO were computed, not the next M-step update).
        """
        if int(max_iter) < 1:
            raise ValueError(f"max_iter must be at least 1, got {max_iter}.")
        fixed = self.noise
        if fixed is not None:
            s2 = float(fixed)
        elif noise is not None:
            s2 = float(noise)
            fixed = None if learn else s2
        elif learn:
            s2 = 0.1 * self.yy / self.m
        else:
            raise ValueError("Give the noise variance (or learn it with learn=True).")
        s = float(s)
        L = self.L
        if Exi is None:
            Exi = torch.ones(self.G, dtype=self.dtype, device=self.device)
        else:
            Exi = torch.as_tensor(Exi, dtype=self.dtype, device=self.device)
            if Exi.shape != (self.G,):
                raise ValueError(f"Exi must have one entry per group ({self.G}), got shape {tuple(Exi.shape)}.")
        trace, elbo_prev, t0 = [], -math.inf, time.time()
        state = R = None
        for it in range(max_iter):
            state = R = None  # the factor of the previous iterate is not needed: free it before the next one
            prior = self.prior(s)
            prec = prior.expand_groups(Exi) / s
            R = self._chol(prec, s2)
            m = torch.cholesky_solve((self.bu / s2)[:, None], R)[:, 0]
            S = torch.cholesky_inverse(R).diagonal().clone()
            logdetS = -2.0 * float(torch.log(R.diagonal()).sum())
            Eu2 = prior.group_sum(m * m + S)
            rbar = Eu2 / s
            trGS = s2 * (L - float(prec @ S))  # tr(Gu S) from P S = I
            quad = self._quad(m) + trGS
            elik = -0.5 * self.m * math.log(2 * math.pi * s2) - 0.5 * quad / s2
            elbo = (
                elik + 0.5 * logdetS + 0.5 * L * (1 + math.log(2 * math.pi)) + float(prior.log_M_groups(rbar).sum())
                - 0.5 * L * math.log(2 * math.pi * s)
            )
            trace.append(elbo)
            if verbose and (it < 3 or it % 10 == 0):
                print(f"vb {it}: elbo {elbo:.3f} s {s:.4g} noise {s2:.4g} ({time.time() - t0:.1f}s)")  # noqa: T001
            done = abs(elbo - elbo_prev) < tol
            elbo_prev = elbo
            # the state of this iterate (q(xi) updated at its scale): what is returned
            state = dict(m=m, S=S, rbar=rbar, elbo=elbo, s=s, noise=s2, R=R, Exi=prior.mixing_weights(r=rbar))
            if done or it == max_iter - 1:
                break
            if learn:
                if fixed is None:
                    s2 = quad / self.m
                s = self._update_scale(Eu2, s)
            Exi = self.prior(s).mixing_weights(r=Eu2 / s)
        return dict(
            state, w=self.coefficients(state["m"]), elbo_trace=np.array(trace), iterations=it + 1,
            seconds=time.time() - t0, converged=bool(done),
        )

    def _update_scale(self, Eu2: Tensor, s: float) -> float:
        """argmax over s of sum_g log M_{n_g}(Eu2_g / s) - (L/2) log s (golden-section search in log s)."""
        L = self.L
        if self._unit.is_gaussian:
            return float(Eu2.sum()) / L
        unit = self._unit

        def f(ls):
            return float(unit.log_M_groups(Eu2 / math.exp(ls)).sum()) - 0.5 * L * ls

        lo, hi = math.log(s) - 6.0, math.log(s) + 6.0
        g = (math.sqrt(5) - 1) / 2
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        fa, fb = f(a), f(b)
        for _ in range(80):
            if fa > fb:
                hi, b, fb = b, a, fa
                a = hi - g * (hi - lo)
                fa = f(a)
            else:
                lo, a, fa = a, b, fb
                b = lo + g * (hi - lo)
                fb = f(b)
            if hi - lo < 1e-9:
                break
        return math.exp(0.5 * (lo + hi))

    def vb_samples(self, result: dict, num_samples: int, generator: Optional[torch.Generator] = None) -> Tensor:
        r"""Draws of the coefficients :math:`\mathbf w` from :math:`q(\mathbf u)` of a :meth:`vb` result (`num x L`)."""
        eps = torch.randn(self.L, num_samples, generator=generator, dtype=self.dtype, device=self.device)
        u = result["m"][:, None] + torch.linalg.solve_triangular(result["R"].T, eps, upper=True)
        return self.coefficients(u.T)

    # -------------------------------------------------- Gibbs
    def gibbs(
        self,
        s: float,
        noise: Optional[float] = None,
        num_samples: int = 1000,
        burn: int = 200,
        thin: int = 1,
        u0: Optional[Tensor] = None,
        on_sample: Optional[Callable[[Tensor], None]] = None,
        verbose: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Optional[Tensor]:
        r"""
        Gibbs sampler of :math:`(\mathbf u,\boldsymbol\xi)`: :math:`\xi_g\mid\mathbf u\sim F_q^{(n_g,r_g)}` (inverse CDF
        on QPyTorch's quadrature grid), then :math:`\mathbf u\mid\boldsymbol\xi,\mathbf y` Gaussian. Returns the kept
        draws of the coefficients :math:`\mathbf w` (`num_samples x L`), or passes each to `on_sample` (and returns
        None) to save memory. All random numbers come from `generator` (default: the global one).

        The chain starts from `u0`, or by default from a few EM steps towards the MAP estimate (:meth:`map`). Where
        that leaves a group exactly at zero whose conditional law :math:`F_q^{(n_g,0)}` is improper
        (:math:`n_g\ge q+1`, e.g. coefficients the data do not see), it starts instead from a draw of
        :math:`\mathbf u\mid\boldsymbol\xi=\mathbf 1,\mathbf y` (from `generator`); a given `u0` with such groups is
        refused.

        For :math:`q=2` the posterior of :math:`\mathbf u` is Gaussian: the draws are `num_samples` independent exact
        draws from it (one Cholesky factor), and `burn`, `thin` and `u0` have no effect.
        """
        s2 = self._noise(noise)
        prior = self.prior(s)
        t0 = time.time()
        if prior.is_gaussian:
            return self._gaussian_draws(prior, s, s2, num_samples, on_sample, verbose, generator, t0)
        sizes = self.sizes.to(self.dtype)
        if u0 is None:
            u = self.map(s, s2, max_iter=20)["u"]
            if self._improper(prior, u, sizes).any():  # e.g. unobserved groups at zero: from u | xi = 1, y
                R = self._chol(torch.full((self.L,), 1.0 / s, dtype=self.dtype, device=self.device), s2)
                eps = torch.randn(self.L, 1, generator=generator, dtype=self.dtype, device=self.device)
                mean = torch.cholesky_solve((self.bu / s2)[:, None], R)
                u = (mean + torch.linalg.solve_triangular(R.T, eps, upper=True))[:, 0]
        else:
            u = self._start(u0)
            bad = self._improper(prior, u, sizes)
            if bad.any():
                groups = bad.nonzero().flatten()[:5].tolist()
                raise ValueError(
                    f"u0 is zero on groups {groups}{' ...' if int(bad.sum()) > 5 else ''} of size >= q + 1, where the "
                    "conditional law of the mixing variable is improper; start elsewhere (or leave u0 out)."
                )
        kept = []
        n_iter = burn + num_samples * thin
        for it in range(n_iter):
            xi = QExponentialMixing(self.power, nu=sizes, rho=prior.mahalanobis(u)).sample(generator=generator)
            R = self._chol(prior.expand_groups(xi) / s, s2)
            eps = torch.randn(self.L, 1, generator=generator, dtype=self.dtype, device=self.device)
            mean = torch.cholesky_solve((self.bu / s2)[:, None], R)
            u = (mean + torch.linalg.solve_triangular(R.T, eps, upper=True))[:, 0]
            if it >= burn and (it - burn) % thin == thin - 1:
                w = self.coefficients(u)
                if on_sample is None:
                    kept.append(w)
                else:
                    on_sample(w)
            if verbose and (it + 1) % max(1, n_iter // 10) == 0:
                print(f"gibbs {it + 1}/{n_iter} ({time.time() - t0:.1f}s)")  # noqa: T001
        return torch.stack(kept) if on_sample is None else None

    def _start(self, u0) -> Tensor:
        """A starting point `u0` (`L`) as a tensor of the model: its dtype and device, a copy."""
        u = torch.as_tensor(u0).to(dtype=self.dtype, device=self.device).reshape(-1).clone()
        if u.numel() != self.L:
            raise ValueError(f"u0 has {u.numel()} entries for {self.L} coefficients.")
        return u

    def _improper(self, prior: LocalQExponential, u: Tensor, sizes: Tensor) -> Tensor:
        """The groups where xi_g | u is improper: r_g = 0 and n_g >= q + 1 (none for q = 2)."""
        if prior.is_gaussian:
            return torch.zeros(self.G, dtype=torch.bool, device=self.device)
        return (prior.mahalanobis(u) == 0) & (sizes >= float(torch.as_tensor(self.power)) + 1.0)

    def _gaussian_draws(self, prior, s, s2, num_samples, on_sample, verbose, generator, t0, block: int = 64):
        r"""Independent exact draws of :math:`\mathbf w` from the Gaussian posterior (:math:`q=2`, :math:`\xi=1`)."""
        xi = torch.ones(self.G, dtype=self.dtype, device=self.device)
        R = self._chol(prior.expand_groups(xi) / s, s2)
        mean = torch.cholesky_solve((self.bu / s2)[:, None], R)
        kept = []
        for start in range(0, num_samples, block):
            num = min(block, num_samples - start)
            eps = torch.randn(self.L, num, generator=generator, dtype=self.dtype, device=self.device)
            w = self.coefficients((mean + torch.linalg.solve_triangular(R.T, eps, upper=True)).T)
            if on_sample is None:
                kept.append(w)
            else:
                for row in w:
                    on_sample(row)
        if verbose:
            print(f"gibbs (q = 2, exact draws) {num_samples} ({time.time() - t0:.1f}s)")  # noqa: T001
        if on_sample is not None:
            return None
        return torch.cat(kept) if kept else torch.empty(0, self.L, dtype=self.dtype, device=self.device)
