#!/usr/bin/env python3

r"""
MCMC samplers for a two-layer latent consistent Q-EP with fixed hyper-parameters (CPU or GPU).

The model of :class:`DeepLatentQEP`, on 1-D inputs :math:`\mathbf t` (:math:`n` sites): an input warp and an output
layer,

.. math::

    h(t)=t+f_1(t),\quad f_1\mid\xi_1\sim\mathcal N(\mathbf 0,\mathbf C_1/\xi_1),\qquad
    u(t)=\mu+f_2(h(t)),\quad f_2\mid\xi_2\sim\mathcal N(\mathbf 0,k_2(\mathbf h,\mathbf h)/\xi_2),

with :math:`\mathbf C_1=k_1(\mathbf t,\mathbf t)` and :math:`\xi_1,\xi_2` independent draws of :math:`F_q` (for
:math:`q=2`, :math:`\xi\equiv1`: a deep GP), and observations :math:`\mathbf y` of :math:`\mathbf u` at some of the
sites with any likelihood. Given :math:`\mathbf h`, the output layer is the one-layer model of
:class:`~qpytorch.mcmc.LatentQEP` at the warped inputs, and :math:`\mathbf u` at the other sites given its values at
the observed ones, :math:`\mathbf h` and :math:`\xi_2` is Gaussian: the samplers draw it from that law when they keep
a draw.

* :meth:`DeepLatentQEP.gibbs`, layer by layer:

  - Gaussian observations: given :math:`\mathbf h`, :math:`(\xi_2,\mathbf u)` has an exact posterior, so the
    sampler is collapsed: :math:`f_1` by elliptical slice sampling with the marginal likelihood
    :math:`p(\mathbf y\mid\mathbf h)` (:math:`\mathbf u` and :math:`\xi_2` integrated out, :math:`\xi_2` on a uniform
    grid in :math:`\log\xi_2`), :math:`\xi_1\mid f_1` exactly and interweaving moves on :math:`\log\xi_1`;
    :math:`(\xi_2,\mathbf u)\mid\mathbf h,\mathbf y` are drawn when a draw is kept;
  - other observations: :math:`\mathbf u_x` (:math:`\mathbf u` at the observed sites) by elliptical slice sampling;
    :math:`\xi_2\mid\mathbf u_x,\mathbf h` and interweaving moves on :math:`\log\xi_2` (white noise fixed);
    :math:`f_1` by two elliptical slice steps, one with :math:`\mathbf u_x` fixed (centred) and one with the white
    noise of :math:`\mathbf u_x` fixed (non-centred); :math:`\xi_1` as above.

* :meth:`DeepLatentQEP.wn_pcn`: preconditioned Crank-Nicolson on the white noise :math:`(\mathbf z_1,w_1,\mathbf z_2,
  w_2)` of :math:`f_1=\mathbf L_1\mathbf z_1/\sqrt{\xi(w_1)}`, :math:`\mathbf u_x=\mu+\mathbf L_2(\mathbf h)\mathbf z_2/
  \sqrt{\xi(w_2)}`, :math:`\xi(w)=F_q^{-1}(\Phi(w))`, with vectorized chains and the step size adapted towards a
  target acceptance rate during burn-in.

A wiggly warp can make the posterior multimodal (folded warps), between whose modes neither sampler moves.
"""

from __future__ import annotations

import math
import time
from numbers import Number
from typing import Callable, Dict, Optional, Union

import torch
from gpytorch.kernels import Kernel, MaternKernel, RBFKernel, ScaleKernel
from torch import Tensor

from ..distributions.qexponential_mixing import (
    _draw_log_xi,
    _log_density_table,
    _PiecewiseExponential,
    _white_noise_map,
    qexponential_kappa,
)
from ..likelihoods import Likelihood
from .latent import (
    _BLOCK,
    _check_start,
    _elliptical_slice,
    _gaussian_noise,
    _initial_state,
    _likelihood_function,
    _observed_targets,
    _Uniforms,
    robbins_monro,
)

__all__ = ["DeepLatentQEP"]

_LOG_XI_STEP = 0.04  # spacing of the grid in log xi_2 for the marginal likelihood p(y | h)
_TAIL_DROP = 30.0  # the grid ends where the neglected mass of large xi_2 is below e^{-30} of p(y | h) at h = t
# the grid is extended to the left while the posterior of log xi_2 at its first node is above its max - 40
_EDGE_DROP = 40.0
_PEAK_NODES = 6  # nodes needed where the posterior of log xi_2 is within 2 of its maximum (else: a finer local grid)
_FINE_NODES = 512  # nodes of the finer local grid


def _kernel_function(kernel) -> Callable[[Tensor, Tensor], Tensor]:
    r"""
    The kernel as a function of 1-D inputs `a` (`... x n`) and `b` (`... x m`) returning the matrix (`... x n x m`),
    with the hyper-parameters fixed at their current values. RBF and Matérn kernels (:math:`\nu=1/2,3/2,5/2`, also in a
    `ScaleKernel`) are evaluated directly, other kernels through their `forward`; a plain function is used as it is.
    """
    if not isinstance(kernel, Kernel):
        if callable(kernel):
            return kernel
        raise TypeError("A kernel must be a QPyTorch / GPyTorch kernel or a function of two input vectors.")
    scale, base = 1.0, kernel
    if isinstance(base, ScaleKernel) and base.outputscale.numel() == 1:
        scale, base = float(base.outputscale), base.base_kernel
    plain = (
        type(base) in (RBFKernel, MaternKernel)
        and base.active_dims is None
        and base.batch_shape == torch.Size([])
        and base.lengthscale.numel() == 1
    )
    if plain and type(base) is RBFKernel:
        ell = float(base.lengthscale)

        def rbf(a: Tensor, b: Tensor) -> Tensor:
            d = (a.unsqueeze(-1) - b.unsqueeze(-2)).div_(ell)
            k = d.square_().mul_(-0.5).exp_()
            return k if scale == 1.0 else k.mul_(scale)

        return rbf
    if plain and type(base) is MaternKernel and base.nu in (0.5, 1.5, 2.5):
        rate, nu = math.sqrt(2 * base.nu) / float(base.lengthscale), base.nu

        def matern(a: Tensor, b: Tensor) -> Tensor:
            d = (a.unsqueeze(-1) - b.unsqueeze(-2)).abs_().mul_(rate)
            e = d.neg().exp_()
            if nu == 0.5:
                k = e
            elif nu == 1.5:
                k = d.add_(1.0).mul_(e)
            else:
                k = (d * d).div_(3.0).add_(d).add_(1.0).mul_(e)
            return k if scale == 1.0 else k.mul_(scale)

        return matern

    def generic(a: Tensor, b: Tensor) -> Tensor:
        with torch.no_grad():
            return kernel.forward(a.unsqueeze(-1), b.unsqueeze(-1)).to_dense().to(a.dtype)

    return generic


class DeepLatentQEP:
    r"""
    A two-layer latent consistent Q-EP with fixed hyper-parameters on 1-D inputs (see the module docstring). The
    computations run on the device and in the precision of `inputs` (double precision for integer inputs).

    :param inputs: The sites :math:`\mathbf t` (`n`).
    :param mean: The prior mean :math:`\mu` of :math:`\mathbf u` (a number).
    :param power: The power :math:`q\in(0,2]` of both layers.
    :param targets: The observations :math:`\mathbf y` (`m`); NaN marks a missing one (left out, its site is drawn
        with the unobserved ones).
    :param likelihood: As in :class:`~qpytorch.mcmc.LatentQEP`: a Gaussian likelihood (noise fixed at its current
        value), any other likelihood, or a function of :math:`\mathbf u_x` (`... x m`) returning the log-likelihood.
    :param index: The observed sites (`m` distinct indices); `None`: all sites.
    :param warp_kernel: :math:`k_1`, the scale of the warp :math:`f_1` (a QPyTorch kernel or a function of two input
        vectors; with fixed hyper-parameters). Divide by :math:`\kappa_q` (:func:`~qpytorch.distributions.
        qexponential_kappa`) for :math:`\mathrm{Var}\,f_1(t)=k_1(t,t)`.
    :param output_kernel: :math:`k_2`, the scale of the output layer :math:`f_2` (as `warp_kernel`).
    :param jitter: Added to the diagonals of the covariance matrices of both layers, relative to the kernel's
        mean variance at the inputs.
    """

    def __init__(
        self,
        inputs: Tensor,
        mean: Number,
        power: Union[Tensor, Number],
        targets: Tensor,
        likelihood: Union[Likelihood, Callable[[Tensor], Tensor]],
        index: Optional[Tensor],
        warp_kernel,
        output_kernel,
        jitter: float = 1e-6,
    ):
        t = torch.as_tensor(inputs).detach()
        if not t.is_floating_point():
            t = t.to(torch.float64)
        if t.dim() != 1:
            raise ValueError("The two-layer model takes 1-D inputs (a vector of sites).")
        self.t, self.dtype, self.device = t, t.dtype, t.device
        self.n = n = t.numel()
        self.mean = float(mean)
        self.power = float(power)
        if not 0.0 < self.power <= 2.0:
            raise ValueError(f"The power must be in (0, 2] (got {self.power}).")
        self.degenerate = abs(self.power - 2.0) < 1e-12
        self.kappa = 1.0 if self.degenerate else float(qexponential_kappa(self.power))
        self.k1, self.k2 = _kernel_function(warp_kernel), _kernel_function(output_kernel)
        C1 = self.k1(t, t)
        self._var2 = float(self.k2(t, t).diagonal().mean())  # the variance of f_2 at a site (stationary k_2)
        self.jitter1, self.jitter2 = jitter * float(C1.diagonal().mean()), jitter * self._var2
        eye = torch.eye(n, dtype=self.dtype, device=self.device)
        self.L1 = torch.linalg.cholesky(C1 + self.jitter1 * eye)
        self.index = (
            torch.arange(n, device=self.device)
            if index is None
            else torch.as_tensor(index, dtype=torch.long, device=self.device).reshape(-1)
        )
        if self.index.numel() and (int(self.index.min()) < -n or int(self.index.max()) >= n):
            raise IndexError(f"The observed sites must be indices of the {n} inputs.")
        self.index = self.index % n
        if self.index.unique().numel() != self.index.numel():
            raise ValueError(
                "The observed sites (index) must be distinct: give repeated observations of a site through a "
                "likelihood function of u at the distinct sites."
            )
        self.targets, keep = _observed_targets(targets, self.index.numel(), likelihood, self.dtype, self.device)
        noise = _gaussian_noise(likelihood, self.index.numel(), self.dtype, self.device)
        if keep is not None:  # missing targets: leave those observations out
            self.index, noise = self.index[keep], (None if noise is None else noise[keep])
        self.m = self.index.numel()
        mask = torch.ones(n, dtype=torch.bool, device=self.device)
        mask[self.index] = False
        self.others = torch.arange(n, device=self.device)[mask]
        self.gaussian = noise is not None
        if self.gaussian:
            self._w = noise.rsqrt()
            self._w_res = self._w * (self.targets - self.mean)  # whitened residual at the prior mean
            self._ww = self._w.unsqueeze(-1) * self._w
        else:
            self._log_likelihood = _likelihood_function(likelihood, self.targets)
        if self.gaussian:
            self._setup_grid()

    # ---------------------------------------------------------------- the output layer
    def output_cholesky(self, hx: Tensor) -> Tensor:
        r"""The Cholesky factor of :math:`k_2(\mathbf h_x,\mathbf h_x)` (plus jitter) at warped inputs (`... x m`)."""
        K = self.k2(hx, hx)
        K.diagonal(dim1=-2, dim2=-1).add_(self.jitter2)
        return torch.linalg.cholesky(K)

    def log_likelihood(self, ux: Tensor) -> Tensor:
        r"""The log-likelihood of :math:`\mathbf u_x` (`... x m`), up to a constant."""
        if self.gaussian:
            return -0.5 * (self._w_res - self._w * (ux - self.mean)).square().sum(-1)
        return self._log_likelihood(ux)

    def fill(self, ux: Tensor, h: Tensor, xi2: Tensor, generator: Optional[torch.Generator] = None) -> Tensor:
        r"""
        :math:`\mathbf u` at all sites: :math:`\mathbf u_x` (`... x m`) at the observed ones and a draw of its law
        given :math:`\mathbf u_x`, :math:`\mathbf h` (`... x n`) and :math:`\xi_2` (`...`) at the others.
        """
        u = torch.empty(ux.shape[:-1] + (self.n,), dtype=self.dtype, device=self.device)
        u[..., self.index] = ux
        if self.others.numel() == 0:
            return u
        hx, hs = h[..., self.index], h[..., self.others]
        Lx = self.output_cholesky(hx)
        Ksx = self.k2(hs, hx)
        A = torch.cholesky_solve(Ksx.mT, Lx)  # ... x m x s
        mean = self.mean + ((ux - self.mean).unsqueeze(-2) @ A).squeeze(-2)
        eye = torch.eye(self.others.numel(), dtype=self.dtype, device=self.device)
        cov = self.k2(hs, hs) + (self.jitter2 + 1e-10 * self._var2) * eye - Ksx @ A
        Ls = torch.linalg.cholesky(cov)
        eps = torch.randn(mean.shape, dtype=self.dtype, device=self.device, generator=generator)
        root = torch.as_tensor(xi2, dtype=self.dtype, device=self.device).sqrt().unsqueeze(-1)
        u[..., self.others] = mean + (Ls @ eps.unsqueeze(-1)).squeeze(-1) / root
        return u

    # ---------------------------------------------------------------- Gaussian observations: xi_2 and u integrated out
    def _setup_grid(self) -> None:
        r"""
        The grid in :math:`s_2=\log\xi_2` of the marginal likelihood: spacing 0.04 on the window of the prior, cut
        where :math:`\xi_2` is so large that :math:`p(\mathbf y\mid\mathbf h,\xi_2)` is close to its limit
        :math:`\mathcal N(\mathbf y;\mu,\mathbf D)` (:math:`\xi_2` above :math:`10^3` times the trace of the
        whitened covariance of :math:`\mathbf u_x`, which does not depend on :math:`\mathbf h` for a stationary
        kernel) and the prior mass of larger :math:`\xi_2` times that limit is negligible (:math:`e^{-30}`) against
        :math:`p(\mathbf y\mid\mathbf h)` at :math:`\mathbf h=\mathbf t`.
        """
        if self.degenerate:
            self._s = torch.zeros(1, dtype=self.dtype, device=self.device)
            self._logw = torch.zeros(1, dtype=self.dtype, device=self.device)
            self._xi = self._s.exp()
            return
        table = _log_density_table(self.power, self.device)
        lp = table.lp
        keep = (lp > lp.max() - 50.0).nonzero().squeeze(-1)
        lo, hi = float(table.s[keep[0]]), float(table.s[keep[-1]])
        s = torch.arange(lo, hi + _LOG_XI_STEP / 2, _LOG_XI_STEP, dtype=torch.float64, device=self.device)
        logw = table(s) + math.log(_LOG_XI_STEP)
        self._s, self._logw, self._xi = s.to(self.dtype), logw.to(self.dtype), s.exp().to(self.dtype)
        terms = self._log_terms(self.t[self.index])  # extends the grid to the left if the posterior needs it
        log_ml = torch.logsumexp(terms, 0)
        # log of the mass of xi_2 >= e^{s_j} times the limit of p(y | h, xi_2) for large xi_2
        tail = torch.logcumsumexp(self._logw.flip(0), 0).flip(0) - 0.5 * float(self._w_res @ self._w_res)
        plateau = math.log(float(self._w.square().sum()) * (self._var2 + self.jitter2)) + math.log(1e3)
        cut = ((tail < log_ml - _TAIL_DROP) & (self._s >= plateau)).nonzero()
        end = int(cut[0]) + 1 if cut.numel() else self._s.numel()
        self._s, self._logw, self._xi = self._s[:end], self._logw[:end], self._xi[:end]

    def _eigen(self, hx: Tensor):
        K = self.k2(hx, hx)
        K.diagonal(dim1=-2, dim2=-1).add_(self.jitter2)
        lam, V = torch.linalg.eigh(K.mul_(self._ww))  # W (K + jitter I) W
        return lam.clamp_min(0.0), V

    def _log_terms(self, hx: Tensor, eigen=None) -> Tensor:
        r"""
        :math:`\log p(\mathbf y\mid\mathbf h,\xi_2)+\log` (prior weight) on the grid in :math:`\log\xi_2`. Where
        the first node is within `_EDGE_DROP` of the maximum (badly scaled data put the mass at small :math:`\xi_2`),
        the grid is extended to the left (with the same spacing, so that the values at the other nodes do not change)
        until it is not.
        """
        lam, V = self._eigen(hx) if eigen is None else eigen
        y_eig = V.mT @ self._w_res

        def terms(xi: Tensor, logw: Tensor) -> Tensor:
            a = lam / xi.unsqueeze(-1) + 1.0
            return logw - 0.5 * (a.log() + y_eig**2 / a).sum(-1)

        out = terms(self._xi, self._logw)
        width = 1.0
        # badly scaled data can move the posterior of xi_2 below the grid: extend the grid to the left until its
        # left end is negligible (q = 2: xi_2 = 1, no grid)
        while not self.degenerate and float(out[0]) >= float(out.max()) - _EDGE_DROP:
            if width > 2.0**12:
                raise RuntimeError("The posterior of xi_2 spreads too far to grid.")
            k = int(math.ceil(width / _LOG_XI_STEP))
            s = float(self._s[0]) - _LOG_XI_STEP * torch.arange(k, 0, -1, dtype=torch.float64, device=self.device)
            logw = _log_density_table(self.power, self.device)(s) + math.log(_LOG_XI_STEP)
            s, logw, xi = s.to(self.dtype), logw.to(self.dtype), s.exp().to(self.dtype)
            self._s, self._logw = torch.cat([s, self._s]), torch.cat([logw, self._logw])
            self._xi = torch.cat([xi, self._xi])
            out = torch.cat([terms(xi, logw), out])
            width *= 2.0
        return out

    def log_marginal(self, h: Tensor) -> float:
        r"""
        :math:`\log p(\mathbf y\mid\mathbf h)` up to a constant (Gaussian observations): the sum over the grid, or,
        where the posterior of :math:`\log\xi_2` is too narrow for its spacing (badly scaled data), the trapezoid
        rule on a finer grid over the window where it is within 40 of its maximum.
        """
        hx = h[self.index]
        lam, V = self._eigen(hx)
        terms = self._log_terms(hx, (lam, V))
        top = terms.max()
        if self.degenerate or int((terms >= top - 2.0).sum()) >= _PEAK_NODES:
            return float(torch.logsumexp(terms, 0))
        keep = (terms > top - _EDGE_DROP).nonzero().squeeze(-1)
        lo = float(self._s[max(int(keep[0]) - 1, 0)])
        hi = float(self._s[min(int(keep[-1]) + 1, self._s.numel() - 1)])
        s = torch.linspace(lo, hi, _FINE_NODES, dtype=torch.float64, device=self.device)
        a = lam * torch.exp(-s.to(self.dtype)).unsqueeze(-1) + 1.0
        y_eig = V.mT @ self._w_res
        psi = _log_density_table(self.power, self.device)(s).to(self.dtype) - 0.5 * (a.log() + y_eig**2 / a).sum(-1)
        top = psi.max()
        return float(top + torch.log(torch.trapz(torch.exp(psi - top), s.to(self.dtype))))

    def draw_output(self, h: Tensor, generator: Optional[torch.Generator] = None):
        r"""
        A draw of :math:`(\xi_2,\mathbf u)\mid\mathbf h,\mathbf y` (Gaussian observations): :math:`\log\xi_2` from its
        posterior on the grid refined (256 nodes) where it is within 40 of its maximum, then :math:`\mathbf u` by
        Matheron's rule.
        """
        hx = h[self.index]
        lam, V = self._eigen(hx)
        y_eig = V.mT @ self._w_res
        if self.degenerate:
            xi2 = 1.0
        else:
            terms = self._log_terms(hx, (lam, V))
            keep = (terms > terms.max() - 40.0).nonzero().squeeze(-1)
            lo = float(self._s[max(int(keep[0]) - 1, 0)])
            hi = float(self._s[min(int(keep[-1]) + 1, self._s.numel() - 1)])
            s = torch.linspace(lo, hi, 256, dtype=self.dtype, device=self.device)
            table = _log_density_table(self.power, self.device)
            a = lam * torch.exp(-s).unsqueeze(-1) + 1.0
            psi = table(s.to(torch.float64)).to(self.dtype) - 0.5 * (a.log() + y_eig**2 / a).sum(-1)
            u01 = torch.rand(1, 1, dtype=self.dtype, device=self.device, generator=generator)
            xi2 = math.exp(float(_PiecewiseExponential(s.unsqueeze(0), psi.unsqueeze(0)).icdf(u01)))
        K = self.k2(h, h) + self.jitter2 * torch.eye(self.n, dtype=self.dtype, device=self.device)
        L = torch.linalg.cholesky(K)
        v0 = L @ torch.randn(self.n, dtype=self.dtype, device=self.device, generator=generator) / math.sqrt(xi2)
        eps = torch.randn(self.m, dtype=self.dtype, device=self.device, generator=generator)
        r = V.mT @ (self._w_res - self._w * v0[self.index] - eps)
        u = self.mean + v0 + (K[:, self.index] * self._w) @ (V @ (r / (lam + xi2)))
        return u, xi2

    # ---------------------------------------------------------------- Gibbs
    def _xi_moves(self, f, s, ll, log_lik, p0, table, uniform, steps):
        r"""
        Interweaving random-walk moves on :math:`s=\log\xi` with the white noise of :math:`f` fixed:
        :math:`f(s')=f\,e^{(s-s')/2}`. Returns the new :math:`f`, :math:`s`, log-likelihood, the extra of the last
        accepted move (`None` if none) and the number of accepted moves.
        """
        s0, c0, l0, extra, accepted = s, 1.0, ll, None, 0
        for step in steps:
            s1 = s0 + step
            c1 = math.exp(0.5 * (s - s1))
            l1, e1 = log_lik(f * c1)
            p1 = table.log_density_float(s1)
            if math.log(uniform()) < l1 - l0 + p1 - p0:
                s0, c0, l0, p0, extra = s1, c1, l1, p1, e1
                accepted += 1
        return (f * c0 if c0 != 1.0 else f), s0, l0, extra, accepted

    def gibbs(
        self,
        num_sweeps: int,
        burn: int = 0,
        thin: int = 1,
        generator: Optional[torch.Generator] = None,
        tau: float = 0.7,
        num_mh: int = 1,
    ) -> Dict[str, Union[Tensor, float, tuple]]:
        r"""
        Layer-wise Gibbs sampling (see the module docstring), with `num_mh` interweaving moves of step `tau` per
        mixing variable and sweep.

        :return: dict with the kept draws `u` and `h` (`S x n`), `inv_xi1` and `inv_xi2` (`S`), `time` (seconds) and
            `acc_mh` (the acceptance rates of the interweaving moves on :math:`\log\xi_1` and :math:`\log\xi_2`; NaN
            where there are none).
        """
        if self.gaussian:
            return self._gibbs_collapsed(num_sweeps, burn, thin, generator, tau, num_mh)
        return self._gibbs_general(num_sweeps, burn, thin, generator, tau, num_mh)

    def _normals(self, generator, size, dim, num_mh, tau):
        normals = torch.randn(size, dim, dtype=self.dtype, device=self.device, generator=generator)
        steps = torch.randn(size, 2, num_mh, dtype=torch.float64, device=self.device, generator=generator)
        steps = steps.mul_(tau).tolist()
        return normals, steps

    def _gibbs_collapsed(self, num_sweeps, burn, thin, generator, tau, num_mh):
        n, q, mixing = self.n, self.power, not self.degenerate
        table = _log_density_table(q, torch.device("cpu")) if mixing else None
        uniform = _Uniforms(generator, self.device, self.dtype)
        s1 = -math.log(self.kappa)  # xi_1 = 1 / kappa_q
        f1 = torch.zeros(n, dtype=self.dtype, device=self.device)

        def log_ml(f):
            return self.log_marginal(self.t + f), None

        ll = log_ml(f1)[0]
        _check_start(ll)
        kept_u, kept_h, kept_1, kept_2, accepted = [], [], [], [], 0
        start = time.perf_counter()
        for it in range(num_sweeps):
            k = it % _BLOCK
            if k == 0:
                normals, steps = self._normals(generator, min(_BLOCK, num_sweeps - it), n, num_mh, tau)
            f1, ll, _ = _elliptical_slice(f1, (self.L1 @ normals[k]) * math.exp(-0.5 * s1), log_ml, ll, uniform)
            if mixing:
                # xi_1 | f_1, then interweaving moves on log xi_1 with the white noise of f_1 fixed
                z1 = torch.linalg.solve_triangular(self.L1, f1.unsqueeze(-1), upper=False).squeeze(-1)
                s = _draw_log_xi(q, float(n), float(z1 @ z1), generator)
                f1, s1, ll, _, a = self._xi_moves(
                    f1, s, ll, log_ml, table.log_density_float(s), table, uniform, steps[k][0]
                )
                accepted += a
            if it >= burn and (it - burn) % thin == 0:
                h = self.t + f1
                u, xi2 = self.draw_output(h, generator)
                kept_u.append(u)
                kept_h.append(h)
                kept_1.append(s1)
                kept_2.append(xi2)
        return self._result(kept_u, kept_h, kept_1, kept_2, start, (accepted, float("nan")), num_sweeps * num_mh)

    def _gibbs_general(self, num_sweeps, burn, thin, generator, tau, num_mh):
        n, m, q, mu, x, mixing = self.n, self.m, self.power, self.mean, self.index, not self.degenerate
        table = _log_density_table(q, torch.device("cpu")) if mixing else None
        uniform = _Uniforms(generator, self.device, self.dtype)
        s1 = s2 = -math.log(self.kappa)
        f1 = torch.zeros(n, dtype=self.dtype, device=self.device)
        L2 = self.output_cholesky(self.t[x])
        v = torch.zeros(m, dtype=self.dtype, device=self.device)  # u_x - mu

        def lik(vp):
            return float(self._log_likelihood(mu + vp)), None

        def solve(L, b):
            return torch.linalg.solve_triangular(L, b.unsqueeze(-1), upper=False).squeeze(-1)

        ll = lik(v)[0]
        _check_start(ll)
        kept_u, kept_h, kept_1, kept_2, acc1, acc2 = [], [], [], [], 0, 0
        start = time.perf_counter()
        for it in range(num_sweeps):
            k = it % _BLOCK
            if k == 0:
                normals, steps = self._normals(generator, min(_BLOCK, num_sweeps - it), 2 * n + m, num_mh, tau)
            e1, e2, e3 = normals[k, :n], normals[k, n : 2 * n], normals[k, 2 * n :]
            # u_x | h, xi_2, y
            v, ll, _ = _elliptical_slice(v, (L2 @ e3) * math.exp(-0.5 * s2), lik, ll, uniform)
            if mixing:
                # xi_2 | u_x, h, then interweaving moves on log xi_2 with the white noise of u_x fixed
                z2 = solve(L2, v)
                s = _draw_log_xi(q, float(m), float(z2 @ z2), generator)
                v, s2, ll, _, a = self._xi_moves(v, s, ll, lik, table.log_density_float(s), table, uniform, steps[k][1])
                acc2 += a
            xi2 = math.exp(s2)

            # f_1, centred: u_x fixed; the target is N(f_1; 0, C_1 / xi_1) N(u_x; mu, K_2(h) / xi_2)
            def centred(fp, v=v, xi2=xi2):
                Lp = self.output_cholesky(self.t[x] + fp[x])
                zz = solve(Lp, v)
                return float(-torch.log(torch.diagonal(Lp)).sum() - 0.5 * xi2 * (zz @ zz)), Lp

            f1, _, L2 = _elliptical_slice(f1, (self.L1 @ e1) * math.exp(-0.5 * s1), centred, centred(f1)[0], uniform)

            # f_1, non-centred: the white noise z_2 of u_x fixed; the target is N(f_1; 0, C_1 / xi_1) p(y | u_x(h))
            z2 = solve(L2, v) * math.sqrt(xi2)

            def noncentred(fp, z2=z2, xi2=xi2):
                Lp = self.output_cholesky(self.t[x] + fp[x])
                vp = (Lp @ z2) / math.sqrt(xi2)
                return lik(vp)[0], (vp, Lp)

            f1, ll, (v, L2) = _elliptical_slice(f1, (self.L1 @ e2) * math.exp(-0.5 * s1), noncentred, ll, uniform)
            if mixing:
                z1 = solve(self.L1, f1)
                s = _draw_log_xi(q, float(n), float(z1 @ z1), generator)
                f1, s1, ll, extra, a = self._xi_moves(
                    f1, s, ll, noncentred, table.log_density_float(s), table, uniform, steps[k][0]
                )
                if extra is not None:
                    v, L2 = extra
                acc1 += a
            if it >= burn and (it - burn) % thin == 0:
                h = self.t + f1
                kept_u.append(self.fill(mu + v, h, xi2, generator))
                kept_h.append(h)
                kept_1.append(s1)
                kept_2.append(xi2)
        return self._result(kept_u, kept_h, kept_1, kept_2, start, (acc1, acc2), num_sweeps * num_mh)

    def _result(self, kept_u, kept_h, kept_1, kept_2, start, accepted, num_moves):
        empty = torch.zeros(0, self.n, dtype=self.dtype, device=self.device)
        u = torch.stack(kept_u) if kept_u else empty
        h = torch.stack(kept_h) if kept_h else empty
        inv_xi1 = torch.exp(-torch.tensor(kept_1, dtype=self.dtype, device=self.device))
        inv_xi2 = 1.0 / torch.tensor(kept_2, dtype=self.dtype, device=self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - start
        nan = float("nan")
        acc = tuple(a / max(1, num_moves) if not self.degenerate else nan for a in accepted)
        return dict(u=u, h=h, inv_xi1=inv_xi1, inv_xi2=inv_xi2, time=elapsed, acc_mh=acc)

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
        start: str = "prior",
        init: Optional[Tensor] = None,
    ) -> Dict[str, Union[Tensor, float]]:
        r"""
        Preconditioned Crank-Nicolson on the white noise of both layers (see the module docstring and
        :meth:`LatentQEP.wn_pcn <qpytorch.mcmc.LatentQEP.wn_pcn>`). The state of a chain is
        :math:`(\mathbf z_1,\mathbf z_2,w_1,w_2)` (`n + m + 2` numbers in this order; :math:`(\mathbf z_1,\mathbf z_2)`,
        `n + m`, for :math:`q=2`).

        :param start: Where the chains start (unless `init` is given): `"prior"`, a draw of the prior (standard normal);
            `"identity"`, the identity warp :math:`h(t)=t` (:math:`\mathbf z_1=\mathbf 0` and :math:`w_1=0`, the median
            of :math:`\xi_1`) with :math:`\mathbf z_2` and :math:`w_2` drawn from the prior (a prior draw with those
            entries set to 0). With a wiggly warp the posterior can be multimodal (folded warps), and chains started
            from prior draws can stay in a minor mode: the identity warp avoids the folds.
        :param init: The starting states (`num_chains x (n + m + 2)`, or `n + m + 2` for all chains; `n + m` for
            :math:`q=2`), in the order above.
        :return: dict with the kept draws `u` and `h` (`num_chains x S x n`), `inv_xi1` and `inv_xi2`
            (`num_chains x S`), `time` (seconds), `acceptance` (after the burn-in) and `beta` (the final step size).
        """
        n, m, C, dt, dev, mu = self.n, self.m, num_chains, self.dtype, self.device, self.mean
        mixing = not self.degenerate
        use_numpy = dev.type == "cpu"
        table = _white_noise_map(self.power, dev) if mixing else None

        def log_xi(w: Tensor) -> Tensor:
            if not mixing:
                return torch.zeros_like(w)
            if use_numpy:
                return torch.from_numpy(table.numpy(w.numpy())).to(dt)
            return table(w).to(dt)

        L1t, x = self.L1.mT.contiguous(), self.index
        dim = n + m + (2 if mixing else 0)

        def latent(state: Tensor):
            z1, z2 = state[:, :n], state[:, n : n + m]
            s1, s2 = (log_xi(state[:, n + m]), log_xi(state[:, n + m + 1])) if mixing else (zero, zero)
            h = torch.addcmul(self.t, z1 @ L1t, torch.exp(-0.5 * s1).unsqueeze(-1))
            L2 = self.output_cholesky(h[:, x])
            v = (L2 @ z2.unsqueeze(-1)).squeeze(-1) * torch.exp(-0.5 * s2).unsqueeze(-1)
            return h, v, s1, s2

        zero = torch.zeros(C, dtype=dt, device=dev)
        if start not in ("prior", "identity"):
            raise ValueError(f"Unknown start {start!r}: use 'prior' or 'identity'.")
        if init is not None and start != "prior":
            raise ValueError("Give either a starting state (init) or a start, not both.")
        state = _initial_state(init, C, dim, dt, dev, generator)
        if start == "identity":  # h = t: z1 = 0 and w1 = 0
            state[:, :n] = 0.0
            if mixing:
                state[:, n + m] = 0.0
        h, v, s1, s2 = latent(state)
        ll = self.log_likelihood(mu + v)
        _check_start(ll, chains=True)
        if not 0.0 < beta <= 1.0:
            raise ValueError(f"The step size beta must be in (0, 1], got {beta}.")
        if not 0.0 < target < 1.0:
            raise ValueError(f"The target acceptance rate must be in (0, 1), got {target}.")
        log_beta = math.log(beta)
        kept_u, kept_h, kept_1, kept_2, acc, num_kept = [], [], [], [], 0.0, 0
        start = time.perf_counter()
        for it in range(num_iter):
            k = it % _BLOCK
            if k == 0:
                size = min(_BLOCK, num_iter - it)
                noise = torch.randn(size, C, dim, dtype=dt, device=dev, generator=generator)
                log_u = torch.rand(size, C, dtype=dt, device=dev, generator=generator).log_()
            b = math.exp(log_beta)
            c = math.sqrt(max(0.0, 1.0 - b * b))
            proposal = torch.mul(state, c).add_(noise[k], alpha=b)
            hp, vp, s1p, s2p = latent(proposal)
            lp = self.log_likelihood(mu + vp)
            ok = log_u[k] < lp - ll
            o = ok.unsqueeze(-1)
            state, h, v = torch.where(o, proposal, state), torch.where(o, hp, h), torch.where(o, vp, v)
            ll, s1, s2 = torch.where(ok, lp, ll), torch.where(ok, s1p, s1), torch.where(ok, s2p, s2)
            if it < burn:
                log_beta = robbins_monro(log_beta, int(ok.sum()) / C, target, it)
            elif (it - burn) % thin == 0:
                acc += int(ok.sum()) / C
                num_kept += 1
                kept_u.append(self.fill(mu + v, h, torch.exp(s2), generator))
                kept_h.append(h)
                kept_1.append(s1)
                kept_2.append(s2)
        if kept_u:
            u, hs = torch.stack(kept_u, 1), torch.stack(kept_h, 1)
            inv_xi1, inv_xi2 = torch.exp(-torch.stack(kept_1, 1)), torch.exp(-torch.stack(kept_2, 1))
        else:
            u = hs = torch.zeros(C, 0, n, dtype=dt, device=dev)
            inv_xi1 = inv_xi2 = torch.zeros(C, 0, dtype=dt, device=dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - start
        return dict(
            u=u,
            h=hs,
            inv_xi1=inv_xi1,
            inv_xi2=inv_xi2,
            time=elapsed,
            acceptance=acc / max(1, num_kept),
            beta=math.exp(log_beta),
        )
