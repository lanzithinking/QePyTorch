#!/usr/bin/env python3

r"""
Bases and groupings for local mixing (:class:`~qpytorch.distributions.LocalQExponential`).

A field on a regular grid of :math:`[0,1]^D` (:math:`D=1` or :math:`2`) is expanded in a basis,
:math:`u=\mu+\sum_j w_j\psi_j`, and the coefficients get a local consistent Q-EP prior: groups of coefficients share
one mixing variable. This module provides

* :class:`CosineBasis`: the first :math:`K` (per dimension) cosine modes :math:`\cos(\pi k x)`, the eigenfunctions of
  the Neumann Laplacian, in which the Whittle-Matern covariance (:func:`matern_spectrum`) is diagonal: with one group,
  the local prior on these coefficients is exactly the consistent Q-EP with that kernel, and :math:`q=2` its GP;
* :class:`WaveletFrame`: an orthonormal Daubechies wavelet basis of the same span, :math:`\theta=\mathbf Tw`, whose
  atoms are localized in space and in frequency; a prior that is diagonal in :math:`w` takes the variances
  :math:`d_j=(\mathbf T^\top\Lambda\mathbf T)_{jj}` of the Matern spectrum :math:`\Lambda`
  (:meth:`WaveletFrame.variances`);
* groupings (`groups(spec)` of either basis, or the generic :func:`window_groups` and :func:`frequency_groups`):

  - in the physical domain, `window<B>`: the domain is cut into :math:`B` (:math:`B\times B` in 2-D) windows and all
    detail coefficients centred in a window share one mixing variable (a local amplitude or volatility); `tri` (2-D):
    the three orientations of a wavelet at one position and scale, so that the amplitude follows edges of any
    direction; `pair` / `block<b>` (1-D): neighbouring coefficients at one scale;
  - in the spectral domain, `band<B>` (cosine basis): coefficients grouped into frequency bands of :math:`|k|`
    (dyadic by default), so that the amplitude of each band adapts; `level` / `subband` (wavelets): one group per
    scale (and orientation);
  - `all` (one group: the global consistent Q-EP) and `coef` (one coefficient per group: i.i.d. q-exponential
    coefficients, a Besov-type prior).

The approximation (coarsest) wavelet coefficients form one group of their own in the physical-domain groupings.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "CosineBasis",
    "WaveletFrame",
    "dct_matrix",
    "frequency_groups",
    "matern_spectrum",
    "window_groups",
]


def _relabel(g: np.ndarray) -> np.ndarray:
    _, gid = np.unique(np.asarray(g), return_inverse=True)
    return gid.reshape(-1)


# ------------------------------------------------------------------------------------------------ generic groupings
def window_groups(
    centers: Union[np.ndarray, Tensor], num_windows: Union[int, Sequence[int]], coarse: Optional[np.ndarray] = None
) -> np.ndarray:
    r"""
    Groups by location (physical domain): coefficient :math:`j` whose atom is centred at `centers[j]` in
    :math:`[0,1)^D` (an array `L x D`, or `L` for :math:`D=1`) goes to the window that contains it, the domain being
    cut into `num_windows` equal windows per dimension. Coefficients flagged in `coarse` (boolean, `L`) form one
    group of their own (e.g. the approximation coefficients of a wavelet basis, whose atoms are not localized).

    :return: Group index (0, ..., G-1) of each coefficient.
    """
    c = np.asarray(centers, dtype=float)
    c = c[:, None] if c.ndim == 1 else c
    B = np.broadcast_to(np.asarray(num_windows, dtype=int), (c.shape[1],))
    idx = np.minimum(np.floor(c * B).astype(int), B - 1)
    g = np.ravel_multi_index(tuple(idx.T), tuple(B)) if c.shape[1] > 1 else idx[:, 0]
    if coarse is not None:
        g = np.where(np.asarray(coarse, dtype=bool), -1, g)
    return _relabel(g)


def frequency_groups(
    frequencies: Union[np.ndarray, Tensor], num_bands: Optional[int] = None, edges: Optional[Sequence[float]] = None
) -> np.ndarray:
    r"""
    Groups by frequency (spectral domain): coefficient :math:`j` with frequency magnitude `frequencies[j]` (e.g.
    :math:`|k|` of a cosine mode) goes to the band that contains it. Bands are given by their `edges` (increasing), or
    are `num_bands` equal-width bands, or by default the dyadic bands :math:`\{0\}`, :math:`(0,1]`,
    :math:`(1,2]`, :math:`(2,4]`, :math:`(4,8]`, ...

    :return: Group index (0, ..., G-1) of each coefficient.
    """
    f = np.asarray(frequencies, dtype=float).reshape(-1)
    if edges is not None:
        g = np.searchsorted(np.asarray(edges, dtype=float), f, side="left")
    elif num_bands is not None:
        top = f.max() if f.max() > 0 else 1.0
        g = np.minimum(np.floor(f / top * num_bands).astype(int), num_bands - 1)
    else:
        g = np.where(f <= 0, -1, np.ceil(np.log2(np.maximum(f, 1e-300)) - 1e-12).clip(min=0))
    return _relabel(g)


# ------------------------------------------------------------------------------------------------ cosine basis
def dct_matrix(n: int, K: int, device=None, dtype=torch.float64) -> Tensor:
    r"""The first `K` columns of the orthonormal DCT-II matrix: :math:`D_{ik}=c_k\cos(\pi k(i+1/2)/n)` (`n x K`)."""
    i = torch.arange(n, dtype=dtype, device=device)[:, None]
    k = torch.arange(K, dtype=dtype, device=device)[None, :]
    D = torch.cos(math.pi * k * (i + 0.5) / n) * math.sqrt(2.0 / n)
    D[:, 0] = 1.0 / math.sqrt(n)
    return D


class CosineBasis:
    r"""
    The first :math:`K` cosine modes per dimension on a regular grid of :math:`n` (:math:`n\times n` for `dim=2`)
    points of :math:`[0,1]^D`: :math:`u=\mathbf D\theta` (1-D) or :math:`\mathbf D\Theta\mathbf D^\top` (2-D, with
    :math:`\theta=\mathrm{vec}(\Theta)` row-major), :math:`\mathbf D` the first :math:`K` columns of the orthonormal
    DCT-II matrix. These are the eigenvectors of the Neumann Laplacian, so the Whittle-Matern covariance is diagonal
    in :math:`\theta` (:func:`matern_spectrum`). :math:`K=n` spans every grid function.

    :param n: Grid points per dimension.
    :param K: Cosine modes per dimension (:math:`K\le n`).
    :param dim: 1 or 2.
    """

    def __init__(self, n: int, K: int, dim: int = 1, device=None, dtype=torch.float64):
        if dim not in (1, 2):
            raise ValueError("dim must be 1 or 2.")
        if K > n:
            raise ValueError(f"K = {K} cosine modes need at least K grid points (n = {n}).")
        self.n, self.K, self.dim = n, K, dim
        self.L = K**dim
        self.D = dct_matrix(n, K, device, dtype)
        k = torch.arange(K, dtype=dtype, device=device)
        self.wavenumbers = k if dim == 1 else torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2).reshape(-1)

    @property
    def frequencies(self) -> Tensor:
        """:math:`|k|` of each mode (`L`): the wave number (in half periods over the domain)."""
        return self.wavenumbers

    def synth(self, theta: Tensor) -> Tensor:
        """Coefficients `... x L` -> grid values `... x n` (1-D) or `... x n x n` (2-D)."""
        if self.dim == 1:
            return theta @ self.D.T
        T = theta.reshape(*theta.shape[:-1], self.K, self.K)
        return self.D @ T @ self.D.T

    def analysis(self, x: Tensor) -> Tensor:
        """Grid values -> coefficients (the adjoint of :meth:`synth`, its inverse on the span)."""
        if self.dim == 1:
            return x @ self.D
        return (self.D.T @ x @ self.D).reshape(*x.shape[:-2], self.L)

    def matrix(self) -> Tensor:
        """The `n^D x L` synthesis matrix :math:`\\Phi` (grid values in row-major order)."""
        if self.dim == 1:
            return self.D
        return torch.kron(self.D, self.D)

    def groups(self, spec: str) -> np.ndarray:
        """
        Groups of the cosine coefficients: `all`, `coef`, or `band` / `band<B>` (spectral domain: dyadic frequency
        bands of :math:`|k|`, or `B` equal-width bands; :func:`frequency_groups`).
        """
        if spec == "all":
            return np.zeros(self.L, dtype=int)
        if spec == "coef":
            return np.arange(self.L)
        if spec.startswith("band"):
            nb = int(spec[4:]) if len(spec) > 4 else None
            return frequency_groups(self.frequencies.cpu().numpy(), num_bands=nb)
        raise ValueError(f"Unknown groups {spec!r} for a cosine basis: use all, coef, band or band<B>.")


def matern_spectrum(
    basis: CosineBasis, lengthscale: float, alpha: float, normalize: bool = True
) -> Tensor:
    r"""
    Whittle-Matern spectrum :math:`\lambda_k=(1/\ell^2+\pi^2|k|^2)^{-\alpha}` on the modes of a :class:`CosineBasis`
    (the covariance :math:`(\ell^{-2}-\Delta)^{-\alpha}` with Neumann boundary conditions). With `normalize`, scaled so
    that the mean variance over the grid points, :math:`\sum_k\lambda_k/n^D`, is 1 (a unit-variance field).
    """
    lam = (1.0 / lengthscale**2 + math.pi**2 * basis.wavenumbers**2) ** (-alpha)
    if normalize:
        lam = lam * (basis.n**basis.dim / lam.sum())
    return lam


# ------------------------------------------------------------------------------------------------ wavelets
# Daubechies scaling (low-pass decomposition) filters, sum h = sqrt(2), sum h^2 = 1
_DAUBECHIES = {
    "haar": [0.7071067811865476, 0.7071067811865476],
    "db2": [0.48296291314469025, 0.836516303737469, 0.22414386804185735, -0.12940952255092145],
    "db3": [0.3326705529509569, 0.8068915093133388, 0.4598775021193313, -0.13501102001039084,
            -0.08544127388224149, 0.035226291882100656],
    "db4": [0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385,
            -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278],
}


def _dwt_step(N: int, name: str) -> np.ndarray:
    """One level of the periodized orthogonal DWT on N points (N x N orthogonal): low-pass rows, then high-pass."""
    h = np.asarray(_DAUBECHIES[name], dtype=float)
    g = h[::-1] * (-1.0) ** np.arange(h.size)
    A = np.zeros((N, N))
    for m in range(N // 2):
        for k in range(h.size):
            A[m, (2 * m + k) % N] += h[k]
            A[N // 2 + m, (2 * m + k) % N] += g[k]
    U, _, Vt = np.linalg.svd(A)  # the nearest orthogonal matrix (the tabulated filters are exact to ~1e-12)
    return U @ Vt


class WaveletFrame:
    r"""
    An orthonormal wavelet basis of the span of :math:`K` cosine modes per dimension (:class:`CosineBasis`):
    :math:`\theta=\mathbf Tw` with :math:`\mathbf T` orthogonal (`L x L`). The :math:`K` (:math:`K\times K`) cosine
    coefficients are the DCT of :math:`K` coarse values, whose periodized Daubechies transform (Mallat's pyramid,
    `levels` levels down to blocks of `coarsest` values) gives :math:`w`; the atoms are band-limited interpolations of
    the coarse-grid wavelets, localized in space and in frequency. Being an orthogonal change of basis, it leaves
    Gram matrices and likelihoods unchanged.

    Layout (Mallat): the approximation block comes first; at level :math:`j=1` (finest) to :math:`J` the detail
    blocks have :math:`K/2^j` coefficients per dimension (2-D: Mallat's pyramid, `w = vec(W)` row-major with the
    detail blocks LH, HL, HH of side :math:`K/2^j` and the approximation block in the top-left corner). Per coefficient:
    :attr:`level` (0 for the approximation), :attr:`orient` (2-D: 0 approximation, 1 LH, 2 HL, 3 HH), :attr:`pos`
    (position within its block) and :attr:`centers` (location of the atom in :math:`[0,1)^D`).

    :param K: Cosine modes per dimension (divisible by :math:`2^{levels}`).
    :param dim: 1 or 2.
    :param wavelet: `haar`, `db2` (default), `db3` or `db4`.
    :param levels: Number of levels (default: down to blocks of `coarsest` values).
    :param coarsest: Size of the approximation block per dimension when `levels` is not given. (Default: 8.)
    """

    def __init__(
        self,
        K: int,
        dim: int = 1,
        wavelet: str = "db2",
        levels: Optional[int] = None,
        coarsest: int = 8,
        device=None,
        dtype=torch.float64,
    ):
        if dim not in (1, 2):
            raise ValueError("dim must be 1 or 2.")
        if wavelet not in _DAUBECHIES:
            raise ValueError(f"Unknown wavelet {wavelet!r}: use one of {sorted(_DAUBECHIES)}.")
        if levels is None:
            levels = max(0, int(round(math.log2(K / coarsest)))) if coarsest < K else 0
        if K % (2**levels):
            raise ValueError(f"K = {K} is not divisible by 2^{levels}.")
        self.K, self.dim, self.J, self.name = K, dim, levels, wavelet
        self.L = K**dim
        self.device, self.dtype = device, dtype
        W = np.eye(K)  # 1-D analysis of the coarse values: w = W x
        for j in range(levels):
            N = K >> j
            Wj = np.eye(K)
            Wj[:N, :N] = _dwt_step(N, wavelet)
            W = Wj @ W
        C = dct_matrix(K, K, device, dtype).T  # theta_1D = C x
        self.C = C
        self.T1 = C @ torch.as_tensor(W.T, dtype=dtype, device=device)  # 1-D: theta = T1 w
        self._T = self.T1 if dim == 1 else None
        if dim == 1:
            level = np.zeros(K, dtype=int)
            pos = np.arange(K)
            for j in range(1, levels + 1):
                lo, hi = K >> j, K >> (j - 1)
                level[lo:hi] = j
                pos[lo:hi] = np.arange(hi - lo)
            side = np.where(level == 0, K >> levels, K >> np.maximum(level, 1))
            self.level, self.orient, self.pos = level, np.zeros(K, dtype=int), pos[:, None]
            self.centers = ((pos + 0.5) / side)[:, None]
        else:
            # Mallat's (non-standard) 2-D pyramid: each level transforms rows and columns of the approximation block
            self.steps = [
                torch.as_tensor(_dwt_step(K >> j, wavelet), dtype=dtype, device=device) for j in range(levels)
            ]
            r = np.repeat(np.arange(K)[:, None], K, 1)
            c = np.repeat(np.arange(K)[None, :], K, 0)
            level = np.zeros((K, K), dtype=int)
            orient = np.zeros((K, K), dtype=int)
            for j in range(1, levels + 1):
                b = K >> j
                for o, (rs, cs) in enumerate(
                    (
                        (slice(0, b), slice(b, 2 * b)),
                        (slice(b, 2 * b), slice(0, b)),
                        (slice(b, 2 * b), slice(b, 2 * b)),
                    ),
                    start=1,
                ):
                    level[rs, cs] = j
                    orient[rs, cs] = o
            self.level, self.orient = level.reshape(-1), orient.reshape(-1)
            side = np.where(self.level == 0, K >> levels, K >> np.maximum(self.level, 1))
            self.pos = np.stack([r.reshape(-1) % side, c.reshape(-1) % side], 1)
            self.centers = (self.pos + 0.5) / side[:, None]

    # -------------------------------------------------- transforms
    def _analysis2(self, X: Tensor) -> Tensor:
        """Coarse image `... x K x K` -> wavelet coefficients `... x K x K` (Mallat's pyramid)."""
        W = X.clone()
        for j, A in enumerate(self.steps):
            N = self.K >> j
            W[..., :N, :N] = A @ W[..., :N, :N] @ A.T
        return W

    def _synthesis2(self, W: Tensor) -> Tensor:
        """The inverse of :meth:`_analysis2`."""
        X = W.clone()
        for j in reversed(range(self.J)):
            N = self.K >> j
            A = self.steps[j]
            X[..., :N, :N] = A.T @ X[..., :N, :N] @ A
        return X

    def theta_of_w(self, w: Tensor) -> Tensor:
        r""":math:`\theta=\mathbf Tw` for `w` (`... x L`)."""
        if self.dim == 1:
            return w @ self.T1.T
        X = self._synthesis2(w.reshape(*w.shape[:-1], self.K, self.K))
        return (self.C @ X @ self.C.T).reshape(*w.shape[:-1], self.L)

    def w_of_theta(self, theta: Tensor) -> Tensor:
        r""":math:`w=\mathbf T^\top\theta`."""
        if self.dim == 1:
            return theta @ self.T1
        X = self.C.T @ theta.reshape(*theta.shape[:-1], self.K, self.K) @ self.C
        return self._analysis2(X).reshape(*theta.shape[:-1], self.L)

    @property
    def T(self) -> Tensor:
        r"""The `L x L` orthogonal matrix :math:`\theta=\mathbf Tw` (built once in 2-D)."""
        if self._T is None:
            L = self.L
            T = torch.empty(L, L, dtype=self.dtype, device=self.device)
            chunk = max(1, min(L, int(2**26 // L)))
            for j0 in range(0, L, chunk):
                j1 = min(L, j0 + chunk)
                E = torch.zeros(j1 - j0, L, dtype=self.dtype, device=self.device)
                E[torch.arange(j1 - j0), torch.arange(j0, j1)] = 1.0
                T[:, j0:j1] = self.theta_of_w(E).T
            self._T = T
        return self._T

    def variances(self, lam: Tensor) -> Tensor:
        r"""
        :math:`d=\operatorname{diag}(\mathbf T^\top\operatorname{diag}(\lambda)\mathbf T)`: the variances of the wavelet
        coefficients of a field with spectrum `lam` (`L`, e.g. :func:`matern_spectrum`) in the cosine basis.
        """
        if self.dim == 1:
            return lam @ (self.T1**2)
        T = self.T
        out = torch.empty(self.L, dtype=T.dtype, device=T.device)
        chunk = max(1, int(2**25 // self.L))
        for j0 in range(0, self.L, chunk):
            out[j0 : j0 + chunk] = (T[:, j0 : j0 + chunk] ** 2).T @ lam.to(T.dtype)
        return out

    # -------------------------------------------------- groups
    def groups(self, spec: str) -> np.ndarray:
        """
        Group index of each coefficient for the local prior:

        * `all`: one group (the global consistent Q-EP in wavelet coordinates);
        * `coef`: one coefficient per group (Besov-type);
        * `level`: one group per scale (spectral domain), the approximation block one group;
        * `subband`: one group per scale and orientation (2-D), the approximation block one group;
        * `window<B>`: physical domain, :math:`B` (:math:`B\\times B`) windows (:func:`window_groups`);
        * `tri`, `tri2` (2-D): the three orientations at one position (`tri2`: 2 x 2 neighbouring positions) and
          scale;
        * `pair`, `block<b>` (1-D): two (`b`) neighbouring coefficients at one scale.

        In all but `all` and `coef` the approximation coefficients form one group.
        """
        lev, ori, pos = self.level, self.orient, self.pos
        if spec == "all":
            return np.zeros(self.L, dtype=int)
        if spec == "coef":
            return np.arange(self.L)
        if spec == "level":
            return _relabel(lev)
        if spec == "subband":
            return _relabel(lev * 4 + ori)
        if spec.startswith("window"):
            return window_groups(self.centers, int(spec[6:]), coarse=lev == 0)
        if self.dim == 2 and spec in ("tri", "tri2"):
            f = 1 if spec == "tri" else 2
            pr, pc = pos[:, 0] // f, pos[:, 1] // f
            return _relabel(np.where(lev == 0, -1, (lev * (self.K + 1) + pr) * (self.K + 1) + pc))
        if self.dim == 1 and (spec == "pair" or spec.startswith("block")):
            f = 2 if spec == "pair" else int(spec[5:])
            return _relabel(np.where(lev == 0, -1, lev * self.K + pos[:, 0] // f))
        raise ValueError(f"Unknown groups {spec!r} for a {self.dim}-D wavelet frame.")
