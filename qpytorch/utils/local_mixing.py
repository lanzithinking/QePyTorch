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
* :class:`GradientFrame`: a tight frame of the same span whose coefficients are the differences of the field between
  neighbouring cells, :math:`\mathbf T^\top=\nabla(-\Delta)^{-1/2}` (plus the mean), for local mixing of the
  gradient (where the jumps are), in 1-D and 2-D;
* :class:`CovariancePreservingMap`: :math:`\theta=\Lambda^{1/2}\mathbf Tz` for any of these frames
  (:math:`\mathbf T=\mathbf I` for the cosine basis): with :math:`\mathbf T\mathbf T^\top=\mathbf I`, a local
  prior on :math:`z` gives :math:`\theta` the covariance of the GP with spectrum :math:`\Lambda` for any grouping;
* groupings (`groups(spec)` of each basis or frame, or the generic :func:`window_groups` and :func:`frequency_groups`):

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

import functools
import math
from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

__all__ = [
    "CosineBasis",
    "CovariancePreservingMap",
    "GradientFrame",
    "WaveletFrame",
    "dct_matrix",
    "frequency_groups",
    "matern_spectrum",
    "window_groups",
]


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """The precision of the tables of a basis: at least single (the phases of half-precision tables overflow)."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _constant(fn):
    """Build the constant tables of a basis as normal tensors, also in inference mode, so that they can be saved for
    backward later (and without gradient)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.inference_mode(False), torch.no_grad():
            return fn(*args, **kwargs)

    return wrapper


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
    r"""
    The first `K` columns of the orthonormal DCT-II matrix: :math:`D_{ik}=c_k\cos(\pi k(i+1/2)/n)` (`n x K`), computed
    in at least single precision and rounded to `dtype`.
    """
    work = _work_dtype(dtype)
    i = torch.arange(n, dtype=work, device=device)[:, None]
    k = torch.arange(K, dtype=work, device=device)[None, :]
    D = torch.cos(math.pi * k * (i + 0.5) / n) * math.sqrt(2.0 / n)
    D[:, 0] = 1.0 / math.sqrt(n)
    return D.to(dtype)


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

    @_constant
    def __init__(self, n: int, K: int, dim: int = 1, device=None, dtype=torch.float64):
        if dim not in (1, 2):
            raise ValueError("dim must be 1 or 2.")
        if K > n:
            raise ValueError(f"K = {K} cosine modes need at least K grid points (n = {n}).")
        self.n, self.K, self.dim = n, K, dim
        self.L = K**dim
        self.D = dct_matrix(n, K, device, dtype)
        k = torch.arange(K, dtype=_work_dtype(dtype), device=device)
        k = k if dim == 1 else torch.sqrt(k[:, None] ** 2 + k[None, :] ** 2).reshape(-1)
        self.wavenumbers = k.to(dtype)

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
    k = basis.wavenumbers
    k = k.to(_work_dtype(k.dtype))  # (pi^2 |k|^2 overflows in half precision)
    lam = (1.0 / lengthscale**2 + math.pi**2 * k**2) ** (-alpha)
    if normalize:
        lam = lam * (basis.n**basis.dim / lam.sum())
    return lam.to(basis.wavenumbers.dtype)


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

    @_constant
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
        W = np.eye(K)  # 1-D analysis of the coarse values: w = W x
        for j in range(levels):
            N = K >> j
            Wj = np.eye(K)
            Wj[:N, :N] = _dwt_step(N, wavelet)
            W = Wj @ W
        work = _work_dtype(dtype)
        C = dct_matrix(K, K, device, work).T  # theta_1D = C x
        self.C = C.to(dtype)
        self.device, self.dtype = self.C.device, dtype  # (the device where the tables are, also for device=None)
        self.T1 = (C @ torch.as_tensor(W.T, dtype=work, device=self.device)).to(dtype)  # 1-D: theta = T1 w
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
                torch.as_tensor(_dwt_step(K >> j, wavelet), dtype=dtype, device=self.device) for j in range(levels)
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
            self._T = self._build_T()
        return self._T

    @_constant
    def _build_T(self) -> Tensor:
        L = self.L
        T = torch.empty(L, L, dtype=self.dtype, device=self.device)
        chunk = max(1, min(L, int(2**26 // L)))
        for j0 in range(0, L, chunk):
            j1 = min(L, j0 + chunk)
            E = torch.zeros(j1 - j0, L, dtype=self.dtype, device=self.device)
            E[torch.arange(j1 - j0), torch.arange(j0, j1)] = 1.0
            T[:, j0:j1] = self.theta_of_w(E).T
        return T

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


# ------------------------------------------------------------------------------------------------ gradient frame
class GradientFrame:
    r"""
    A tight frame of the span of :math:`K` cosine modes per dimension (:class:`CosineBasis`) whose coefficients are
    the differences of the field between neighbouring cells, on a regular grid of :math:`n\ge K` cells per dimension
    (default :math:`n=K`, the grid of :class:`WaveletFrame`): :math:`\theta=\mathbf Tw` with

    .. math::

        \mathbf T^\top\theta=\big(-\nabla(-\Delta)^{-1/2}\theta,\ \theta_0\big),\qquad
        \mathbf T\mathbf T^\top=\mathbf I_L,

    :math:`\nabla` the forward differences across the faces between cells (:math:`u_i-u_{i-1}`) and :math:`\Delta`
    the Neumann Laplacian of the grid, diagonal in the cosine modes (eigenvalues :math:`-h_k^2`, or
    :math:`-(h_k^2+h_l^2)` in 2-D, :math:`h_k=2\sin(\pi k/(2n))`); the last coefficient is the mean mode
    :math:`\theta_0`. In 1-D, :math:`\mathbf T` is `K x n` (orthogonal for :math:`n=K`); in 2-D it is
    `K^2 x (2n(n-1)+1)`: about twice as many coefficients as :math:`\theta`, a tight frame rather than a basis. The
    transforms are matrix-free (:attr:`T` builds the matrix).

    With the covariance-preserving map :math:`\theta=\Lambda^{1/2}\mathbf Tz` (:class:`CovariancePreservingMap`) and a
    local prior on :math:`z` with one scale :math:`a`, the covariance of :math:`\theta` is
    :math:`\kappa_qa^2\Lambda`, that of the GP with spectrum :math:`\Lambda` up to the factor (:math:`a=\kappa_q^{-1/2}`
    for exactly :math:`\Lambda`), for any grouping, and the mixing variables let the size of the gradient vary from
    place to place: where the jumps are. The mixing law of the consistent Q-EP does not depend on the number of
    coefficients, so with one group the law of :math:`\theta` is exactly the global consistent Q-EP, although
    :math:`z` is longer than :math:`\theta`.

    *Which vector is the gradient.* In 2-D (and in 1-D for :math:`n>K`) :math:`z` is not determined by
    :math:`\theta`: a part of :math:`z` (in the null space of :math:`\mathbf T`) is invisible in the field.
    :meth:`w_of_theta` gives the smallest :math:`w` with :math:`\mathbf Tw=\theta`, i.e. :math:`\mathbf T^\top\mathbf
    Tw` for :math:`\theta=\mathbf Tw`. For :math:`\Lambda=(-\Delta)^{-1}` (the mean aside) this smallest :math:`z` is
    the negative of the differences of the field, :math:`-(u_i-u_{i-1})`; for another spectrum (e.g. Matern) it is a
    filtered gradient. For plots of edges, take the differences of the reconstructed field.

    Layout of :math:`w` (length :attr:`size`): in 1-D, the :math:`n-1` faces between cells :math:`i-1` and :math:`i`
    (:math:`i=1,\dots,n-1`), then the mean; in 2-D, the faces between rows :math:`i-1` and :math:`i` (`(n-1) x n`,
    row-major), those between columns :math:`j-1` and :math:`j` (`n x (n-1)`), then the mean. Per coefficient:
    :attr:`axis` (the axis of the difference, -1 for the mean), :attr:`cells` (the cell :math:`i` of the face between
    cells :math:`i-1` and :math:`i`, in both directions, so that the two components of the gradient at a cell share
    its group; -1 for the mean) and :attr:`centers` (the centre of that cell in :math:`[0,1)^D`). The tables are built
    in at least single precision and rounded to `dtype`.

    :param K: Cosine modes per dimension.
    :param dim: 1 or 2.
    :param n: Cells per dimension of the grid of the differences (:math:`n\ge K`; default :math:`K`).
    """

    @_constant
    def __init__(self, K: int, dim: int = 1, n: Optional[int] = None, device=None, dtype=torch.float64):
        if dim not in (1, 2):
            raise ValueError("dim must be 1 or 2.")
        n = K if n is None else int(n)
        if K > n:
            raise ValueError(f"K = {K} cosine modes need at least K cells (n = {n}).")
        if n < 2:
            raise ValueError("The grid needs at least 2 cells per dimension.")
        self.K, self.n, self.dim, self.dtype = K, n, dim, dtype
        self.L = K**dim
        self.D = dct_matrix(n, K, device, dtype)  # n x K: the cosine modes on the cells
        self.device = self.D.device
        on = dict(dtype=_work_dtype(dtype), device=self.device)
        k = torch.arange(K, **on)
        # (n-1) x K: the differences of the cosine modes across the faces, divided by -h_k (orthonormal sine modes)
        i = torch.arange(1, n, **on)[:, None]
        self.S = (math.sqrt(2.0 / n) * torch.sin(math.pi * i * k[None, :] / n)).to(dtype)
        h = 2.0 * torch.sin(math.pi * k / (2 * n))
        face, cell = np.arange(1, n), np.arange(n)
        if dim == 1:
            self.size = n
            self._e0 = torch.zeros(K, dtype=dtype, device=self.device)
            self._e0[0] = 1.0
            self.axis = np.r_[np.zeros(n - 1, dtype=int), -1]
            self.cells = np.r_[face, -1][:, None]
        else:
            r = torch.sqrt(h[:, None] ** 2 + h[None, :] ** 2)
            r[0, 0] = 1.0
            # K x K weights of the row and column differences
            self._row, self._col = (h[:, None] / r).to(dtype), (h[None, :] / r).to(dtype)
            self._e0 = torch.zeros(K, K, dtype=dtype, device=self.device)
            self._e0[0, 0] = 1.0
            self.size = 2 * n * (n - 1) + 1
            rows = np.stack(np.meshgrid(face, cell, indexing="ij"), -1).reshape(-1, 2)
            cols = np.stack(np.meshgrid(cell, face, indexing="ij"), -1).reshape(-1, 2)
            self.axis = np.r_[np.zeros(len(rows), dtype=int), np.ones(len(cols), dtype=int), -1]
            self.cells = np.r_[rows, cols, [[-1, -1]]]
        self.centers = np.where(self.cells < 0, 0.5, (self.cells + 0.5) / n)
        self._T = None

    def _check(self, x: Tensor, size: int, name: str) -> Tensor:
        if x.dim() == 0 or x.shape[-1] != size:
            raise ValueError(f"{name} must have {size} entries in its last dimension, not shape {tuple(x.shape)}.")
        return x.to(device=self.device, dtype=self.dtype)

    # -------------------------------------------------- transforms
    def theta_of_w(self, w: Tensor) -> Tensor:
        r""":math:`\theta=\mathbf Tw` for `w` (`... x size`), on the device of the frame."""
        w = self._check(w, self.size, "w")
        n = self.n
        if self.dim == 1:
            return w[..., : n - 1] @ self.S + w[..., -1:] * self._e0
        nr, batch = (n - 1) * n, w.shape[:-1]
        X = w[..., :nr].reshape(*batch, n - 1, n)
        Y = w[..., nr : 2 * nr].reshape(*batch, n, n - 1)
        theta = self._row * (self.S.T @ X @ self.D) + self._col * (self.D.T @ Y @ self.S)
        return (theta + w[..., -1:, None] * self._e0).reshape(*batch, self.L)

    def w_of_theta(self, theta: Tensor) -> Tensor:
        r""":math:`w=\mathbf T^\top\theta` (the smallest :math:`w` with :math:`\mathbf Tw=\theta`), for `theta`
        (`... x L`), on the device of the frame."""
        theta = self._check(theta, self.L, "theta")
        if self.dim == 1:
            return torch.cat([theta @ self.S.T, theta[..., :1]], -1)
        Th = theta.reshape(*theta.shape[:-1], self.K, self.K)
        X = self.S @ (self._row * Th) @ self.D.T
        Y = self.D @ (self._col * Th) @ self.S.T
        return torch.cat([X.flatten(-2), Y.flatten(-2), Th[..., 0, :1]], -1)

    @property
    def T(self) -> Tensor:
        r"""The `L x size` matrix :math:`\mathbf T` (built once)."""
        if self._T is None:
            self._T = self._build_T()
        return self._T

    @_constant
    def _build_T(self) -> Tensor:
        if self.dim == 1:
            return torch.cat([self.S.T, self._e0[:, None]], 1)
        X = torch.kron(self.S, self.D) * self._row.reshape(-1)
        Y = torch.kron(self.D, self.S) * self._col.reshape(-1)
        return torch.cat([X.T, Y.T, self._e0.reshape(-1, 1)], 1)

    def variances(self, lam: Tensor) -> Tensor:
        r"""
        :math:`\operatorname{diag}(\mathbf T^\top\operatorname{diag}(\lambda)\mathbf T)`: the variances of the
        coefficients :math:`\mathbf T^\top\theta` of a field with spectrum `lam` (`L`) in the cosine basis.
        """
        lam = self._check(torch.as_tensor(lam).reshape(-1), self.L, "lam")
        S2, D2 = self.S**2, self.D**2
        if self.dim == 1:
            return torch.cat([S2 @ lam, lam[:1]])
        Lm = lam.reshape(self.K, self.K)
        X = S2 @ (self._row**2 * Lm) @ D2.T
        Y = D2 @ (self._col**2 * Lm) @ S2.T
        return torch.cat([X.reshape(-1), Y.reshape(-1), Lm[0, :1]])

    # -------------------------------------------------- groups
    def groups(self, spec: str) -> np.ndarray:
        r"""
        Group index of each coefficient for the local prior:

        * `all`: one group (the global consistent Q-EP);
        * `window<B>`: physical domain, :math:`B` (:math:`B\times B`) windows of width :math:`1/B`
          (:func:`window_groups` of :attr:`centers`): the differences at the cells of a window share one mixing
          variable;
        * `cell`: one group per cell (in 2-D, both components of the gradient at the cell, so that edges of every
          direction are treated alike up to the grid).

        In `window<B>` and `cell` the mean forms one group. When the grid is refined, keep the width of the windows
        fixed (`window<B>`), not the number of cells per group: with more and more mixing variables per unit length,
        the prior behaves more and more like the GP.
        """
        if spec == "all":
            return np.zeros(self.size, dtype=int)
        if spec == "cell":
            return window_groups(self.centers, self.n, coarse=self.axis < 0)
        if spec.startswith("window"):
            return window_groups(self.centers, int(spec[6:]), coarse=self.axis < 0)
        raise ValueError(f"Unknown groups {spec!r} for a gradient frame: use all, cell or window<B>.")


# ------------------------------------------------------------------------------------------------ the map to theta
class CovariancePreservingMap:
    r"""
    The map :math:`\theta=\mathbf Mz=\Lambda^{1/2}\mathbf Tz` from frame coefficients :math:`z` (`size`) to the cosine
    coefficients :math:`\theta` (`L`) of a field whose GP has the spectrum :math:`\Lambda=\operatorname{diag}(\lambda)`
    (e.g. :func:`matern_spectrum`), for a frame with :math:`\mathbf T\mathbf T^\top=\mathbf I_L`. Then
    :math:`\mathbf M\mathbf M^\top=\Lambda`: a local prior on :math:`z` with one scale :math:`a`
    (:class:`~qpytorch.distributions.LocalQExponential`) gives :math:`\theta` the covariance :math:`\kappa_qa^2\Lambda`
    for any grouping (:math:`\kappa_q=\mathbb E[\xi^{-1}]`, so :math:`a=\kappa_q^{-1/2}`, or :math:`s=1/\kappa_q` in
    :class:`~qpytorch.models.LocalQEPLinearModel`, for exactly :math:`\Lambda`), the GP itself at :math:`q=2` and the
    global consistent Q-EP with one group. The frame decides what :math:`z` describes and the groups which
    coefficients share a mixing variable:

    * `frame=None` (:math:`\mathbf T=\mathbf I`): the cosine coefficients (the spectral domain, groups of
      :meth:`CosineBasis.groups`);
    * a :class:`WaveletFrame`: wavelet coefficients, localized in space and in frequency (`levels=0`: the values of
      the field on the cells), the physical domain;
    * a :class:`GradientFrame`: the differences of the field between neighbouring cells;
    * a tensor `L x size` with orthonormal rows, e.g. :math:`\mathbf V^\top\mathbf T` for a rotated basis.

    :meth:`z_of_theta` whitens: :math:`z=\mathbf T^\top\Lambda^{-1/2}\theta`, the smallest :math:`z` with
    :math:`\mathbf Mz=\theta` (the only one when :math:`\mathbf T` is square). :meth:`design` gives
    :math:`\mathbf F\mathbf M` for a matrix :math:`\mathbf F` on the cosine coefficients without forming
    :math:`\mathbf M`. This differs from a prior with independent frame coefficients of variances
    :math:`\operatorname{diag}(\mathbf T^\top\Lambda\mathbf T)` (:meth:`WaveletFrame.variances`), whose covariance is
    not that of the GP.

    :math:`\Lambda^{1/2}` is taken from `lam` at each use, so a trainable spectrum (e.g. a parameter) can be updated
    between uses; a spectrum computed from trainable hyperparameters (e.g. :func:`matern_spectrum` of a learned
    length scale) must be computed again for each forward pass, with a new map (cheap: the frame holds the tables).
    Tensors are on the device of the frame (of `lam` without a frame), with its dtype; inputs are moved there.

    :param lam: The spectrum :math:`\lambda>0` (`L`), e.g. :func:`matern_spectrum` (a gradient flows to it).
    :param frame: None, a frame (:class:`WaveletFrame`, :class:`GradientFrame`, or an object with `theta_of_w`,
        `w_of_theta`, `T`, `L`, `size` (default `L`), `device` and `dtype`) or a tensor `L x size`.
    """

    def __init__(self, lam: Tensor, frame=None):
        lam = lam if isinstance(lam, Tensor) else torch.as_tensor(lam)
        floating = lam.dtype if lam.is_floating_point() else torch.float64
        if isinstance(frame, Tensor):
            if frame.dim() != 2:
                raise ValueError(f"T must be a matrix L x size, not of shape {tuple(frame.shape)}.")
            device, dtype = frame.device, frame.dtype if frame.is_floating_point() else floating
            frame, L, size = frame.to(dtype), frame.shape[0], frame.shape[1]
        elif frame is None:
            device, dtype = lam.device, floating
            L = size = lam.numel()
        else:
            device = getattr(frame, "device", None)
            device = torch.device(device) if device is not None else torch.device("cpu")
            dtype, L = getattr(frame, "dtype", torch.float64), int(frame.L)
            size = getattr(frame, "size", None) or L
        if lam.numel() != L:
            raise ValueError(f"The spectrum has {lam.numel()} values for a frame of {L} cosine coefficients.")
        check = lam.detach()
        if check.device.type != "meta" and not bool((torch.isfinite(check) & (check > 0)).all()):  # (one value read)
            raise ValueError("The spectrum must be finite and positive.")
        self.frame, self._lam, self.device, self.dtype = frame, lam, device, dtype
        self.L, self.size = int(L), int(size)

    @property
    def lam(self) -> Tensor:
        """The spectrum (`L`) on the device of the map, with its dtype."""
        return self._lam.to(device=self.device, dtype=self.dtype).reshape(-1)

    @property
    def root(self) -> Tensor:
        r""":math:`\lambda^{1/2}` (`L`), from the spectrum as it is now."""
        return self.lam.sqrt()

    def _check(self, x: Tensor, size: int, name: str) -> Tensor:
        if x.dim() == 0 or x.shape[-1] != size:
            raise ValueError(f"{name} must have {size} entries in its last dimension, not shape {tuple(x.shape)}.")
        return x.to(device=self.device, dtype=self.dtype)

    def _apply_T(self, w: Tensor) -> Tensor:
        if self.frame is None:
            return w
        if isinstance(self.frame, Tensor):
            return w @ self.frame.T
        return self.frame.theta_of_w(w)

    def _apply_Tt(self, v: Tensor) -> Tensor:
        if self.frame is None:
            return v
        if isinstance(self.frame, Tensor):
            return v @ self.frame
        return self.frame.w_of_theta(v)

    def theta_of_z(self, z: Tensor) -> Tensor:
        r""":math:`\theta=\Lambda^{1/2}\mathbf Tz` for `z` (`... x size`)."""
        return self.root * self._apply_T(self._check(z, self.size, "z"))

    def z_of_theta(self, theta: Tensor) -> Tensor:
        r""":math:`z=\mathbf T^\top\Lambda^{-1/2}\theta` for `theta` (`... x L`)."""
        return self._apply_Tt(self._check(theta, self.L, "theta") / self.root)

    def design(self, F: Tensor) -> Tensor:
        r""":math:`\mathbf F\mathbf M` for `F` (`... x L`, e.g. a forward operator on the cosine coefficients), by the
        transforms of the frame (without forming :math:`\mathbf M`): the design matrix of the frame coefficients."""
        return self._apply_Tt(self._check(F, self.L, "F") * self.root)

    def matrix(self) -> Tensor:
        r"""
        The `L x size` matrix :math:`\mathbf M=\Lambda^{1/2}\mathbf T` (e.g. for the design :math:`\mathbf F\mathbf M`
        of :meth:`~qpytorch.models.LocalQEPLinearModel.from_data`, which :meth:`design` forms without it).
        """
        root = self.root
        if self.frame is None:
            return torch.diag(root)
        T = self.frame if isinstance(self.frame, Tensor) else self.frame.T
        return root[:, None] * T.to(device=self.device, dtype=self.dtype)
