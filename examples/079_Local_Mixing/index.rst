Local Mixing
===============================================

A consistent QEP has one mixing variable, which scales the whole function: a global random amplitude.
**Local mixing** gives each group of basis coefficients (e.g. the wavelet coefficients at one position and scale)
its own mixing variable, so that the amplitude of the function adapts locally, to the edges of an image or to the
volatility of a time series in a window. QPyTorch provides the bases and groupings
(:mod:`qpytorch.utils.local_mixing`: cosine and wavelet bases, windows in the physical domain, frequency bands and
scales in the spectral domain), the local consistent q-exponential distribution
(:class:`~qpytorch.distributions.LocalQExponential`) and linear models with this prior, fitted by MAP, variational
Bayes or Gibbs sampling (:class:`~qpytorch.models.LocalQEPLinearModel`).

The `Local Mixing Beats Global Mixing`_ example reconstructs the Shepp-Logan phantom from noisy CT data, where local
mixing halves the error of the (global) consistent QEP.

.. toctree::
   :glob:
   :maxdepth: 1
   :hidden:

   Local_Mixing_Beats_Global_Mixing.ipynb

.. _Local Mixing Beats Global Mixing:
  Local_Mixing_Beats_Global_Mixing.ipynb
