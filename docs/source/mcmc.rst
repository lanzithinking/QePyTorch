.. role:: hidden
    :class: hidden-section

qpytorch.mcmc
===================================

.. automodule:: qpytorch.mcmc
.. currentmodule:: qpytorch.mcmc

Exact posterior and MCMC samplers for latent consistent Q-EP models with fixed hyper-parameters, written as
Gaussian scale mixtures :math:`\mathbf u=\boldsymbol\mu+\mathbf L\mathbf z`,
:math:`\mathbf z\mid\xi\sim\mathcal N(\mathbf 0,\mathbf I/\xi)`, :math:`\xi\sim F_q`. They run on CPU or GPU, in the
precision of the inputs, and use the fast draws of the mixing variable of :mod:`qpytorch.distributions`.

One-layer model
-----------------------------

.. automodule:: qpytorch.mcmc.latent
    :noindex:
.. currentmodule:: qpytorch.mcmc

.. autoclass:: LatentQEP
   :members:

Two-layer model
-----------------------------

.. automodule:: qpytorch.mcmc.deep_latent
    :noindex:
.. currentmodule:: qpytorch.mcmc

.. autoclass:: DeepLatentQEP
   :members:

Building blocks
-----------------------------

.. autofunction:: elliptical_slice

.. autofunction:: robbins_monro
