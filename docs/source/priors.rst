.. role:: hidden
    :class: hidden-section

qpytorch.priors
===================================

QPyTorch prior objects are ported from GPyTorch excepted those :hlmod:`highlighted`.

.. note::
  The Q-exponential priors of the legacy Q-EP of QPyTorch v0.2 (Li et al., 2023) have the same names in
  :mod:`qpytorch.legacy.priors`; see :doc:`qpytorch.legacy <legacy>`.

.. automodule:: qpytorch.priors
.. currentmodule:: qpytorch.priors


Prior
----------------

.. autoclass:: Prior
   :members:


Standard Priors
-----------------------------

:hidden:`GammaPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: GammaPrior
   :members:

:hidden:`HalfCauchyPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: HalfCauchyPrior
   :members:

:hidden:`LKJCovariancePrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: LKJCovariancePrior
   :members:

:hidden:`MultivariateNormalPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultivariateNormalPrior
   :members:

:hlmod:`MultivariateQExponentialPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultivariateQExponentialPrior
   :members:

:hidden:`NormalPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: NormalPrior
   :members:

:hlmod:`QExponentialPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialPrior
   :members:

:hidden:`SmoothedBoxPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: SmoothedBoxPrior
   :members:
