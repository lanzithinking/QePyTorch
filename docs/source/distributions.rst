.. role:: hidden
    :class: hidden-section

qpytorch.distributions
===================================

QPyTorch distribution objects are essentially the same as GPyTorch distribution objects excepted those :hlmod:`highlighted`.
For the most part, QPyTorch relies on torch's distribution library.
Since v0.3, the q-exponential distributions are the *consistent* ones: a q-exponential random vector is a
Gaussian scale mixture :math:`\mathbf u=\boldsymbol\mu+\mathbf L\mathbf z/\sqrt\xi`, with
:math:`\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)` and a mixing variable :math:`\xi\sim F_q`
(:obj:`~qpytorch.distributions.QExponentialMixing`) whose law depends only on the power :math:`q\in(0,2]`.
Its marginals and conditionals stay in the family, so the Q-exponential process (Q-EP) is a genuine stochastic
process. The legacy q-exponential distributions of QPyTorch v0.2 (Li et al., 2023) are kept for comparison as
:obj:`~qpytorch.distributions.LegacyQExponential`, :obj:`~qpytorch.distributions.LegacyMultivariateQExponential`
and :obj:`~qpytorch.distributions.LegacyMultitaskMultivariateQExponential`.

We implement a custom :obj:`~qpytorch.distributions.MultivariateQExponential` that accepts
:obj:`~linear_operator.operators.LinearOperator` objects for covariance matrices. This allows us to use custom
linear algebra operations, which makes this more efficient.

In addition, we implement a :obj:`~qpytorch.distributions.MultitaskMultivariateQExponential` which
can be used with multi-output Q-exponential process models, and a
:obj:`~qpytorch.distributions.LocalQExponential` (local mixing: one mixing variable per group of coordinates).

.. note::

  If Pyro is available, all GPyTorch distribution objects inherit Pyro's distribution methods
  as well.

.. automodule:: qpytorch.distributions
.. currentmodule:: qpytorch.distributions


Distribution
-----------------------------

.. autoclass:: Distribution
   :members:


Delta
----------------------------------

.. class:: Delta(v, log_density=0.0, event_dim=0, validate_args=None)

  (Borrowed from Pyro.) Degenerate discrete distribution (a single point).

  Discrete distribution that assigns probability one to the single element in
  its support. Delta distribution parameterized by a random choice should not
  be used with MCMC based inference, as doing so produces incorrect results.

  :param v: The single support element.
  :param log_density: An optional density for this Delta. This is useful to
    keep the class of Delta distributions closed under differentiable
    transformation.
  :param event_dim: Optional event dimension, defaults to zero.
  :type v: torch.Tensor
  :type log_density: torch.Tensor
  :type event_dim: int


MultivariateNormal
-----------------------------

.. autoclass:: MultivariateNormal
   :members:
   :special-members: __getitem__


MultitaskMultivariateNormal
----------------------------------

.. autoclass:: MultitaskMultivariateNormal
   :members:
   :special-members: __getitem__


:hlmod:`QExponential`
-----------------------------

.. autoclass:: QExponential
   :members:
   :special-members: __getitem__


:hlmod:`MultivariateQExponential`
----------------------------------

.. autoclass:: MultivariateQExponential
   :members:
   :special-members: __getitem__


:hlmod:`MultitaskMultivariateQExponential`
-------------------------------------------

.. autoclass:: MultitaskMultivariateQExponential
   :members:
   :special-members: __getitem__


:hlmod:`Power`
-----------------------------

.. autoclass:: Power
   :members:
   :special-members: data

:hlmod:`QExponentialMixing`
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialMixing
   :members:

:hlmod:`sample_qexponential_mixing`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: sample_qexponential_mixing

:hlmod:`qexponential_kappa`
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: qexponential_kappa

:hlmod:`LogMTable`
~~~~~~~~~~~~~~~~~~

.. autoclass:: LogMTable
   :members:


:hlmod:`LocalQExponential`
-----------------------------

.. autoclass:: LocalQExponential
   :members:


Legacy Q-Exponential Distributions
-----------------------------------

:hlmod:`LegacyQExponential`
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: LegacyQExponential
   :members:
   :special-members: __getitem__


:hlmod:`LegacyMultivariateQExponential`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: LegacyMultivariateQExponential
   :members:
   :special-members: __getitem__


:hlmod:`LegacyMultitaskMultivariateQExponential`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: LegacyMultitaskMultivariateQExponential
   :members:
   :special-members: __getitem__


