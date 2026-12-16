.. role:: hidden
    :class: hidden-section

qpytorch.legacy
===================================

.. module:: qpytorch.legacy

Since v0.3 the q-exponential distributions, likelihoods, priors and variational distributions of QPyTorch implement
the *consistent* Q-exponential process (Q-EP): a Gaussian scale mixture whose finite-dimensional distributions fit
together into a genuine stochastic process. The Q-EP of QPyTorch v0.2 (Li et al., 2023), called the **legacy Q-EP**,
is in :mod:`qpytorch.legacy`. It is kept, with no plan to retire it, to reproduce results obtained with it and to
compare the two. The tutorial :doc:`Legacy vs consistent QEPs <examples/00_Basic_Usage/Legacy_vs_Consistent_QEPs>`
explains how they differ.

:mod:`qpytorch.legacy` mirrors the layout of :mod:`qpytorch`, and each legacy class has the name of its consistent
counterpart:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Legacy classes
   * - :mod:`qpytorch.legacy.distributions`
     - :class:`~qpytorch.legacy.distributions.QExponential`,
       :class:`~qpytorch.legacy.distributions.MultivariateQExponential`,
       :class:`~qpytorch.legacy.distributions.MultitaskMultivariateQExponential`
   * - :mod:`qpytorch.legacy.likelihoods`
     - :class:`~qpytorch.legacy.likelihoods.QExponentialLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.QExponentialLikelihoodWithMissingObs`,
       :class:`~qpytorch.legacy.likelihoods.FixedNoiseQExponentialLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.QExponentialDirichletClassificationLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.HadamardQExponentialLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.MultitaskQExponentialLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.MultitaskFixedNoiseQExponentialLikelihood`,
       :class:`~qpytorch.legacy.likelihoods.MultitaskQExponentialDirichletClassificationLikelihood`
   * - :mod:`qpytorch.legacy.priors`
     - :class:`~qpytorch.legacy.priors.QExponentialPrior`,
       :class:`~qpytorch.legacy.priors.MultivariateQExponentialPrior`
   * - :mod:`qpytorch.legacy.variational`
     - :class:`~qpytorch.legacy.variational.CholeskyVariationalDistribution`,
       :class:`~qpytorch.legacy.variational.MeanFieldVariationalDistribution`,
       :class:`~qpytorch.legacy.variational.NaturalVariationalDistribution`,
       :class:`~qpytorch.legacy.variational.TrilNaturalVariationalDistribution`,
       :class:`~qpytorch.legacy.variational.DeltaVariationalDistribution`
   * - :mod:`qpytorch.legacy.kernels`
     - :class:`~qpytorch.legacy.kernels.QExponentialSymmetrizedKLKernel`

Any other name resolves to the object of the same name in :mod:`qpytorch`: for example,
``qpytorch.legacy.models`` is :mod:`qpytorch.models` and ``qpytorch.legacy.likelihoods.GaussianLikelihood`` is
:class:`qpytorch.likelihoods.GaussianLikelihood`. The models, marginal log likelihoods and variational strategies are
shared, and they act on the legacy or the consistent Q-EP according to the distributions, likelihoods and variational
distributions they are given. One namespace therefore selects the version of a whole model:

.. code-block:: python

    import torch
    import qpytorch


    def make_model(train_x, train_y, legacy=False):
        qep = qpytorch.legacy if legacy else qpytorch
        likelihood = qep.likelihoods.QExponentialLikelihood(power=torch.tensor(1.0))

        class QEPModel(qep.models.ExactQEP):
            def __init__(self):
                super().__init__(train_x, train_y, likelihood)
                self.mean_module = qep.means.ConstantMean()
                self.covar_module = qep.kernels.ScaleKernel(qep.kernels.RBFKernel())

            def forward(self, x):
                return qep.distributions.MultivariateQExponential(
                    self.mean_module(x), self.covar_module(x), power=likelihood.power
                )

        return QEPModel(), likelihood

The same switch applies to approximate models, with ``qep.variational.CholeskyVariationalDistribution`` (or another
variational distribution) and ``qep.variational.VariationalStrategy``.

.. note::

  * Code written for QPyTorch v0.2 runs on the legacy Q-EP when its Q-exponential classes are taken from
    :mod:`qpytorch.legacy` (e.g. ``qpytorch.legacy.distributions.MultivariateQExponential`` in place of
    ``qpytorch.distributions.MultivariateQExponential``).
  * The classes of the two versions can be combined in one model, as the examples
    :doc:`QEP-LVM <examples/045_QEPLVM/index>` and
    :doc:`Solving PDE with QEP <examples/078_QEP_Modeling_with_Derivatives/Solve_PDE_with_QEP>` do to find where a
    difference comes from, but such a model is neither the legacy nor the consistent Q-EP.
  * With missing targets under :class:`~qpytorch.settings.observation_nan_policy` ``'mask'``, a legacy Q-EP with
    :math:`q \neq 2` is evaluated, as in QPyTorch v0.2, with the legacy law of the observed coordinates. Since the
    legacy laws are not the marginals of one another, this is a reduced-data approximation, not the likelihood of
    the observed targets under the legacy law of all the targets, and QPyTorch warns about it with a
    :class:`~qpytorch.utils.warnings.QEPInputWarning`. The consistent Q-EP gives the exact likelihood of the observed
    targets.
  * The ``Legacy``-prefixed names of the QPyTorch 0.3 development versions (e.g.
    ``qpytorch.distributions.LegacyMultivariateQExponential``) still resolve to these classes, with a
    :class:`DeprecationWarning`.


qpytorch.legacy.distributions
-----------------------------------

.. automodule:: qpytorch.legacy.distributions
.. currentmodule:: qpytorch.legacy.distributions

:hlmod:`QExponential`
~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponential
   :members:
   :special-members: __getitem__


:hlmod:`MultivariateQExponential`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultivariateQExponential
   :members:
   :special-members: __getitem__


:hlmod:`MultitaskMultivariateQExponential`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultitaskMultivariateQExponential
   :members:
   :special-members: __getitem__


qpytorch.legacy.likelihoods
-----------------------------------

.. automodule:: qpytorch.legacy.likelihoods
.. currentmodule:: qpytorch.legacy.likelihoods

:hlmod:`QExponentialLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialLikelihood
   :members:
   :show-inheritance:


:hlmod:`QExponentialLikelihoodWithMissingObs`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialLikelihoodWithMissingObs
   :members:
   :show-inheritance:


:hlmod:`FixedNoiseQExponentialLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: FixedNoiseQExponentialLikelihood
   :members:
   :show-inheritance:


:hlmod:`QExponentialDirichletClassificationLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialDirichletClassificationLikelihood
   :members:
   :show-inheritance:


:hlmod:`HadamardQExponentialLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: HadamardQExponentialLikelihood
   :members:
   :show-inheritance:


:hlmod:`MultitaskQExponentialLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultitaskQExponentialLikelihood
   :members:
   :show-inheritance:


:hlmod:`MultitaskFixedNoiseQExponentialLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultitaskFixedNoiseQExponentialLikelihood
   :members:
   :show-inheritance:


:hlmod:`MultitaskQExponentialDirichletClassificationLikelihood`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultitaskQExponentialDirichletClassificationLikelihood
   :members:
   :show-inheritance:


qpytorch.legacy.priors
-----------------------------------

.. automodule:: qpytorch.legacy.priors
.. currentmodule:: qpytorch.legacy.priors

:hlmod:`QExponentialPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialPrior
   :members:


:hlmod:`MultivariateQExponentialPrior`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MultivariateQExponentialPrior
   :members:


qpytorch.legacy.variational
-----------------------------------

.. automodule:: qpytorch.legacy.variational
.. currentmodule:: qpytorch.legacy.variational

:hlmod:`CholeskyVariationalDistribution`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: CholeskyVariationalDistribution
   :members:
   :show-inheritance:


:hlmod:`MeanFieldVariationalDistribution`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: MeanFieldVariationalDistribution
   :members:
   :show-inheritance:


:hlmod:`NaturalVariationalDistribution`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: NaturalVariationalDistribution
   :members:
   :show-inheritance:


:hlmod:`TrilNaturalVariationalDistribution`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: TrilNaturalVariationalDistribution
   :members:
   :show-inheritance:


:hlmod:`DeltaVariationalDistribution`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: DeltaVariationalDistribution
   :members:
   :show-inheritance:


qpytorch.legacy.kernels
-----------------------------------

.. automodule:: qpytorch.legacy.kernels
.. currentmodule:: qpytorch.legacy.kernels

:hlmod:`QExponentialSymmetrizedKLKernel`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: QExponentialSymmetrizedKLKernel
   :members:
