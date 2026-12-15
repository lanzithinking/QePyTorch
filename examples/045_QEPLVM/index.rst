QEP Latent Variable Models
==========================

In QPyTorch, we can fit latent variable models based on q-exponential processes.
See the `Q-Exponential Latent Variable Model (QEP-LVM)`_ for example.
Interestingly, QEP-LVM learns latent representations regularized by the parameter :math:`q>0`: 
smaller :math:`q` leads to more compact latent representation.
Check this `QEP-LVM regularizes latent representations`_ notebook.
Both notebooks reproduce `Obite et al. (2025)`_ with the legacy Q-EP of QPyTorch v0.2 (``qpytorch.legacy``) and compare it with the consistent Q-EP:
the regularization comes from the legacy prior on the latent variables, whose density has a pole at zero for :math:`q<2`.

.. toctree::
   :maxdepth: 1
   :hidden:

   QExponential_Process_Latent_Variable_Models_with_Stochastic_Variational_Inference.ipynb
   QEP_LVM_for_Regularizing_Latent_Representations.ipynb

.. _Q-Exponential Latent Variable Model (QEP-LVM):
  ./QExponential_Process_Latent_Variable_Models_with_Stochastic_Variational_Inference.ipynb

.. _QEP-LVM regularizes latent representations:
  ./QEP_LVM_for_Regularizing_Latent_Representations.ipynb

.. _Obite et al. (2025):
  https://openreview.net/pdf?id=VOoJEQlLW5
