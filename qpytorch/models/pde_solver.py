#!/usr/bin/env python3

import torch
from torch.autograd.functional import jacobian
from torch.func import vmap, jacrev
from linear_operator.operators import IdentityLinearOperator, DiagLinearOperator

from .approximate_qep import ApproximateQEP
from ..distributions import MultivariateQExponential
from ..legacy.distributions import MultivariateQExponential as LegacyMultivariateQExponential

class PDESolver(ApproximateQEP):
    """
    The Bayesian solver to partial differential equation (PDE) based on q-exponential process (QEP).
    The class takes the left-hand side function of a PDE and propagates the approximate QEP distribution.
    
    :param lhs_f: a callable that returns the left-hand side of a PDE.
    :param ~qpytorch.variational._VariationalStrategy variational_strategy: The strategy that determines
        how the model marginalizes over the variational distribution (over inducing points)
        to produce the approximate posterior distribution (over data)
    """
    def __init__(self, lhs_f, variational_strategy):
        super().__init__(variational_strategy)
        self.lhs_f = lhs_f
        assert callable(self.lhs_f), "lhs_f must be a function that returns the left-hand side of a PDE."
    
    def forward(self):
        raise NotImplementedError
    
    def qloss(self, lhs, rhs, power=2.0):
        r"""
        Loss defined by the q-exponential density of the PDE residual :math:`h-P(\tilde u)`: the negative log density
        of `rhs` under :math:`\textrm{q-ED}(P(\tilde u),\mathbf I)`. It grows with the size of the residual and is
        differentiable with respect to `lhs`.

        :param lhs: The left-hand side :math:`P(\tilde u)` (`... x N`).
        :param rhs: The right-hand side :math:`h` (`... x N`).
        :param power: The power :math:`q\in(0,2]`. (Default: 2.0.)
        """
        identity = IdentityLinearOperator(lhs.shape[-1], lhs.shape[:-1], dtype=lhs.dtype, device=lhs.device)
        qep = MultivariateQExponential(lhs, identity, power=torch.as_tensor(power, dtype=lhs.dtype, device=lhs.device))
        return -qep.log_prob(rhs)
    
    def linearize_PDE(self, u0, batch_jacobian=False):
        r"""
        Linearize PDE left-hand side by Taylor expansion:
        
        .. math::
        
            P(\tilde{u}) \approx P(\tilde{u}_0) + \nabla P(\tilde{u}_0)(\tilde{u}-\tilde{u}_0)
        
        where :math:`\tilde u_0` is the reference.
        
        :param u0: reference of linearization.
        :param batch_jacobian: If True, compute batch Jacobian. (Default: False.)
        :return: A tuple of value :math:`P(\tilde{u}_0)` and Jacobian :math:`\nabla P(\tilde{u}_0)`. The value is
            differentiable with respect to `u0`; the Jacobian is not (it is computed without a graph, and `u0` is not
            modified).
        """
        fun = self.lhs_f(u0)
        u0_ = u0.detach()
        jac = vmap(jacrev(self.lhs_f))(u0_) if batch_jacobian else jacobian(self.lhs_f, u0_)
        return fun, jac
    
    def propagate(self, dist, u0=None, eps=1e-6, diag=True, **kwargs) -> MultivariateQExponential:
        r"""
        Propagate approximating (variational) distribution :math:`\tilde{u} \sim \textrm{q-ED}(\mu, \Sigma)` through linearization:
        
        .. math::
        
            P(\tilde{u}) \sim \textrm{q-ED}(\mu_*, \Sigma_*), \
            
            \mu_* = P(\tilde{u}_0) + \nabla P(\tilde{u}_0)(\mu-\tilde{u}_0), \quad \Sigma_* = P(\tilde{u}_0) \Sigma P(\tilde{u}_0)^{\mathsf T} + \delta I.
        
        :param dist: approximating (variational) distribution, usually :class:`~qpytorch.distributions.MultitaskMultivariateQExponential`.
        :param u0: reference of linearization. (Default: the mean of `dist`, detached.) The reference is a constant of
            the linearization: derivatives flow through :math:`\mu` (and :math:`\Sigma`) only.
        :param eps: small nugget added to the diagonal of propagated covariance. (Default: 1e-6.)
        :param diag: if True, make the propagated covariance diagonal. (Default: True.)
        """
        mu, covar = dist.mean, dist.lazy_covariance_matrix
        u0 = mu.detach() if u0 is None else u0.detach()
        batch_dim = len(covar.shape[:-2])
        linrz = self.linearize_PDE(u0, batch_jacobian=batch_dim > 0)
        fun, jac = linrz
        mu_ = fun + (jac*(mu-u0).reshape(mu.shape[:batch_dim]+(1,)*(fun.ndim-batch_dim)+mu.shape[batch_dim:])).sum(dim=tuple(range(-(mu.ndim-batch_dim), 0)))
        if not kwargs.pop('interleaved', getattr(dist, '_interleaved', True)):
            jac = jac.permute(tuple(range(fun.ndim))+tuple(range(-1,fun.ndim-jac.ndim-1, -1)))
        jac = jac.reshape(*jac.shape[:fun.ndim],-1)
        covar_jt = covar.matmul(jac.transpose(-1, -2))  # Sigma J^T (works for a tensor or a LinearOperator)
        if not diag:
            covar_ = jac.matmul(covar_jt) + eps * torch.eye(jac.shape[-2], dtype=jac.dtype, device=jac.device)
        else:
            var_ = (jac * covar_jt.transpose(-1, -2)).sum(-1) + eps
            covar_ = DiagLinearOperator(var_)
        if isinstance(dist, LegacyMultivariateQExponential):
            return LegacyMultivariateQExponential(mu_, covar_, power=dist.power)
        # a (linearized) linear map of a consistent q-ED is a consistent q-ED with the same mixing law
        mixing_kwargs = dist.mixing_kwargs if isinstance(dist, MultivariateQExponential) else {"power": dist.power}
        return MultivariateQExponential(mu_, covar_, **mixing_kwargs)