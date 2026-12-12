#!/usr/bin/env python3

from gpytorch.module import Module as GModule


class Module(GModule):
    def named_hyperparameters(self):
        from .variational._variational_distribution import _VariationalDistribution

        for module_prefix, module in self.named_modules():
            if not isinstance(module, _VariationalDistribution):
                for elem in module.named_parameters(prefix=module_prefix, recurse=False):
                    yield elem
            else:  # the tilt of the mixing law of a natural variational distribution (see below)
                for name, param in module.named_parameters(prefix=module_prefix, recurse=False):
                    if _is_natural_tilt(module, name):
                        yield name, param

    def named_variational_parameters(self):
        r"""
        The parameters of the variational distributions, for :class:`~qpytorch.optim.NGD` with a natural
        variational distribution. The tilt :math:`(\nu,\rho)` of the mixing law of a natural variational
        distribution is not a natural parameter, and a natural gradient step (a gradient step of size
        `lr * num_data`) would blow it up, so it is listed with :meth:`named_hyperparameters` instead.
        """
        from .variational._variational_distribution import _VariationalDistribution

        for module_prefix, module in self.named_modules():
            if isinstance(module, _VariationalDistribution):
                for name, param in module.named_parameters(prefix=module_prefix, recurse=False):
                    if not _is_natural_tilt(module, name):
                        yield name, param

    def update_added_loss_term(self, name, added_loss_term):
        from .mlls import AddedLossTerm

        if not isinstance(added_loss_term, AddedLossTerm):
            raise RuntimeError("added_loss_term must be a AddedLossTerm")
        if name not in self._added_loss_terms.keys():
            raise RuntimeError("added_loss_term {} not registered".format(name))
        self._added_loss_terms[name] = added_loss_term


def _is_natural_tilt(module, name: str) -> bool:
    """True for the tilt of the mixing law of a natural variational distribution."""
    from .variational.natural_variational_distribution import _NaturalVariationalDistribution

    return isinstance(module, _NaturalVariationalDistribution) and name.rsplit(".", 1)[-1] in (
        "raw_variational_nu",
        "raw_variational_rho",
    )
