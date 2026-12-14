"""Public namespaces for operators that belong to a model rather than a domain.

A model owns ``models/<model>/<op>/`` in the definition tree, in each backend
tree and in ``csrc/kernels``; its operators are called as
``flashinfer.<model>.<op>``. The namespace modules are built from the catalog
instead of being checked in, so bringing up a new model is exactly the set of
directories it owns -- there is no file here to remember to edit, and a model
with no operators produces no namespace.
"""

import sys
import types

from .operators.catalog import install_exports, models


def install(namespace):
    """Create one ``flashinfer.<model>`` module per model and publish it."""
    installed = []
    for model in models():
        name = __name__.rsplit(".", 1)[0] + "." + model
        module = types.ModuleType(name)
        module.__doc__ = "Operators owned by the " + model + " model."
        module.__all__ = []
        install_exports(module.__dict__, domain=model)
        # sys.modules is what makes ``import flashinfer.<model>`` and
        # ``from flashinfer.<model> import op`` work for a synthesized module.
        sys.modules[name] = module
        namespace[model] = module
        installed.append(model)
    return tuple(installed)
