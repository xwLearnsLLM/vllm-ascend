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
from importlib import import_module

from .operators.catalog import definition, entries, install_exports, models
from .runtime import SchemaError


def _install_explicit_exports(module, model):
    for record in entries():
        if record["model"] != model or record["export"]:
            continue
        public_entry = definition(record["op"]).public_entry
        path, _, entry = (public_entry or "").partition(":")
        if path != record["module"]:
            continue
        exports = import_module(path)
        names = getattr(exports, "__all__", ())
        if names and entry not in names:
            raise SchemaError("model facade must export its declared public entry: " + public_entry)
        for name in names:
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
                raise SchemaError("invalid model facade export: " + repr(name))
            if hasattr(module, name):
                # install_exports already publishes model-owned public_entry operators.
                continue
            setattr(module, name, getattr(exports, name))
            module.__all__.append(name)


def install(namespace):
    """Create one ``flashinfer.<model>`` module per model and publish it."""
    installed = []
    for model in models():
        name = __name__.rsplit(".", 1)[0] + "." + model
        module = types.ModuleType(name)
        module.__doc__ = "Operators owned by the " + model + " model."
        module.__all__ = []
        install_exports(module.__dict__, domain=model)
        _install_explicit_exports(module, model)
        # sys.modules is what makes ``import flashinfer.<model>`` and
        # ``from flashinfer.<model> import op`` work for a synthesized module.
        sys.modules[name] = module
        namespace[model] = module
        installed.append(model)
    return tuple(installed)
