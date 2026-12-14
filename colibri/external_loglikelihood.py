"""
colibri.external_loglikelihood.py

Module containing the necessary functions to load an external likelihood in Colibri fits.
"""

import importlib.util, inspect, pathlib
import logging

log = logging.getLogger(__name__)


def load_external_loglikelihoods(external_loglikelihood, available):
    """available: dict of framework objects, e.g. {"FIT_XGRID": ..., "pdf_model": ...}"""
    objs = []
    for name, entry in external_loglikelihood.items():
        entry = dict(entry)
        path = pathlib.Path(entry.pop("path"))
        if not path.exists():
            raise FileNotFoundError(
                f"external_loglikelihood '{name}': {path} not found."
            )
        spec = importlib.util.spec_from_file_location(f"_extlike_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        cls = getattr(module, name, None)
        if cls is None:
            raise AttributeError(f"{path} defines no class named '{name}'.")

        declared = inspect.signature(cls.__init__).parameters
        injected = {k: v for k, v in available.items() if k in declared}
        clash = injected.keys() & entry.keys()
        if clash:
            raise ValueError(
                f"'{name}': runcard keys {sorted(clash)} clash with injected objects."
            )

        obj = cls(**injected, **entry)
        if not callable(getattr(obj, "compute_loglikelihood", None)):
            raise AttributeError(
                f"'{name}' must define compute_loglikelihood(pdf, predictions)."
            )
        objs.append(obj)

        log.info("Running with external loglikelihood '%s' from script %s", name, path)

    return objs


def resolve_external_path(path):
    """Absolute paths pass through; relative ones are taken from the current working directory."""
    p = pathlib.Path(path).expanduser()
    if not p.is_absolute():
        p = pathlib.Path.cwd() / p
    return p.resolve()
