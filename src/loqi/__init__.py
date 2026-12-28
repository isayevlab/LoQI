"""Molecular conformer generation with LoQI."""

from importlib.metadata import PackageNotFoundError, version

from loqi.api import LoadedModel, generate_conformers, load_model
from loqi.postprocess import relax_conformers, select_unique_irmsd
from loqi.registry import DEFAULT_MODEL, MODELS, ModelEntry, checkpoint_path

try:
    __version__ = version("loqi")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "LoadedModel",
    "ModelEntry",
    "__version__",
    "checkpoint_path",
    "generate_conformers",
    "load_model",
    "relax_conformers",
    "select_unique_irmsd",
]
