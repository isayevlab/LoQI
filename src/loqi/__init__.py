"""Molecular conformer generation with LoQI."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loqi.analysis import EnergyStats as EnergyStats
    from loqi.analysis import InputRecord as InputRecord
    from loqi.analysis import MoleculeSummary as MoleculeSummary
    from loqi.analysis import check_mol_clashes as check_mol_clashes
    from loqi.analysis import check_mol_stereochemistry as check_mol_stereochemistry
    from loqi.analysis import check_mol_topology as check_mol_topology
    from loqi.analysis import compute_energy_stats as compute_energy_stats
    from loqi.analysis import write_conformers as write_conformers
    from loqi.api import LoadedModel as LoadedModel
    from loqi.api import generate_conformers as generate_conformers
    from loqi.api import load_model as load_model
    from loqi.postprocess import RelaxationStats as RelaxationStats
    from loqi.postprocess import relax_conformers as relax_conformers
    from loqi.postprocess import select_unique_irmsd as select_unique_irmsd
    from loqi.postprocess import sort_conformers_by_energy as sort_conformers_by_energy
    from loqi.registry import DEFAULT_MODEL as DEFAULT_MODEL
    from loqi.registry import MODELS as MODELS
    from loqi.registry import ModelEntry as ModelEntry
    from loqi.registry import checkpoint_path as checkpoint_path

try:
    __version__ = version("loqi")
except PackageNotFoundError:
    __version__ = "1.2.0rc1"

# Keep metadata commands independent of RDKit, PyTorch and training imports.
_EXPORTS = {
    "DEFAULT_MODEL": "registry",
    "MODELS": "registry",
    "EnergyStats": "analysis",
    "InputRecord": "analysis",
    "LoadedModel": "api",
    "ModelEntry": "registry",
    "MoleculeSummary": "analysis",
    "RelaxationStats": "postprocess",
    "check_mol_clashes": "analysis",
    "check_mol_stereochemistry": "analysis",
    "check_mol_topology": "analysis",
    "checkpoint_path": "registry",
    "compute_energy_stats": "analysis",
    "generate_conformers": "api",
    "load_model": "api",
    "relax_conformers": "postprocess",
    "select_unique_irmsd": "postprocess",
    "sort_conformers_by_energy": "postprocess",
    "write_conformers": "analysis",
}

__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
