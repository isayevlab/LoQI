"""Molecular conformer generation with LoQI."""

from importlib.metadata import PackageNotFoundError, version

from loqi.analysis import (
    EnergyStats,
    InputRecord,
    MoleculeSummary,
    check_mol_stereochemistry,
    check_mol_topology,
    compute_energy_stats,
    write_conformers,
)
from loqi.api import LoadedModel, generate_conformers, load_model
from loqi.postprocess import RelaxationStats, relax_conformers, select_unique_irmsd, sort_conformers_by_energy
from loqi.registry import DEFAULT_MODEL, MODELS, ModelEntry, checkpoint_path

try:
    __version__ = version("loqi")
except PackageNotFoundError:
    __version__ = "1.1.0"

__all__ = [
    "DEFAULT_MODEL",
    "MODELS",
    "EnergyStats",
    "InputRecord",
    "LoadedModel",
    "ModelEntry",
    "MoleculeSummary",
    "RelaxationStats",
    "__version__",
    "check_mol_stereochemistry",
    "check_mol_topology",
    "checkpoint_path",
    "compute_energy_stats",
    "generate_conformers",
    "load_model",
    "relax_conformers",
    "select_unique_irmsd",
    "sort_conformers_by_energy",
    "write_conformers",
]
