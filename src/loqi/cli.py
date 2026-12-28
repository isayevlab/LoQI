"""Modern command-line interface for LoQI conformer generation, post-processing, and diagnostics."""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib.util
import json
import math
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from loqi import __version__
from loqi.fast_inference import DEFAULT_MAX_CUDA_GRAPHS
from loqi.registry import DEFAULT_MODEL, MODELS, checkpoint_path, default_cache_dir, sha256sum

_MODEL_METADATA: dict[str, dict[str, str]] = {
    "loqi_flow_v1.1.0": {
        "family": "Flow Matching (v1.1.0)",
        "default_steps": "25 (variable; heun 8 / euler 15 supported)",
        "chirality": "Full tetrahedral (all elements)",
    },
    "loqi_flow": {
        "family": "Flow Matching (v1.0 legacy)",
        "default_steps": "25 (variable)",
        "chirality": "Carbon-only (--c-chirality)",
    },
    "loqi": {
        "family": "Discrete Diffusion (v1.0 legacy)",
        "default_steps": "25 (fixed)",
        "chirality": "Carbon-only (--c-chirality)",
    },
}


def _rich_console(*, stderr: bool = False):
    try:
        from rich.console import Console

        return Console(stderr=stderr)
    except ImportError:
        return None


def _print_err(msg: str) -> None:
    print(msg, file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="loqi",
        description="LoQI: scalable low-energy molecular conformer generation with quantum mechanical accuracy.",
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # ── sample ───────────────────────────────────────────────────────────────
    sample = sub.add_parser(
        "sample",
        help="Generate 3D conformers for SMILES or structure files with optional AIMNet2 relaxation & iRMSD.",
    )
    io_grp = sample.add_argument_group("input / output")
    io_grp.add_argument(
        "positional_smiles",
        nargs="*",
        metavar="SMILES",
        help="Optional positional SMILES strings (in addition to --smiles / --input).",
    )
    io_grp.add_argument("--smiles", action="append", default=[], metavar="SMILES", help="SMILES string; repeatable.")
    io_grp.add_argument(
        "--input",
        "-i",
        type=Path,
        default=None,
        help="Input file (.smi, .smiles, .sdf, .sdf.gz, .csv, .tsv, .json) or '-' for stdin.",
    )
    io_grp.add_argument("--smiles-col", default=None, help="SMILES column name for CSV/TSV inputs.")
    io_grp.add_argument("--name-col", default=None, help="Molecule name/ID column for CSV/TSV inputs.")
    io_grp.add_argument("--n-confs-col", default=None, help="Per-molecule conformer count column for CSV/TSV inputs.")
    io_grp.add_argument("--delimiter", default=None, help="Custom delimiter for tabular inputs.")

    out_grp = io_grp.add_mutually_exclusive_group(required=True)
    out_grp.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output file (.sdf, .sdf.gz, .xyz, .pdb) or '-' for stdout.",
    )
    out_grp.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write one conformer file per input molecule.",
    )
    io_grp.add_argument(
        "--format",
        choices=("auto", "sdf", "sdf.gz", "xyz", "pdb"),
        default="auto",
        help="Output structure format (default: auto inferred from --output extension, else sdf).",
    )
    io_grp.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Write a structured JSON run summary (timings, conformer counts, energies, QC metrics).",
    )

    gen_grp = sample.add_argument_group("model & sampling")
    gen_grp.add_argument("--n-confs", "-n", type=int, default=10, help="Conformers per molecule (default: 10).")
    gen_grp.add_argument(
        "--model",
        "-m",
        default=DEFAULT_MODEL,
        help=f"Registered model ({', '.join(MODELS)}) or local checkpoint path (default: {DEFAULT_MODEL}).",
    )
    gen_grp.add_argument(
        "--config", default=None, help="Bundled config name or YAML path; needed for checkpoints outside the registry."
    )
    gen_grp.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Checkpoint cache directory (default: $LOQI_CACHE_DIR or {default_cache_dir()}).",
    )
    gen_grp.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu).")
    gen_grp.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    gen_grp.add_argument(
        "--random-seed",
        action="store_true",
        default=False,
        help="Use a non-deterministic random seed instead of --seed.",
    )
    gen_grp.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="Enable torch.use_deterministic_algorithms(True, warn_only=True).",
    )
    gen_grp.add_argument(
        "--steps", type=int, default=None, help="Sampling steps (default: the model's training value)."
    )
    gen_grp.add_argument(
        "--solver",
        choices=("euler", "heun"),
        default="euler",
        help="ODE solver for flow-matching models (default: euler; try heun with --steps 8 for large macrocycles).",
    )
    gen_grp.add_argument(
        "--batch-atoms",
        type=int,
        default=None,
        help="Atom budget per batch at the 50-atom reference size (fast GPU default: 3750).",
    )
    gen_grp.add_argument(
        "--no-add-hs", dest="add_hs", action="store_false", help="Do not add hydrogens to the input molecules."
    )
    gen_grp.add_argument(
        "--c-chirality",
        action="store_true",
        default=False,
        help="Restrict tetrahedral R/S conditioning to four-neighbor carbon centers (for legacy checkpoints).",
    )
    gen_grp.add_argument(
        "--no-stereo-bonds",
        dest="use_stereo_bonds",
        action="store_false",
        default=True,
        help="Disable stereochemistry conditioning graph edges (ablation/debugging).",
    )

    perf_grp = sample.add_argument_group("GPU engine & acceleration")
    perf_grp.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp32"),
        default="auto",
        help="Compute precision for the fast GPU engine (default: auto -> bf16 on Ampere+ GPUs, fp32 on CPU).",
    )
    perf_grp.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        default=False,
        help=(
            "Enable torch.compile (default: mode='default', dynamic=True) for high throughput on large batches."
        ),
    )
    perf_grp.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune"),
        default="default",
        help="torch.compile mode when --compile is set (default: default).",
    )
    perf_grp.add_argument(
        "--no-compile-dynamic",
        dest="compile_dynamic",
        action="store_false",
        default=True,
        help="Disable symbolic dynamic batch sizes when --compile is set.",
    )
    perf_grp.add_argument(
        "--cuda-graphs",
        action="store_true",
        default=False,
        help="Enable pooled CUDA Graph capture (low-latency GPU speedup without Inductor compile wait).",
    )
    perf_grp.add_argument(
        "--max-cuda-graphs",
        type=int,
        default=DEFAULT_MAX_CUDA_GRAPHS,
        help=f"Maximum cached (B, N_pad) CUDA Graphs in the shared LRU pool (default: {DEFAULT_MAX_CUDA_GRAPHS}).",
    )
    perf_grp.add_argument(
        "--no-triton",
        dest="use_triton",
        action="store_false",
        default=True,
        help="Disable fused Triton XEGNNK kernels and use pure PyTorch dense ops.",
    )
    perf_grp.add_argument(
        "--no-fast",
        dest="fast",
        action="store_false",
        default=True,
        help="Disable the fast dense GPU engine and use the legacy PyG sampler.",
    )

    post_grp = sample.add_argument_group("post-processing & quality control")
    post_grp.add_argument(
        "--relax",
        action="store_true",
        default=False,
        help="Relax generated conformers with bundled AIMNet2 wB97M/CPCM and annotate energies.",
    )
    post_grp.add_argument(
        "--relax-fmax",
        type=float,
        default=0.05,
        help="AIMNet2 FIRE force threshold in eV/A when --relax is set (default: 0.05).",
    )
    post_grp.add_argument(
        "--relax-steps",
        type=int,
        default=250,
        help="Maximum AIMNet2 FIRE steps per conformer when --relax is set (default: 250).",
    )
    post_grp.add_argument(
        "--relax-batch-size",
        type=int,
        default=64,
        help="Batch size for AIMNet2 FIRE relaxation (default: 64).",
    )
    post_grp.add_argument(
        "--relax-device",
        default=None,
        help="Torch device for AIMNet2 relaxation (default: same as --device).",
    )
    post_grp.add_argument(
        "--relax-model",
        type=Path,
        default=None,
        help="Optional custom AIMNet2 .jpt checkpoint path.",
    )
    post_grp.add_argument(
        "--irmsd",
        action="store_true",
        default=False,
        help="Prune duplicate conformers per molecule using irmsd (requires `loqi[postprocess]`).",
    )
    post_grp.add_argument(
        "--irmsd-rthr",
        type=float,
        default=0.125,
        help="RMSD threshold in A for --irmsd deduplication (default: 0.125).",
    )
    post_grp.add_argument(
        "--sort-by-energy",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sort conformers per molecule by ascending AIMNet2 energy (default: enabled when --relax is set).",
    )
    post_grp.add_argument(
        "--energy-window",
        type=float,
        default=None,
        help="Discard conformers higher than DELTA kcal/mol above the per-molecule minimum (requires --relax).",
    )
    post_grp.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Keep at most K conformers per molecule after sorting/deduplication.",
    )
    post_grp.add_argument(
        "--stereo-check",
        action="store_true",
        default=False,
        help="Evaluate index-aware 3D R/S & E/Z stereochemistry preservation and annotate loqi_stereo_ok.",
    )
    post_grp.add_argument(
        "--filter-stereo",
        action="store_true",
        default=False,
        help="Drop conformers that fail stereochemistry preservation (implies --stereo-check).",
    )
    post_grp.add_argument(
        "--topology-check",
        action="store_true",
        default=False,
        help="Evaluate 3D bond-length/adjacency topology preservation and annotate loqi_topology_ok.",
    )
    post_grp.add_argument(
        "--filter-topology",
        action="store_true",
        default=False,
        help="Drop conformers that fail 3D topology checks (implies --topology-check).",
    )

    ux_grp = sample.add_argument_group("output & diagnostics")
    ux_grp.add_argument(
        "--strict",
        action="store_true",
        default=False,
        help="Return 1 for invalid inputs, failed samples, skipped relaxations or failed requested checks.",
    )
    ux_grp.add_argument("-q", "--quiet", action="store_true", default=False, help="Suppress progress and info output.")
    ux_grp.add_argument(
        "-v", "--verbose", action="store_true", default=False, help="Show full tracebacks and extra detail."
    )
    ux_grp.add_argument("--no-progress", action="store_true", default=False, help="Disable progress bars.")

    # ── relax ────────────────────────────────────────────────────────────────
    relax = sub.add_parser("relax", help="Relax 3D SDF conformers with explicit hydrogens using AIMNet2.")
    relax.add_argument("--input", "-i", type=Path, required=True, help="3D .sdf or .sdf.gz with explicit hydrogens.")
    relax.add_argument(
        "--output", "-o", type=Path, required=True, help="Output file (.sdf, .sdf.gz, .xyz, .pdb, or '-')."
    )
    relax.add_argument("--format", choices=("auto", "sdf", "sdf.gz", "xyz", "pdb"), default="auto")
    relax.add_argument("--fmax", type=float, default=0.05, help="AIMNet2 FIRE force threshold in eV/A (default: 0.05).")
    relax.add_argument("--steps", type=int, default=250, help="Maximum FIRE steps per conformer (default: 250).")
    relax.add_argument("--batch-size", type=int, default=64, help="AIMNet2 FIRE batch size (default: 64).")
    relax.add_argument("--device", default=None, help="Torch device (default: cuda if available, else cpu).")
    relax.add_argument("--model-path", type=Path, default=None, help="Custom AIMNet2 .jpt path.")
    relax.add_argument("--irmsd", action="store_true", default=False, help="Deduplicate per molecule after relaxation.")
    relax.add_argument("--irmsd-rthr", type=float, default=0.125, help="iRMSD threshold in A (default: 0.125).")
    relax.add_argument(
        "--sort-by-energy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sort conformers per molecule by ascending energy (default: True).",
    )
    relax.add_argument("--energy-window", type=float, default=None, help="Max relative energy in kcal/mol to retain.")
    relax.add_argument("--top-k", type=int, default=None, help="Keep at most K lowest-energy conformers per molecule.")
    relax.add_argument(
        "--keep-invalid",
        action="store_true",
        default=False,
        help="Keep conformers skipped by AIMNet2 single-fragment validity checks unrelaxed.",
    )
    relax.add_argument("-q", "--quiet", action="store_true", default=False)
    relax.add_argument("-v", "--verbose", action="store_true", default=False)

    # ── dedup ────────────────────────────────────────────────────────────────
    dedup = sub.add_parser("dedup", help="Prune duplicate conformers in an existing SDF using iRMSD.")
    dedup.add_argument("--input", "-i", type=Path, required=True, help="Input .sdf or .sdf.gz file.")
    dedup.add_argument(
        "--output", "-o", type=Path, required=True, help="Output file (.sdf, .sdf.gz, .xyz, .pdb, or '-')."
    )
    dedup.add_argument("--format", choices=("auto", "sdf", "sdf.gz", "xyz", "pdb"), default="auto")
    dedup.add_argument("--rthr", type=float, default=0.125, help="iRMSD threshold in A (default: 0.125).")
    dedup.add_argument(
        "--energy-prop",
        default="Energy_kcal_mol",
        help="SDF energy property used to keep the lowest-energy conformer per cluster (default: Energy_kcal_mol).",
    )
    dedup.add_argument("-q", "--quiet", action="store_true", default=False)
    dedup.add_argument("-v", "--verbose", action="store_true", default=False)

    # ── check ────────────────────────────────────────────────────────────────
    check = sub.add_parser("check", help="Check 3D topology and index-aware stereochemistry preservation of an SDF.")
    check.add_argument("--input", "-i", type=Path, required=True, help="Input 3D .sdf or .sdf.gz file.")
    check.add_argument(
        "--ref-smiles",
        default=None,
        help=(
            "Optional reference SMILES (for single-molecule SDFs; else uses loqi_smiles / _Name if valid SMILES)."
        ),
    )
    check.add_argument(
        "--allow-enantiomer",
        action="store_true",
        default=False,
        help="Allow global enantiomer reflection when scoring R/S preservation.",
    )
    check.add_argument("--json", dest="as_json", action="store_true", default=False, help="Output report as JSON.")

    # ── models ───────────────────────────────────────────────────────────────
    models = sub.add_parser("models", help="List registered LoQI checkpoints and their local cache status.")
    models.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Cache directory (default: $LOQI_CACHE_DIR or {default_cache_dir()}).",
    )
    models.add_argument("--verify", action="store_true", default=False, help="Verify SHA-256 digests of cached files.")
    models.add_argument("--json", dest="as_json", action="store_true", default=False, help="Output as JSON.")

    # ── info / doctor ────────────────────────────────────────────────────────
    info = sub.add_parser(
        "info",
        aliases=["doctor"],
        help="Show LoQI environment, GPU/CUDA/BF16/Triton capabilities, optional extras, and cache status.",
    )
    info.add_argument("--cache-dir", type=Path, default=None, help="Cache directory to inspect.")
    info.add_argument("--json", dest="as_json", action="store_true", default=False, help="Output as JSON.")

    # ── download ─────────────────────────────────────────────────────────────
    download = sub.add_parser("download", help="Download registered checkpoint(s) into the cache and print paths.")
    download.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Registered model ({', '.join(MODELS)}); default: {DEFAULT_MODEL}.",
    )
    download.add_argument("--all", dest="download_all", action="store_true", default=False, help="Download all models.")
    download.add_argument("--force", action="store_true", default=False, help="Re-download even if already cached.")
    download.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Cache directory (default: $LOQI_CACHE_DIR or {default_cache_dir()}).",
    )
    download.add_argument("-q", "--quiet", action="store_true", default=False, help="Disable download progress bar.")
    download.add_argument("--no-progress", action="store_true", default=False, help="Disable download progress bar.")

    # ── tui ──────────────────────────────────────────────────────────────────
    tui = sub.add_parser("tui", help="Launch the interactive LoQI terminal UI.")
    tui.add_argument("--smiles", default=None, help="Initial SMILES string to populate in the TUI.")
    tui.add_argument("--input", "-i", type=Path, default=None, help="Optional input file to pre-load.")
    tui.add_argument("--model", "-m", default=DEFAULT_MODEL, help=f"Initial model (default: {DEFAULT_MODEL}).")
    tui.add_argument("--device", default=None, help="Initial device (default: auto).")
    tui.add_argument(
        "--classic",
        action="store_true",
        default=False,
        help="Force the built-in Rich interactive terminal workbench instead of Textual.",
    )
    return parser


def _load_smiles_file(path: Path) -> list[str]:
    """Read whitespace-separated SMILES from a text file, skipping comments and names."""
    smiles = []
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                smiles.append(line.split()[0])
    return smiles


def _group_sdf_records(path: Path) -> tuple[list[Any], list[str]]:
    """Group compatible SDF records and retain their properties on the corresponding conformers."""
    from rdkit import Chem

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    grouped: dict[tuple[str, str, str], Chem.Mol] = {}
    opener = gzip.open if path.name.lower().endswith(".sdf.gz") else open
    with opener(path, "rb") as fh:
        for idx, mol in enumerate(Chem.ForwardSDMolSupplier(fh, removeHs=False), start=1):
            if mol is None or not mol.GetNumConformers():
                raise ValueError(f"Could not read SDF record {idx} in {path}.")
            if not mol.GetConformer().Is3D():
                raise ValueError(f"Expected 3D coordinates in SDF record {idx} in {path}.")
            name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            reference = mol.GetProp("loqi_smiles") if mol.HasProp("loqi_smiles") else ""
            key = (name, reference, Chem.MolToSmiles(mol, isomericSmiles=True))
            conf = Chem.Conformer(mol.GetConformer())
            if key not in grouped:
                base = Chem.Mol(mol)
                base.RemoveAllConformers()
                for prop in base.GetPropNames():
                    base.ClearProp(prop)
                grouped[key] = base
            else:
                base = grouped[key]
                order = mol.GetSubstructMatch(base, useChirality=True)
                if len(order) != base.GetNumAtoms():
                    raise ValueError(f"Cannot align atom order for SDF record {idx} in {path}.")
                conf.SetPositions(conf.GetPositions()[list(order)])
            for prop in mol.GetPropNames():
                conf.SetProp(prop, mol.GetProp(prop))
            base.AddConformer(conf, assignId=True)
    return list(grouped.values()), [name for name, _, _ in grouped]


def _conformer_energies(mol: Any, prop: str) -> list[float]:
    values = []
    for conf in mol.GetConformers():
        try:
            values.append(float(conf.GetProp(prop)))
        except (KeyError, ValueError):
            values.append(math.nan)
    return values


def _preflight_sample(args: argparse.Namespace) -> int | None:
    """Validate CLI arguments and optional dependencies before heavy model downloads/compute."""
    if args.n_confs < 1:
        _print_err(f"error: --n-confs must be at least 1 (got {args.n_confs})")
        return 2
    if args.steps is not None and args.steps < 1:
        _print_err(f"error: --steps must be at least 1 (got {args.steps})")
        return 2
    if args.batch_atoms is not None and args.batch_atoms < 1:
        _print_err(f"error: --batch-atoms must be at least 1 (got {args.batch_atoms})")
        return 2
    if args.max_cuda_graphs < 1:
        _print_err(f"error: --max-cuda-graphs must be at least 1 (got {args.max_cuda_graphs})")
        return 2
    if args.relax_fmax <= 0:
        _print_err(f"error: --relax-fmax must be positive (got {args.relax_fmax})")
        return 2
    if args.relax_steps < 1:
        _print_err(f"error: --relax-steps must be at least 1 (got {args.relax_steps})")
        return 2
    if args.relax_batch_size < 1:
        _print_err(f"error: --relax-batch-size must be at least 1 (got {args.relax_batch_size})")
        return 2
    if args.irmsd_rthr <= 0:
        _print_err(f"error: --irmsd-rthr must be positive (got {args.irmsd_rthr})")
        return 2
    if args.top_k is not None and args.top_k < 1:
        _print_err(f"error: --top-k must be at least 1 (got {args.top_k})")
        return 2
    if args.energy_window is not None:
        if not math.isfinite(args.energy_window) or args.energy_window < 0:
            _print_err(f"error: --energy-window must be non-negative (got {args.energy_window})")
            return 2
        if not args.relax:
            _print_err("error: --energy-window requires --relax")
            return 2
    if args.model == "loqi" and args.steps is not None and args.steps != 25:
        _print_err(
            f"error: discrete diffusion model 'loqi' requires --steps 25 (got {args.steps}); "
            "use 'loqi_flow_v1.1.0' for variable step counts."
        )
        return 2
    if args.input is not None and str(args.input) != "-" and not args.input.is_file():
        _print_err(f"error: input file not found: {args.input}")
        return 2
    if args.irmsd and importlib.util.find_spec("irmsd") is None:
        _print_err("error: --irmsd requires the `irmsd` package; install with `pip install 'loqi[postprocess]'`")
        return 1
    if args.relax:
        if args.relax_model is not None:
            if not args.relax_model.is_file():
                _print_err(f"error: AIMNet2 model not found: {args.relax_model}")
                return 2
        else:
            from loqi.postprocess import default_aimnet2_model_path

            try:
                default_aimnet2_model_path()
            except FileNotFoundError as exc:
                _print_err(f"error: {exc}")
                return 1
    if args.output is not None and str(args.output) != "-":
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _print_err(f"error: cannot create output directory {args.output.parent}: {exc}")
            return 1
    if args.output_dir is not None:
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            _print_err(f"error: cannot create --output-dir {args.output_dir}: {exc}")
            return 1
    return None


def _sample_to_sdf(args: argparse.Namespace) -> int:
    preflight_rc = _preflight_sample(args)
    if preflight_rc is not None:
        return preflight_rc

    from rdkit import Chem
    from tqdm import tqdm

    from loqi.analysis import (
        check_mol_stereochemistry,
        check_mol_topology,
        compute_energy_stats,
        load_input_records,
        safe_filename,
        write_conformers,
    )
    from loqi.api import generate_conformers, load_model
    from loqi.featurize import legacy_stereo_perception, prepare_molecule, prepare_rdkit_molecule

    inline_smiles = list(args.positional_smiles) + list(args.smiles)
    records = load_input_records(
        smiles=inline_smiles,
        input_path=args.input,
        smiles_col=args.smiles_col,
        name_col=args.name_col,
        n_confs_col=args.n_confs_col,
        delimiter=args.delimiter,
    )
    if not records:
        _print_err("error: provide at least one --smiles, positional SMILES, or an --input file")
        return 2

    # Warn on known flag interactions before running.
    if not args.quiet:
        if args.compile_model and args.cuda_graphs:
            _print_err("warning: --compile takes precedence over --cuda-graphs; CUDA Graphs will be disabled.")
        if args.model in {"loqi", "loqi_flow"} and not args.c_chirality:
            _print_err(
                f"note: legacy model {args.model!r} was trained with carbon-only chirality; "
                "consider --c-chirality for best stereo preservation."
            )
        if args.solver == "heun" and (not args.fast or args.model == "loqi"):
            _print_err("warning: --solver heun only applies to the fast engine with flow-matching models.")

    valid_mols: list[Chem.Mol] = []
    valid_smiles: list[str] = []
    valid_names: list[str] = []
    valid_nconfs: list[int] = []
    n_skipped_inputs = 0

    with legacy_stereo_perception():
        for rec in records:
            try:
                if rec.mol is not None:
                    mol_ok = prepare_rdkit_molecule(rec.mol, add_hs=args.add_hs)
                else:
                    mol_ok, _ = prepare_molecule(rec.smiles, add_hs=args.add_hs)
            except ValueError as exc:
                _print_err(f"skipping {rec.name}: {exc}")
                n_skipped_inputs += 1
                continue
            count = rec.n_confs if rec.n_confs is not None else args.n_confs
            if count < 1:
                _print_err(f"error: conformer count for {rec.name!r} must be at least 1")
                return 2
            if args.relax and any(atom.GetTotalNumHs() for atom in mol_ok.GetAtoms()):
                _print_err(f"error: --relax requires explicit hydrogens for {rec.name!r}. Remove --no-add-hs.")
                return 2
            mol_ok.SetProp("_Name", rec.name)
            valid_mols.append(mol_ok)
            valid_smiles.append(rec.smiles or rec.name)
            valid_names.append(rec.name)
            valid_nconfs.append(count)

    if not valid_mols:
        _print_err("error: no valid SMILES")
        return 1

    # Preserve 2D reference molecules for optional post-generation stereo check.
    ref_mols = [Chem.Mol(m) for m in valid_mols]
    show_progress = not args.quiet and not args.no_progress
    t0 = time.perf_counter()

    loaded = load_model(
        args.model,
        device=args.device,
        cache_dir=args.cache_dir,
        config=args.config,
        progress=show_progress,
        precision=args.precision,
        fast=args.fast,
        compile_model=args.compile_model,
        compile_mode=args.compile_mode,
        compile_dynamic=args.compile_dynamic,
        use_cuda_graphs=args.cuda_graphs,
        max_cuda_graphs=args.max_cuda_graphs,
        use_triton=args.use_triton,
    )
    model_name = loaded.name
    relax_device = args.relax_device if args.relax_device is not None else loaded.device

    n_confs_arg: int | list[int] = args.n_confs if all(c == args.n_confs for c in valid_nconfs) else valid_nconfs
    total_target_confs = sum(valid_nconfs)
    pbar = tqdm(
        total=total_target_confs,
        unit="conf",
        desc="Sampling",
        disable=not show_progress,
        file=sys.stderr,
    )

    def _on_batch(_b_idx: int, _n_batches: int, b_size: int) -> None:
        pbar.update(b_size)

    try:
        mols = generate_conformers(
            valid_mols,
            n_confs_arg,
            model=loaded,
            seed=None if args.random_seed else args.seed,
            deterministic=args.deterministic,
            steps=args.steps,
            add_hs=args.add_hs,
            batch_atoms=args.batch_atoms,
            c_chirality=args.c_chirality,
            use_stereo_bonds=args.use_stereo_bonds,
            solver=args.solver,
            on_batch=_on_batch,
        )
    finally:
        pbar.close()
    t_gen = time.perf_counter() - t0
    n_failed = sum(mol.GetIntProp("loqi_failed") if mol.HasProp("loqi_failed") else 0 for mol in mols)

    # Free LoQI GPU VRAM before running AIMNet2 relaxation.
    if args.relax:
        import torch

        loaded.clear_cuda_graphs()
        del loaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    energies_per_mol: list[list[float]] | None = None
    relax_time = 0.0
    relax_skipped = 0
    if args.relax:
        from loqi.postprocess import relax_conformers

        t_rel0 = time.perf_counter()
        mols, energies_per_mol, rstats = relax_conformers(
            mols,
            fmax=args.relax_fmax,
            max_nstep=args.relax_steps,
            batch_size=args.relax_batch_size,
            device=relax_device,
            model_path=args.relax_model,
            keep_unrelaxed_invalid=False,
            return_stats=True,
        )
        relax_time = time.perf_counter() - t_rel0
        relax_skipped = rstats.n_skipped

    do_sort = args.sort_by_energy if args.sort_by_energy is not None else bool(args.relax)

    if args.irmsd:
        from loqi.postprocess import select_unique_irmsd

        deduped: list[Chem.Mol] = []
        deduped_energies: list[list[float]] | None = [] if energies_per_mol is not None else None
        for idx, mol in enumerate(mols):
            mol_e = energies_per_mol[idx] if energies_per_mol is not None else None
            # Energy-ordered deduplication guarantees the lowest-energy conformer per cluster survives.
            pruned, keep = select_unique_irmsd(mol, rthr=args.irmsd_rthr, energies=mol_e)
            deduped.append(pruned)
            if deduped_energies is not None and mol_e is not None:
                deduped_energies.append([mol_e[k] for k in keep])
        mols = deduped
        energies_per_mol = deduped_energies

    if energies_per_mol is not None and (do_sort or args.energy_window is not None or args.top_k is not None):
        from loqi.postprocess import sort_conformers_by_energy

        new_mols: list[Chem.Mol] = []
        new_energies: list[list[float]] = []
        for mol, e_list in zip(mols, energies_per_mol, strict=True):
            sm, se, _ = sort_conformers_by_energy(
                mol,
                e_list,
                energy_window=args.energy_window,
                top_k=args.top_k,
            )
            new_mols.append(sm)
            new_energies.append(se)
        mols = new_mols
        energies_per_mol = new_energies
    elif args.top_k is not None:
        trimmed: list[Chem.Mol] = []
        for mol in mols:
            confs = list(mol.GetConformers())[: args.top_k]
            out_m = Chem.Mol(mol)
            out_m.RemoveAllConformers()
            for cid, conf in enumerate(confs):
                c = Chem.Conformer(conf)
                c.SetId(cid)
                out_m.AddConformer(c, assignId=False)
            trimmed.append(out_m)
        mols = trimmed

    do_topo = args.topology_check or args.filter_topology
    do_stereo = args.stereo_check or args.filter_stereo
    topo_per_mol: list[list[bool]] | None = [check_mol_topology(m) for m in mols] if do_topo else None
    stereo_per_mol: list[list[bool]] | None = (
        [
            check_mol_stereochemistry(m, ref, allow_enantiomer_inversion=False)[1]
            for m, ref in zip(mols, ref_mols, strict=True)
        ]
        if do_stereo
        else None
    )

    failed_qc = any(not all(flags) for flags in (topo_per_mol or [])) or any(
        not all(flags) for flags in (stereo_per_mol or [])
    )
    if args.filter_topology or args.filter_stereo:
        filt_mols: list[Chem.Mol] = []
        filt_energies: list[list[float]] | None = [] if energies_per_mol is not None else None
        filt_topo: list[list[bool]] | None = [] if topo_per_mol is not None else None
        filt_stereo: list[list[bool]] | None = [] if stereo_per_mol is not None else None
        for idx, mol in enumerate(mols):
            confs = list(mol.GetConformers())
            keep_ids = [
                i
                for i in range(len(confs))
                if (not args.filter_topology or topo_per_mol[idx][i])  # type: ignore[index]
                and (not args.filter_stereo or stereo_per_mol[idx][i])  # type: ignore[index]
            ]
            out_m = Chem.Mol(mol)
            out_m.RemoveAllConformers()
            for new_id, old_i in enumerate(keep_ids):
                c = Chem.Conformer(confs[old_i])
                c.SetId(new_id)
                out_m.AddConformer(c, assignId=False)
            filt_mols.append(out_m)
            if filt_energies is not None and energies_per_mol is not None:
                filt_energies.append([energies_per_mol[idx][i] for i in keep_ids])
            if filt_topo is not None and topo_per_mol is not None:
                filt_topo.append([topo_per_mol[idx][i] for i in keep_ids])
            if filt_stereo is not None and stereo_per_mol is not None:
                filt_stereo.append([stereo_per_mol[idx][i] for i in keep_ids])
        mols = filt_mols
        energies_per_mol = filt_energies
        topo_per_mol = filt_topo
        stereo_per_mol = filt_stereo

    # Write output file or split directory.
    if args.output_dir is not None:
        ext = ".sdf" if args.format == "auto" else f".{args.format}"
        n_written = 0
        used_stems: set[str] = set()
        next_suffix: dict[str, int] = {}
        for idx, mol in enumerate(mols):
            stem = safe_filename(valid_names[idx])
            count = next_suffix.get(stem, 0)
            file_stem = f"{stem}_{count}" if count else stem
            while file_stem in used_stems:
                count += 1
                file_stem = f"{stem}_{count}"
            used_stems.add(file_stem)
            next_suffix[stem] = count + 1
            out_file = args.output_dir / f"{file_stem}{ext}"
            n_written += write_conformers(
                [mol],
                out_file,
                fmt=args.format,
                names=[valid_names[idx]],
                smiles=[valid_smiles[idx]],
                model_name=model_name,
                energies=[energies_per_mol[idx]] if energies_per_mol is not None else None,
                topology_ok=[topo_per_mol[idx]] if topo_per_mol is not None else None,
                stereo_ok=[stereo_per_mol[idx]] if stereo_per_mol is not None else None,
            )
        dest_label = str(args.output_dir)
    else:
        n_written = write_conformers(
            mols,
            args.output,
            fmt=args.format,
            names=valid_names,
            smiles=valid_smiles,
            model_name=model_name,
            energies=energies_per_mol,
            topology_ok=topo_per_mol,
            stereo_ok=stereo_per_mol,
        )
        dest_label = str(args.output)

    total_time = time.perf_counter() - t0

    if args.summary_json is not None:
        per_mol_summary = []
        for idx, mol in enumerate(mols):
            mol_e = energies_per_mol[idx] if energies_per_mol is not None else None
            estats = compute_energy_stats(mol_e)
            entry: dict[str, Any] = {
                "name": valid_names[idx],
                "smiles": valid_smiles[idx],
                "n_confs_written": mol.GetNumConformers(),
                "n_failed": mol.GetIntProp("loqi_failed") if mol.HasProp("loqi_failed") else 0,
            }
            if estats.min_energy is not None:
                entry["min_energy_kcal_mol"] = round(estats.min_energy, 4)
                entry["max_rel_energy_kcal_mol"] = round(estats.max_rel_energy or 0.0, 4)
            if topo_per_mol is not None:
                entry["topology_pass"] = sum(topo_per_mol[idx])
                entry["topology_total"] = len(topo_per_mol[idx])
            if stereo_per_mol is not None:
                entry["stereo_pass"] = sum(stereo_per_mol[idx])
                entry["stereo_total"] = len(stereo_per_mol[idx])
            per_mol_summary.append(entry)
        summary_payload = {
            "version": __version__,
            "model": model_name,
            "n_molecules": len(mols),
            "n_skipped_inputs": n_skipped_inputs,
            "n_confs_written": n_written,
            "n_samples_failed": n_failed,
            "n_relax_skipped": relax_skipped,
            "sampling_time_s": round(t_gen, 3),
            "relax_time_s": round(relax_time, 3),
            "total_time_s": round(total_time, 3),
            "output": dest_label,
            "molecules": per_mol_summary,
        }
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    if not args.quiet:
        rate = total_target_confs / max(t_gen, 1e-6)
        extras = []
        if n_failed:
            extras.append(f"{n_failed} samples failed")
        if relax_skipped:
            extras.append(f"{relax_skipped} skipped by AIMNet2")
        if topo_per_mol is not None:
            t_tot = sum(len(x) for x in topo_per_mol)
            t_ok = sum(sum(x) for x in topo_per_mol)
            if t_tot:
                extras.append(f"topo {t_ok}/{t_tot}")
        if stereo_per_mol is not None:
            s_tot = sum(len(x) for x in stereo_per_mol)
            s_ok = sum(sum(x) for x in stereo_per_mol)
            if s_tot:
                extras.append(f"stereo {s_ok}/{s_tot}")
        extra_str = f" ({', '.join(extras)})" if extras else ""
        _print_err(
            f"wrote {n_written} conformers for {len(mols)} molecules to {dest_label}{extra_str} "
            f"[{total_time:.2f}s, {rate:.1f} conf/s]"
        )

    if args.strict and (n_skipped_inputs > 0 or n_failed > 0 or relax_skipped > 0 or failed_qc):
        return 1
    return 0


def _cmd_relax(args: argparse.Namespace) -> int:
    if args.fmax <= 0 or args.steps < 1 or args.batch_size < 1:
        _print_err("error: --fmax must be > 0, --steps >= 1, and --batch-size >= 1")
        return 2
    if args.energy_window is not None and (not math.isfinite(args.energy_window) or args.energy_window < 0):
        _print_err("error: --energy-window must be finite and non-negative")
        return 2
    if args.irmsd and importlib.util.find_spec("irmsd") is None:
        _print_err("error: --irmsd requires `irmsd`; install with `pip install 'loqi[postprocess]'`")
        return 1

    from loqi.analysis import write_conformers
    from loqi.postprocess import relax_conformers, select_unique_irmsd, sort_conformers_by_energy

    mols, names = _group_sdf_records(args.input)
    if not mols:
        _print_err(f"error: no 3D conformers found in {args.input}")
        return 1

    t0 = time.perf_counter()
    mols, energies, stats = relax_conformers(
        mols,
        fmax=args.fmax,
        max_nstep=args.steps,
        batch_size=args.batch_size,
        device=args.device,
        model_path=args.model_path,
        keep_unrelaxed_invalid=args.keep_invalid,
        return_stats=True,
    )

    if args.irmsd:
        new_mols, new_e = [], []
        for mol, e_list in zip(mols, energies, strict=True):
            pruned, keep = select_unique_irmsd(mol, rthr=args.irmsd_rthr, energies=e_list)
            new_mols.append(pruned)
            new_e.append([e_list[k] for k in keep])
        mols, energies = new_mols, new_e

    if args.sort_by_energy or args.energy_window is not None or args.top_k is not None:
        new_mols, new_e = [], []
        for mol, e_list in zip(mols, energies, strict=True):
            sm, se, _ = sort_conformers_by_energy(
                mol, e_list, energy_window=args.energy_window, top_k=args.top_k
            )
            new_mols.append(sm)
            new_e.append(se)
        mols, energies = new_mols, new_e

    n_written = write_conformers(mols, args.output, fmt=args.format, names=names, energies=energies)
    if not args.quiet:
        elapsed = time.perf_counter() - t0
        _print_err(
            f"relaxed {stats.n_relaxed}/{stats.n_input} conformers and wrote {n_written} records "
            f"to {args.output} [{elapsed:.2f}s]"
        )
    return 0


def _cmd_dedup(args: argparse.Namespace) -> int:
    if args.rthr <= 0:
        _print_err("error: --rthr must be positive")
        return 2
    if importlib.util.find_spec("irmsd") is None:
        _print_err("error: `irmsd` is required; install with `pip install 'loqi[postprocess]'`")
        return 1

    from loqi.analysis import write_conformers
    from loqi.postprocess import select_unique_irmsd

    mols, names = _group_sdf_records(args.input)
    if not mols:
        _print_err(f"error: no 3D conformers found in {args.input}")
        return 1

    deduped = []
    deduped_energies: list[list[float]] = []
    n_in = sum(m.GetNumConformers() for m in mols)

    for mol in mols:
        ranking = _conformer_energies(mol, args.energy_prop)
        if args.energy_prop != "Energy_kcal_mol" and not any(map(math.isfinite, ranking)):
            raise ValueError(f"No finite energies for --energy-prop {args.energy_prop!r} in {mol.GetProp('_Name')!r}.")
        pruned, _ = select_unique_irmsd(mol, rthr=args.rthr, energies=ranking)
        deduped.append(pruned)
        # A custom ranking property may have different units. Keep its original
        # tag and only use the documented kcal/mol property for relative energies.
        deduped_energies.append(_conformer_energies(pruned, "Energy_kcal_mol"))

    n_written = write_conformers(
        deduped,
        args.output,
        fmt=args.format,
        names=names,
        energies=deduped_energies,
    )
    if not args.quiet:
        _print_err(f"pruned {n_in} -> {n_written} unique conformers (rthr={args.rthr} A) to {args.output}")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from rdkit import Chem

    from loqi.analysis import check_mol_stereochemistry, check_mol_topology
    from loqi.featurize import legacy_stereo_perception

    mols, names = _group_sdf_records(args.input)
    if not mols:
        _print_err(f"error: no 3D conformers found in {args.input}")
        return 1

    ref_override = None
    if args.ref_smiles is not None:
        with legacy_stereo_perception():
            ref_override = Chem.MolFromSmiles(args.ref_smiles)
            if ref_override is None:
                _print_err(f"error: invalid --ref-smiles {args.ref_smiles!r}")
                return 2

    rows: list[dict[str, Any]] = []
    for mol, name in zip(mols, names, strict=True):
        topo = check_mol_topology(mol)
        ref = ref_override
        if ref is None:
            first = mol.GetConformer()
            cand = first.GetProp("loqi_smiles") if first.HasProp("loqi_smiles") else name
            with legacy_stereo_perception():
                ref = Chem.MolFromSmiles(cand) if cand else None
        has_stereo, stereo, _ = check_mol_stereochemistry(
            mol,
            ref,
            allow_enantiomer_inversion=args.allow_enantiomer,
        )
        rows.append(
            {
                "name": name,
                "n_confs": mol.GetNumConformers(),
                "topology_pass": sum(topo),
                "has_stereo": has_stereo,
                "stereo_pass": sum(stereo),
            }
        )

    tot_confs = sum(r["n_confs"] for r in rows)
    tot_topo = sum(r["topology_pass"] for r in rows)
    stereo_rows = [r for r in rows if r["has_stereo"]]
    tot_stereo_confs = sum(r["n_confs"] for r in stereo_rows)
    tot_stereo_pass = sum(r["stereo_pass"] for r in stereo_rows)

    summary = {
        "file": str(args.input),
        "n_molecules": len(rows),
        "n_conformers": tot_confs,
        "topology_rate": (tot_topo / tot_confs) if tot_confs else 0.0,
        "stereo_rate": (tot_stereo_pass / tot_stereo_confs) if tot_stereo_confs else None,
        "molecules": rows,
    }
    if args.as_json:
        print(json.dumps(summary, indent=2))
        return 0

    console = _rich_console()
    if console is not None:
        from rich.table import Table

        table = Table(title=f"LoQI Structure Check: {args.input.name}")
        table.add_column("Molecule", overflow="fold")
        table.add_column("Confs", justify="right")
        table.add_column("Topology", justify="right")
        table.add_column("Stereo", justify="right")
        for r in rows:
            topo_s = f"{r['topology_pass']}/{r['n_confs']}"
            stereo_s = f"{r['stereo_pass']}/{r['n_confs']}" if r["has_stereo"] else "—"
            table.add_row(r["name"], str(r["n_confs"]), topo_s, stereo_s)
        console.print(table)
    else:
        for r in rows:
            stereo_s = f"{r['stereo_pass']}/{r['n_confs']}" if r["has_stereo"] else "n/a"
            print(f"{r['name']}\tconfs={r['n_confs']}\ttopo={r['topology_pass']}/{r['n_confs']}\tstereo={stereo_s}")

    topo_pct = 100.0 * summary["topology_rate"]
    stereo_msg = (
        f", stereo={100.0 * summary['stereo_rate']:.1f}% ({tot_stereo_pass}/{tot_stereo_confs})"
        if summary["stereo_rate"] is not None
        else ""
    )
    print(
        f"Summary: {len(rows)} molecules, {tot_confs} conformers, "
        f"topology={topo_pct:.1f}% ({tot_topo}/{tot_confs}){stereo_msg}"
    )
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir is not None else default_cache_dir()
    rows = []
    for name, entry in MODELS.items():
        path = cache_dir / f"{name}.ckpt"
        cached = path.is_file()
        size_mb = round(path.stat().st_size / (1024 * 1024), 1) if cached else None
        status = "cached" if cached else "not downloaded"
        if cached and args.verify:
            status = "verified" if sha256sum(path) == entry.sha256 else "CORRUPT"
        meta = _MODEL_METADATA.get(name, {})
        rows.append(
            {
                "name": name,
                "default": name == DEFAULT_MODEL,
                "family": meta.get("family", "custom"),
                "config": entry.config,
                "steps": meta.get("default_steps", "25"),
                "chirality": meta.get("chirality", ""),
                "status": status,
                "size_mb": size_mb,
                "path": str(path),
            }
        )

    if args.as_json:
        print(json.dumps({"cache_dir": str(cache_dir), "models": rows}, indent=2))
        return 0

    console = _rich_console()
    if console is not None:
        from rich.table import Table

        table = Table(title=f"Registered LoQI Models (cache: {cache_dir})")
        table.add_column("Model", style="bold", no_wrap=True)
        table.add_column("Family")
        table.add_column("Steps")
        table.add_column("Chirality")
        table.add_column("Status", no_wrap=True)
        for r in rows:
            label = f"{r['name']} *" if r["default"] else r["name"]
            st = r["status"]
            if r["size_mb"] is not None:
                st = f"{st} ({r['size_mb']} MB)"
            table.add_row(label, r["family"], r["steps"], r["chirality"], st)
        console.print(table)
    else:
        for r in rows:
            star = " [default]" if r["default"] else ""
            print(f"{r['name']}{star}\t{r['family']}\t{r['config']}\t{r['status']}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    import rdkit
    import torch

    cache_dir = Path(args.cache_dir).expanduser() if args.cache_dir is not None else default_cache_dir()
    cuda_ok = torch.cuda.is_available()
    gpus = []
    bf16_ok = False
    if cuda_ok:
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(f"{i}: {props.name} ({props.total_memory / (1024**3):.1f} GB, sm_{props.major}{props.minor})")

    try:
        from loqi.postprocess import default_aimnet2_model_path

        aimnet_path = str(default_aimnet2_model_path())
    except Exception:
        aimnet_path = None

    def _has(mod: str) -> bool:
        return importlib.util.find_spec(mod) is not None

    cached_models = [name for name in MODELS if (cache_dir / f"{name}.ckpt").is_file()]
    data = {
        "loqi_version": __version__,
        "default_model": DEFAULT_MODEL,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": cuda_ok,
        "bf16_supported": bf16_ok,
        "gpus": gpus,
        "rdkit": rdkit.__version__,
        "triton_available": _has("triton"),
        "aimnet2_bundled": aimnet_path is not None,
        "aimnet2_path": aimnet_path,
        "irmsd_available": _has("irmsd"),
        "rich_available": _has("rich"),
        "textual_available": _has("textual"),
        "streamlit_available": _has("streamlit"),
        "cache_dir": str(cache_dir),
        "cached_models": cached_models,
    }

    if args.as_json:
        print(json.dumps(data, indent=2))
        return 0

    console = _rich_console()
    if console is not None:
        from rich.table import Table

        table = Table(title="LoQI Environment & Diagnostics")
        table.add_column("Component", style="bold cyan")
        table.add_column("Status / Value")
        table.add_row("LoQI", f"{data['loqi_version']} (default model: {DEFAULT_MODEL})")
        table.add_row("Python / PyTorch", f"{data['python']} / {data['torch']}")
        table.add_row("CUDA / BF16 / Triton", f"{cuda_ok} / {bf16_ok} / {data['triton_available']}")
        table.add_row("GPUs", "\n".join(gpus) if gpus else "none (CPU mode)")
        table.add_row("RDKit", str(data["rdkit"]))
        table.add_row("AIMNet2 bundled", "yes" if aimnet_path else "missing")
        table.add_row(
            "Optional extras",
            f"irmsd={data['irmsd_available']}, rich={data['rich_available']}, "
            f"textual={data['textual_available']}, streamlit={data['streamlit_available']}",
        )
        table.add_row("Cache dir", str(cache_dir))
        table.add_row("Cached models", ", ".join(cached_models) if cached_models else "none")
        console.print(table)
    else:
        for k, v in data.items():
            print(f"{k}: {v}")
    return 0


def _download_checkpoint(args: argparse.Namespace) -> int:
    targets = list(MODELS) if args.download_all else [args.model]
    for name in targets:
        if name not in MODELS:
            _print_err(f"error: unknown model {name!r}; choose from {', '.join(MODELS)}")
            return 2

    show_progress = not args.quiet and not args.no_progress
    for name in targets:
        print(checkpoint_path(name, cache_dir=args.cache_dir, progress=show_progress, force=args.force))
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    from loqi.tui import run_tui

    return run_tui(
        initial_smiles=args.smiles,
        input_path=args.input,
        model=args.model,
        device=args.device,
        classic=args.classic,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    verbose = bool(getattr(args, "verbose", False))
    try:
        if args.command == "sample":
            return _sample_to_sdf(args)
        if args.command == "download":
            return _download_checkpoint(args)
        if args.command == "relax":
            return _cmd_relax(args)
        if args.command == "dedup":
            return _cmd_dedup(args)
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "models":
            return _cmd_models(args)
        if args.command in {"info", "doctor"}:
            return _cmd_info(args)
        if args.command == "tui":
            return _cmd_tui(args)
        return 2
    except KeyboardInterrupt:
        _print_err("interrupted")
        return 130
    except (FileNotFoundError, ValueError, ImportError, RuntimeError, OSError) as exc:
        if verbose:
            traceback.print_exc()
        else:
            _print_err(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
