"""Interactive Terminal UI (TUI) for LoQI conformer generation and inspection.

Uses Textual for a full-screen keyboard+mouse TUI when ``loqi[tui]`` is installed,
and automatically falls back to a built-in Rich interactive terminal workbench so
``loqi tui`` works out of the box in any SSH/terminal environment.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shlex
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from rdkit import Chem

from loqi import __version__
from loqi.analysis import (
    EnergyStats,
    InputRecord,
    check_mol_stereochemistry,
    check_mol_topology,
    compute_energy_stats,
    load_input_records,
    render_ascii_conformer,
    summarize_smiles,
    write_conformers,
)
from loqi.api import LoadedModel, generate_conformers, load_model
from loqi.featurize import legacy_stereo_perception, prepare_molecule, prepare_rdkit_molecule
from loqi.postprocess import RelaxationStats, relax_conformers, select_unique_irmsd, sort_conformers_by_energy
from loqi.registry import DEFAULT_MODEL, MODELS, default_cache_dir

DEFAULT_TUI_SMILES = "O=C1CCC(=O)N1[C@H]2CCC(=O)NC2=O"  # Thalidomide

__all__ = [
    "DEFAULT_TUI_SMILES",
    "MoleculeResult",
    "TuiConfig",
    "TuiRunResult",
    "execute_pipeline",
    "run_rich_tui",
    "run_tui",
]


@dataclass
class TuiConfig:
    """Interactive session configuration and matching CLI arguments."""

    smiles_list: list[str] = field(default_factory=lambda: [DEFAULT_TUI_SMILES])
    names: list[str] = field(default_factory=list)
    model: str = DEFAULT_MODEL
    device: str = "auto"
    n_confs: int = 10
    steps: int = 25
    solver: str = "euler"
    precision: str = "auto"
    fast: bool = True
    compile_model: bool = False
    use_cuda_graphs: bool = False
    c_chirality: bool = False
    add_hs: bool = True
    seed: int = 42
    batch_atoms: int | None = None
    relax: bool = False
    relax_fmax: float = 0.05
    relax_steps: int = 250
    relax_batch_size: int = 64
    irmsd: bool = False
    irmsd_rthr: float = 0.125
    sort_by_energy: bool = True
    input_file: str | None = None
    file_records: list[InputRecord] = field(default_factory=list)
    file_warnings: list[str] = field(default_factory=list)

    def load_file(self, path: Path) -> None:
        parsed = load_input_records(input_path=path)
        warnings = [f"Skipped row {r.source_row} ({r.name!r}): {r.error}" for r in parsed if r.error]
        records = [r for r in parsed if not r.error]
        if not records:
            raise ValueError("\n".join(warnings) or "No input molecules in file.")
        self.file_warnings = warnings
        self.input_file = str(path)
        self.file_records = records
        self.smiles_list = [r.smiles for r in records]
        self.names = [r.name for r in records]

    def set_smiles(self, items: list[str]) -> None:
        if items != self.smiles_list:
            self.input_file = None
            self.file_records = []
            self.file_warnings = []
            self.smiles_list = items
            self.names = list(items)
        if not items:
            raise ValueError("Enter at least one SMILES.")

    def to_cli_command(self, output: str = "conformers.sdf") -> str:
        """Format the exact equivalent ``loqi sample ...`` CLI invocation."""
        parts = ["loqi", "sample", "--topology-check", "--stereo-check"]
        if self.input_file:
            parts.extend(["--input", shlex.quote(self.input_file)])
        else:
            for smi in self.smiles_list:
                parts.extend(["--smiles", shlex.quote(smi)])
        parts.extend(["--output", shlex.quote(output)])
        if self.model != DEFAULT_MODEL:
            parts.extend(["--model", shlex.quote(self.model)])
        if self.device != "auto":
            parts.extend(["--device", shlex.quote(self.device)])
        if self.n_confs != 10:
            parts.extend(["--n-confs", str(self.n_confs)])
        if self.steps != 25 and self.model != "loqi":
            parts.extend(["--steps", str(self.steps)])
        if self.solver != "euler" and self.fast and self.model != "loqi":
            parts.extend(["--solver", self.solver])
        if self.precision != "auto":
            parts.extend(["--precision", self.precision])
        if not self.fast:
            parts.append("--no-fast")
        if self.compile_model:
            parts.append("--compile")
        if self.use_cuda_graphs:
            parts.append("--cuda-graphs")
        if self.c_chirality:
            parts.append("--c-chirality")
        if not self.add_hs:
            parts.append("--no-add-hs")
        if self.seed != 42:
            parts.extend(["--seed", str(self.seed)])
        if self.batch_atoms is not None:
            parts.extend(["--batch-atoms", str(self.batch_atoms)])
        if self.relax:
            parts.extend(["--relax", "--keep-invalid"])
            if self.relax_fmax != 0.05:
                parts.extend(["--relax-fmax", str(self.relax_fmax)])
            if self.relax_steps != 250:
                parts.extend(["--relax-steps", str(self.relax_steps)])
            if self.relax_batch_size != 64:
                parts.extend(["--relax-batch-size", str(self.relax_batch_size)])
            if not self.sort_by_energy:
                parts.append("--no-sort-by-energy")
        if self.irmsd:
            parts.append("--irmsd")
            if self.irmsd_rthr != 0.125:
                parts.extend(["--irmsd-rthr", str(self.irmsd_rthr)])
        return " ".join(parts)


@dataclass
class MoleculeResult:
    """Generated conformers and per-conformer QC metrics for one molecule."""

    name: str
    smiles: str
    mol: Chem.Mol
    energies: list[float] | None
    energy_stats: EnergyStats
    topology_ok: list[bool]
    has_stereo: bool
    stereo_ok: list[bool]
    n_failed: int
    reference_smiles: str | None = None


@dataclass
class TuiRunResult:
    """Complete result of a TUI generation + optional postprocessing run."""

    model_name: str
    device: str
    molecules: list[MoleculeResult]
    gen_time_s: float
    relax_time_s: float
    total_time_s: float
    relax_stats: RelaxationStats | None
    warnings: list[str] = field(default_factory=list)
    n_generated: int | None = None
    solver: str = ""
    input_file: str | None = None

    @property
    def total_conformers(self) -> int:
        return sum(m.mol.GetNumConformers() for m in self.molecules)

    @property
    def throughput_conf_per_s(self) -> float:
        count = self.n_generated if self.n_generated is not None else self.total_conformers
        return count / max(self.gen_time_s, 1e-6)


def execute_pipeline(
    cfg: TuiConfig,
    *,
    model_cache: dict[tuple[Any, ...], LoadedModel] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> TuiRunResult:
    """Run generation -> optional AIMNet2 relax -> optional iRMSD -> topology & stereo analysis."""
    warn_list = list(cfg.file_warnings)
    status = on_status or (lambda _msg: None)

    if not 0 <= cfg.seed < 2**32:
        raise ValueError("Seed must be between 0 and 2**32 - 1.")
    if min(cfg.n_confs, cfg.steps, cfg.relax_steps, cfg.relax_batch_size) < 1 or (
        cfg.batch_atoms is not None and cfg.batch_atoms < 1
    ):
        raise ValueError("Conformer counts, steps and batch sizes must be positive.")
    if not all(math.isfinite(v) and v > 0 for v in (cfg.relax_fmax, cfg.irmsd_rthr)):
        raise ValueError("Force and iRMSD thresholds must be finite and positive.")
    if cfg.irmsd and importlib.util.find_spec("irmsd") is None:
        raise ImportError("irmsd is required for deduplication; install with `pip install 'loqi[postprocess]'`.")

    valid_mols: list[Chem.Mol] = []
    valid_smiles: list[tuple[str, str]] = []
    valid_names: list[str] = []
    counts: list[int] = []
    with legacy_stereo_perception():
        for idx, smi in enumerate(cfg.smiles_list):
            name = cfg.names[idx] if idx < len(cfg.names) else smi
            record = cfg.file_records[idx] if cfg.file_records else None
            try:
                if record is not None and record.mol is not None:
                    m = prepare_rdkit_molecule(record.mol, add_hs=cfg.add_hs)
                    reference = smi or Chem.MolToSmiles(m)
                else:
                    m, reference = prepare_molecule(smi, add_hs=cfg.add_hs)
            except ValueError as exc:
                row = record.source_row if record else idx + 1
                warn_list.append(f"Skipped row {row} ({name!r}): {exc}")
                continue
            m.SetProp("_Name", name)
            valid_mols.append(m)
            valid_smiles.append((smi, reference))
            valid_names.append(name)
            count = record.n_confs if record is not None and record.n_confs is not None else cfg.n_confs
            if count < 1:
                raise ValueError(f"Conformer count for {name!r} must be at least 1.")
            if cfg.relax and any(atom.GetTotalNumHs() for atom in m.GetAtoms()):
                raise ValueError(f"Relaxation requires explicit hydrogens for {name!r}.")
            counts.append(count)

    if not valid_mols:
        raise ValueError("\n".join(["No valid SMILES to sample.", *warn_list]))

    ref_mols = [Chem.Mol(m) for m in valid_mols]
    dev_arg = None if cfg.device == "auto" else cfg.device

    cache_key = (cfg.model, cfg.device)
    loaded = model_cache.get(cache_key) if model_cache is not None else None
    if loaded is None:
        status(f"Loading model {cfg.model} ({cfg.device})...")
        loaded = load_model(cfg.model, device=dev_arg, progress=False)
        if model_cache is not None:
            model_cache[cache_key] = loaded

    t0 = time.perf_counter()
    status(f"Sampling {sum(counts)} conformers for {len(valid_mols)} molecule(s)...")

    def _on_batch(b_idx: int, total_b: int, _b_size: int) -> None:
        status(f"Sampling batch {b_idx}/{total_b}...")

    effective_steps = loaded.default_steps if not loaded.is_flow_model else cfg.steps
    if not loaded.is_flow_model and cfg.steps != loaded.default_steps:
        warn_list.append(
            f"Diffusion model '{loaded.name}' uses fixed steps={loaded.default_steps} (overrode {cfg.steps})."
        )

    mols = generate_conformers(
        valid_mols,
        counts,
        model=loaded,
        precision=cfg.precision,
        fast=cfg.fast,
        compile_model=cfg.compile_model,
        use_cuda_graphs=cfg.use_cuda_graphs,
        seed=cfg.seed,
        steps=effective_steps,
        add_hs=cfg.add_hs,
        batch_atoms=cfg.batch_atoms,
        c_chirality=cfg.c_chirality,
        solver=cfg.solver,
        on_batch=_on_batch,
    )
    gen_time = time.perf_counter() - t0
    n_generated = sum(m.GetNumConformers() for m in mols)
    solver = mols[0].GetProp("loqi_solver") if mols[0].HasProp("loqi_solver") else cfg.solver
    failed_counts = [m.GetIntProp("loqi_failed") if m.HasProp("loqi_failed") else 0 for m in mols]
    for name, failed in zip(valid_names, failed_counts, strict=True):
        if failed:
            warn_list.append(f"{name}: discarded {failed} nonfinite samples.")

    energies_per_mol: list[list[float]] | None = None
    relax_stats: RelaxationStats | None = None
    relax_time = 0.0
    if cfg.relax:
        status(f"Relaxing with AIMNet2 (fmax={cfg.relax_fmax}, max_steps={cfg.relax_steps})...")
        t_rel = time.perf_counter()
        mols, energies_per_mol, relax_stats = relax_conformers(
            mols,
            fmax=cfg.relax_fmax,
            max_nstep=cfg.relax_steps,
            batch_size=cfg.relax_batch_size,
            device=loaded.device,
            keep_unrelaxed_invalid=True,
            return_stats=True,
        )
        relax_time = time.perf_counter() - t_rel
        if relax_stats.n_skipped > 0:
            warn_list.append(
                f"AIMNet2 skipped {relax_stats.n_skipped} conformer(s) (e.g., disconnected fragments); kept unrelaxed."
            )
        if relax_stats.n_failed:
            warn_list.append(f"AIMNet2 failed for {relax_stats.n_failed} conformer(s). Kept their input coordinates.")
        if relax_stats.n_capped:
            warn_list.append(f"{relax_stats.n_capped} conformer(s) reached the step limit without convergence.")

    if cfg.irmsd:
        status(f"Deduplicating conformers with iRMSD (rthr={cfg.irmsd_rthr} A)...")
        deduped: list[Chem.Mol] = []
        deduped_e: list[list[float]] | None = [] if energies_per_mol is not None else None
        for idx, mol in enumerate(mols):
            mol_e = energies_per_mol[idx] if energies_per_mol is not None else None
            pruned, keep = select_unique_irmsd(mol, rthr=cfg.irmsd_rthr, energies=mol_e)
            deduped.append(pruned)
            if deduped_e is not None and mol_e is not None:
                deduped_e.append([mol_e[k] for k in keep])
        mols = deduped
        energies_per_mol = deduped_e

    if energies_per_mol is not None and cfg.sort_by_energy:
        sorted_mols: list[Chem.Mol] = []
        sorted_e: list[list[float]] = []
        for mol, mol_e in zip(mols, energies_per_mol, strict=True):
            sm, se, _ = sort_conformers_by_energy(mol, mol_e)
            sorted_mols.append(sm)
            sorted_e.append(se)
        mols = sorted_mols
        energies_per_mol = sorted_e

    status("Checking bonded distances and strict stereochemistry...")
    mol_results: list[MoleculeResult] = []
    for idx, (mol, ref, name, (smi, reference), n_fail) in enumerate(
        zip(mols, ref_mols, valid_names, valid_smiles, failed_counts, strict=True)
    ):
        topo_ok = check_mol_topology(mol)
        has_stereo, stereo_ok, _ = check_mol_stereochemistry(mol, ref, allow_enantiomer_inversion=False)
        mol_e = energies_per_mol[idx] if energies_per_mol is not None else None
        estats = compute_energy_stats(mol_e, topology_ok=topo_ok, stereo_ok=stereo_ok)
        mol_results.append(
            MoleculeResult(
                name=name,
                smiles=smi,
                reference_smiles=reference,
                mol=mol,
                energies=mol_e,
                energy_stats=estats,
                topology_ok=topo_ok,
                has_stereo=has_stereo,
                stereo_ok=stereo_ok,
                n_failed=n_fail,
            )
        )

    total_time = time.perf_counter() - t0
    status("Done.")
    return TuiRunResult(
        model_name=loaded.name,
        device=str(loaded.device),
        molecules=mol_results,
        gen_time_s=gen_time,
        relax_time_s=relax_time,
        total_time_s=total_time,
        relax_stats=relax_stats,
        warnings=warn_list,
        n_generated=n_generated,
        solver=solver,
        input_file=cfg.input_file,
    )


def _export_result(result: TuiRunResult, output_path: Path) -> int:
    if result.input_file and output_path.exists() and output_path.samefile(result.input_file):
        raise ValueError("Export path would overwrite the input file.")
    mols = [m.mol for m in result.molecules]
    names = [m.name for m in result.molecules]
    smiles = [m.reference_smiles or m.smiles for m in result.molecules]
    energies = [m.energies for m in result.molecules] if any(m.energies is not None for m in result.molecules) else None
    norm_e = (
        [
            e if e is not None else [float("nan")] * m.mol.GetNumConformers()
            for m, e in zip(result.molecules, energies, strict=True)
        ]
        if energies is not None
        else None
    )
    topo = [m.topology_ok for m in result.molecules]
    stereo = [m.stereo_ok if m.has_stereo else [None] * len(m.stereo_ok) for m in result.molecules]
    if output_path.suffix.lower() == ".json":
        payload = {
            "model": result.model_name,
            "device": result.device,
            "solver": result.solver,
            "n_confs_generated": result.n_generated,
            "warnings": result.warnings,
            "gen_time_s": round(result.gen_time_s, 3),
            "relax_time_s": round(result.relax_time_s, 3),
            "total_time_s": round(result.total_time_s, 3),
            "molecules": [
                {
                    "name": m.name,
                    "smiles": m.smiles,
                    "reference_smiles": m.reference_smiles or m.smiles,
                    "n_confs": m.mol.GetNumConformers(),
                    "n_failed": m.n_failed,
                    "min_energy_kcal_mol": m.energy_stats.min_energy,
                    "topology_pass": sum(m.topology_ok),
                    "stereo_pass": sum(m.stereo_ok) if m.has_stereo else None,
                }
                for m in result.molecules
            ],
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return len(result.molecules)
    return write_conformers(
        mols,
        output_path,
        names=names,
        smiles=smiles,
        model_name=result.model_name,
        energies=norm_e,
        topology_ok=topo,
        stereo_ok=stereo,
    )


def _build_initial_config(
    *,
    initial_smiles: str | None = None,
    input_path: Path | None = None,
    model: str = DEFAULT_MODEL,
    device: str | None = None,
) -> TuiConfig:
    cfg = TuiConfig(model=model, device=device or "auto")
    if input_path is not None:
        cfg.load_file(input_path.expanduser())
    elif initial_smiles is not None:
        cfg.set_smiles(initial_smiles.split())
    return cfg


def _render_rich_dashboard(
    console: Any,
    cfg: TuiConfig,
    result: TuiRunResult | None,
    active_mol_idx: int,
    active_conf_idx: int,
) -> None:
    from rich.columns import Columns
    from rich.markup import escape
    from rich.panel import Panel
    from rich.table import Table

    first_smi = cfg.smiles_list[0] if cfg.smiles_list else ""
    mol_info = summarize_smiles(first_smi, add_hs=cfg.add_hs)
    if len(cfg.smiles_list) == 1:
        if mol_info.valid:
            smi_line = (
                f"[bold green]✓[/] {escape(first_smi)}\n"
                f"Formula: [bold]{mol_info.formula}[/] | Heavy: {mol_info.n_heavy} | "
                f"Total (+H): {mol_info.n_atoms_with_h} | Charge: {mol_info.formal_charge:+d} | "
                f"R/S: {mol_info.n_rs_specified} | E/Z: {mol_info.n_ez_specified} | "
                f"RotBonds: {mol_info.n_rotatable_bonds}"
            )
        else:
            smi_line = f"[bold red]✗[/] {escape(first_smi)} — {escape(str(mol_info.error))}"
    else:
        smi_line = f"[bold cyan]{len(cfg.smiles_list)} molecules loaded[/] (first: {escape(first_smi)})"

    cfg_line = (
        f"Model: [bold]{cfg.model}[/] | Device: [bold]{cfg.device}[/] | Confs: [bold]{cfg.n_confs}[/] | "
        f"Steps: [bold]{cfg.steps}[/] | Solver: [bold]{cfg.solver}[/] | Prec: [bold]{cfg.precision}[/]\n"
        f"Engine: {'fast' if cfg.fast else 'legacy'} | Compile: {cfg.compile_model} | "
        f"CUDA-Graphs: {cfg.use_cuda_graphs} | C-Chirality: {cfg.c_chirality} | Seed: {cfg.seed}\n"
        f"Postprocess: relax={cfg.relax} (fmax={cfg.relax_fmax}, steps={cfg.relax_steps}) | "
        f"irmsd={cfg.irmsd} (rthr={cfg.irmsd_rthr} A)"
    )
    console.print(
        Panel(
            f"{smi_line}\n\n{cfg_line}",
            title=f"[bold cyan]LoQI v{__version__} Interactive Workbench[/]",
            border_style="cyan",
        )
    )

    if result is None or not result.molecules:
        return

    m_idx = max(0, min(active_mol_idx, len(result.molecules) - 1))
    mr = result.molecules[m_idx]
    n_confs = mr.mol.GetNumConformers()
    c_idx = max(0, min(active_conf_idx, max(n_confs - 1, 0)))

    table = Table(title=f"Molecule {m_idx + 1}/{len(result.molecules)}: {escape(mr.name)} ({n_confs} confs)")
    table.add_column("#", justify="right", style="bold")
    table.add_column("Energy (kcal/mol)", justify="right")
    table.add_column("ΔE (kcal/mol)", justify="right")
    table.add_column("Bonds", justify="center")
    table.add_column("Stereo", justify="center")

    for i in range(n_confs):
        marker = ">" if i == c_idx else " "
        e_str = (
            f"{mr.energies[i]:.3f}"
            if mr.energies is not None and i < len(mr.energies) and math.isfinite(mr.energies[i])
            else "—"
        )
        rel_str = (
            f"{mr.energy_stats.relative_energies[i]:.3f}"
            if i < len(mr.energy_stats.relative_energies) and math.isfinite(mr.energy_stats.relative_energies[i])
            else "—"
        )
        t_str = "[green]✓[/]" if (i < len(mr.topology_ok) and mr.topology_ok[i]) else "[red]✗[/]"
        if not mr.has_stereo:
            s_str = "—"
        else:
            s_str = "[green]✓[/]" if (i < len(mr.stereo_ok) and mr.stereo_ok[i]) else "[red]✗[/]"
        table.add_row(f"{marker}{i + 1}", e_str, rel_str, t_str, s_str)

    ascii_view = render_ascii_conformer(mr.mol, conf_id=c_idx) if n_confs > 0 else "(no conformers)"
    preview_panel = Panel(ascii_view, title=f"3D PCA View (Conf #{c_idx + 1})", border_style="green")
    console.print(Columns([table, preview_panel]))

    topo_pct = 100.0 * sum(mr.topology_ok) / max(len(mr.topology_ok), 1)
    stereo_part = f" | Stereo: {100.0 * sum(mr.stereo_ok) / max(len(mr.stereo_ok), 1):.1f}%" if mr.has_stereo else ""
    console.print(
        f"[dim]Run: {result.total_conformers} confs in {result.total_time_s:.2f}s "
        f"(gen {result.gen_time_s:.2f}s, {result.throughput_conf_per_s:.1f} conf/s"
        + (f", relax {result.relax_time_s:.2f}s" if result.relax_time_s > 0 else "")
        + f") | Solver: {result.solver} | Bond lengths: {topo_pct:.1f}%{stereo_part}[/]"
    )
    for w in result.warnings:
        console.print(f"[yellow]warning:[/] {escape(w)}")


def _edit_config_interactive(cfg: TuiConfig, ask: Callable[[str], str], emit: Callable[[str], None]) -> None:
    emit(
        "Configurable keys: model, device, n_confs, steps, solver, precision, fast, compile, "
        "cuda_graphs, c_chirality, seed, batch_atoms, relax, relax_fmax, relax_steps, irmsd, irmsd_rthr"
    )
    emit("Enter key=value pairs separated by spaces (e.g. 'solver=heun steps=8 relax=true'), or blank to cancel:")
    raw = ask("config> ").strip()
    if not raw:
        return
    bool_true = {"1", "true", "yes", "on", "y"}
    bool_false = {"0", "false", "no", "off", "n"}

    def _parse_bool(val: str) -> bool:
        lv = val.lower()
        if lv in bool_true:
            return True
        if lv in bool_false:
            return False
        raise ValueError(f"Expected boolean (true/false), got {val!r}")

    def _positive_int(value: str) -> int:
        parsed = int(value)
        if parsed < 1:
            raise ValueError("Expected a positive integer.")
        return parsed

    for token in shlex.split(raw):
        if "=" not in token:
            emit(f"Ignored {token!r} (expected key=value).")
            continue
        key, val = token.split("=", 1)
        key = key.strip().lower().replace("-", "_")
        val = val.strip()
        try:
            if key == "model":
                cfg.model = val
            elif key == "device":
                cfg.device = val
            elif key in {"n_confs", "confs"}:
                cfg.n_confs = _positive_int(val)
            elif key == "steps":
                cfg.steps = _positive_int(val)
            elif key == "solver":
                if val not in {"euler", "heun"}:
                    raise ValueError("solver must be 'euler' or 'heun'")
                cfg.solver = val
            elif key == "precision":
                if val not in {"auto", "bf16", "fp32"}:
                    raise ValueError("precision must be 'auto', 'bf16', or 'fp32'")
                cfg.precision = val
            elif key == "fast":
                cfg.fast = _parse_bool(val)
            elif key in {"compile", "compile_model"}:
                cfg.compile_model = _parse_bool(val)
            elif key in {"cuda_graphs", "use_cuda_graphs"}:
                cfg.use_cuda_graphs = _parse_bool(val)
            elif key == "c_chirality":
                cfg.c_chirality = _parse_bool(val)
            elif key == "seed":
                cfg.seed = int(val)
            elif key == "batch_atoms":
                cfg.batch_atoms = None if val.lower() in {"none", "auto"} else _positive_int(val)
            elif key == "relax":
                cfg.relax = _parse_bool(val)
            elif key in {"relax_fmax", "fmax"}:
                cfg.relax_fmax = float(val)
            elif key in {"relax_steps", "max_nstep"}:
                cfg.relax_steps = _positive_int(val)
            elif key == "irmsd":
                cfg.irmsd = _parse_bool(val)
            elif key in {"irmsd_rthr", "rthr"}:
                cfg.irmsd_rthr = float(val)
            else:
                emit(f"Unknown key: {key!r}")
        except ValueError as exc:
            emit(f"Invalid value for {key}: {exc}")


def run_rich_tui(
    cfg: TuiConfig,
    *,
    input_fn: Callable[[str], str] = input,
    console: Any | None = None,
    pipeline_fn: Callable[..., TuiRunResult] = execute_pipeline,
) -> int:
    """Run the built-in Rich interactive terminal workbench (zero extra dependencies)."""
    if console is None:
        try:
            from rich.console import Console

            console = Console()
        except ImportError:
            console = None

    def emit(msg: str) -> None:
        if console is not None:
            console.print(msg, markup=False, highlight=False, soft_wrap=True)
        else:
            print(msg)

    model_cache: dict[tuple[Any, ...], LoadedModel] = {}
    result: TuiRunResult | None = None
    active_mol_idx = 0
    active_conf_idx = 0

    while True:
        if console is not None:
            _render_rich_dashboard(console, cfg, result, active_mol_idx, active_conf_idx)
        else:
            emit(f"=== LoQI v{__version__} TUI | model={cfg.model} | smiles={cfg.smiles_list[0]} ===")
        emit("Actions: [r]un [s]miles [f]ile [c]onfig [v]iew [m]ol [e]xport [p]rint CLI [d]iagnostics [q]uit")
        try:
            cmd = input_fn("loqi> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            emit("Exiting LoQI TUI.")
            return 0

        if cmd in {"q", "quit", "exit"}:
            return 0
        if cmd in {"s", "smiles"}:
            raw = input_fn("SMILES (space/comma separated for batch)> ").strip()
            if raw:
                items = [t.strip() for t in raw.replace(",", " ").split() if t.strip()]
                if not items:
                    emit("Enter at least one SMILES.")
                    continue
                cfg.set_smiles(items)
                active_mol_idx = 0
                active_conf_idx = 0
        elif cmd in {"f", "file"}:
            raw = input_fn("Input file path (.smi/.sdf/.csv/.tsv/.json)> ").strip()
            if raw:
                try:
                    cfg.load_file(Path(raw).expanduser())
                    active_mol_idx = 0
                    active_conf_idx = 0
                    emit(f"Loaded {len(cfg.smiles_list)} molecules from {raw}.")
                except Exception as exc:
                    emit(f"Error loading file: {exc}")
        elif cmd in {"c", "config"}:
            _edit_config_interactive(cfg, input_fn, emit)
        elif cmd in {"r", "run"}:
            result = None
            try:
                result = pipeline_fn(cfg, model_cache=model_cache, on_status=lambda msg: emit(f"  -> {msg}"))
                active_mol_idx = 0
                best = result.molecules[0].energy_stats.best_idx if result.molecules else None
                active_conf_idx = best if best is not None else 0
            except Exception as exc:
                emit(f"Run failed: {exc}")
        elif cmd in {"v", "view"}:
            if result is None or not result.molecules:
                emit("Run generation first ([r]).")
                continue
            raw = input_fn("Conformer # (1-based)> ").strip()
            try:
                idx = int(raw) - 1
                n_c = result.molecules[active_mol_idx].mol.GetNumConformers()
                if 0 <= idx < n_c:
                    active_conf_idx = idx
                else:
                    emit(f"Choose between 1 and {n_c}.")
            except ValueError:
                emit("Invalid integer.")
        elif cmd in {"m", "mol"}:
            if result is None or not result.molecules:
                emit("Run generation first ([r]).")
                continue
            raw = input_fn(f"Molecule # (1..{len(result.molecules)})> ").strip()
            try:
                idx = int(raw) - 1
                if 0 <= idx < len(result.molecules):
                    active_mol_idx = idx
                    best = result.molecules[idx].energy_stats.best_idx
                    active_conf_idx = best if best is not None else 0
                else:
                    emit(f"Choose between 1 and {len(result.molecules)}.")
            except ValueError:
                emit("Invalid integer.")
        elif cmd in {"e", "export"}:
            if result is None or not result.molecules:
                emit("Run generation first ([r]).")
                continue
            raw = input_fn("Output path (.sdf/.sdf.gz/.xyz/.pdb/.json) [conformers.sdf]> ").strip() or "conformers.sdf"
            try:
                count = _export_result(result, Path(raw).expanduser())
                emit(f"Exported {count} record(s) to {raw}.")
            except Exception as exc:
                emit(f"Export failed: {exc}")
        elif cmd in {"p", "print", "cli"}:
            emit(f"\n{cfg.to_cli_command()}\n")
        elif cmd in {"d", "diag", "diagnostics", "models"}:
            cache_dir = default_cache_dir()
            for name in MODELS:
                cached = (cache_dir / f"{name}.ckpt").is_file()
                emit(f"  {name}: {'cached' if cached else 'not downloaded'} ({cache_dir / f'{name}.ckpt'})")
        else:
            emit(f"Unknown command {cmd!r}. Use r, s, f, c, v, m, e, p, d, or q.")


def _run_textual_tui(cfg: TuiConfig) -> int:
    """Launch full-screen Textual TUI when ``textual`` is installed."""
    from rich.text import Text
    from textual import work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Log, Select, Static, Switch

    class LoqiTextualApp(App[None]):
        TITLE = f"LoQI v{__version__} — Interactive Conformer Workbench"
        CSS = """
        #body { height: 1fr; }
        #sidebar { width: 42; border: solid $primary; padding: 1; }
        #main { width: 1fr; padding: 1; }
        #preview { height: 22; border: solid $success; padding: 0 1; }
        #confs_table { height: 1fr; border: solid $accent; }
        #log_panel { height: 8; border: solid $surface-lighten-2; }
        .row { height: auto; margin-bottom: 1; }
        .lbl { width: 16; padding-top: 1; }
        """
        BINDINGS = [
            Binding("ctrl+r", "run_sampling", "Run"),
            Binding("ctrl+s", "export_sdf", "Export SDF"),
            Binding("ctrl+k", "show_cli", "CLI Command"),
            Binding("q", "quit", "Quit"),
        ]

        def __init__(self, initial_cfg: TuiConfig) -> None:
            super().__init__()
            self.cfg = initial_cfg
            self.model_cache: dict[tuple[Any, ...], LoadedModel] = {}
            self.result: TuiRunResult | None = None
            self.active_mol_idx = 0
            self.sampling = False

        def compose(self) -> ComposeResult:
            yield Header()
            with Horizontal(id="body"):
                with VerticalScroll(id="sidebar"):
                    yield Label("SMILES (comma-separated for batch):")
                    yield Input(value=", ".join(self.cfg.smiles_list), id="smiles_in")
                    yield Static("", id="smiles_status", markup=False)
                    yield Label("Model:")
                    models = dict.fromkeys([*MODELS, self.cfg.model])
                    yield Select(
                        [(Text(m), m) for m in models], value=self.cfg.model, id="model_sel", allow_blank=False
                    )
                    yield Label("Solver / Precision:")
                    yield Select(
                        [("euler", "euler"), ("heun", "heun")],
                        value=self.cfg.solver,
                        id="solver_sel",
                        allow_blank=False,
                    )
                    yield Select(
                        [("auto", "auto"), ("bf16", "bf16"), ("fp32", "fp32")],
                        value=self.cfg.precision,
                        id="prec_sel",
                        allow_blank=False,
                    )
                    with Horizontal(classes="row"):
                        yield Label("Confs:", classes="lbl")
                        yield Input(value=str(self.cfg.n_confs), id="nconfs_in")
                    with Horizontal(classes="row"):
                        yield Label("Steps:", classes="lbl")
                        yield Input(value=str(self.cfg.steps), id="steps_in")
                    with Horizontal(classes="row"):
                        yield Label("Seed:", classes="lbl")
                        yield Input(value=str(self.cfg.seed), id="seed_in")
                    with Horizontal(classes="row"):
                        yield Label("AIMNet2 Relax:", classes="lbl")
                        yield Switch(value=self.cfg.relax, id="relax_sw")
                    with Horizontal(classes="row"):
                        yield Label("iRMSD Dedup:", classes="lbl")
                        yield Switch(value=self.cfg.irmsd, id="irmsd_sw")
                    with Horizontal(classes="row"):
                        yield Label("torch.compile:", classes="lbl")
                        yield Switch(value=self.cfg.compile_model, id="compile_sw")
                    with Horizontal(classes="row"):
                        yield Label("C-Chirality:", classes="lbl")
                        yield Switch(value=self.cfg.c_chirality, id="cchir_sw")
                    yield Button("Run Generation (Ctrl+R)", variant="primary", id="run_btn")
                    yield Button("Export conformers.sdf (Ctrl+S)", id="export_btn")
                with Vertical(id="main"):
                    yield Select([], prompt="Select molecule", id="molecule_sel", disabled=True)
                    yield DataTable(id="confs_table")
                    yield Static("Press Ctrl+R to generate conformers.", id="preview")
                    yield Log(id="log_panel")
            yield Footer()

        def on_mount(self) -> None:
            table = self.query_one("#confs_table", DataTable)
            table.cursor_type = "row"
            table.add_columns("#", "Energy (kcal/mol)", "ΔE (kcal/mol)", "Bond lengths", "Strict stereo")
            self._refresh_smiles_preview()

        def _refresh_smiles_preview(self) -> None:
            raw = self.query_one("#smiles_in", Input).value.strip()
            first = raw.split(",")[0].strip() if raw else ""
            info = summarize_smiles(first, add_hs=self.cfg.add_hs)
            badge = self.query_one("#smiles_status", Static)
            if info.valid:
                badge.update(
                    f"✓ {info.formula} | {info.n_heavy} heavy ({info.n_atoms_with_h} +H) | "
                    f"R/S:{info.n_rs_specified} E/Z:{info.n_ez_specified}"
                )
            else:
                badge.update(f"✗ {info.error}")

        def on_input_changed(self, event: Input.Changed) -> None:
            if event.input.id == "smiles_in" and not self.sampling:
                self._refresh_smiles_preview()

        def on_select_changed(self, event: Select.Changed) -> None:
            if event.select.id == "model_sel":
                fixed = event.value == "loqi"
                solver = self.query_one("#solver_sel", Select)
                steps = self.query_one("#steps_in", Input)
                solver.disabled = steps.disabled = fixed
                if fixed:
                    solver.value = "euler"
                    steps.value = "25"
            elif (
                event.select.id == "molecule_sel"
                and self.result is not None
                and isinstance(event.value, int)
                and 0 <= event.value < len(self.result.molecules)
                and event.value != self.active_mol_idx
            ):
                self._show_molecule(event.value)

        def _sync_cfg_from_widgets(self) -> None:
            raw = self.query_one("#smiles_in", Input).value
            items = [s.strip() for s in raw.split(",") if s.strip()]
            self.cfg.set_smiles(items)
            self.cfg.model = str(self.query_one("#model_sel", Select).value)
            self.cfg.solver = str(self.query_one("#solver_sel", Select).value)
            self.cfg.precision = str(self.query_one("#prec_sel", Select).value)
            self.cfg.n_confs = int(self.query_one("#nconfs_in", Input).value or "10")
            self.cfg.steps = int(self.query_one("#steps_in", Input).value or "25")
            self.cfg.seed = int(self.query_one("#seed_in", Input).value or "42")
            if min(self.cfg.steps, self.cfg.n_confs) < 1 or not 0 <= self.cfg.seed < 2**32:
                raise ValueError("Use positive counts and a seed between 0 and 2**32 - 1.")
            self.cfg.relax = bool(self.query_one("#relax_sw", Switch).value)
            self.cfg.irmsd = bool(self.query_one("#irmsd_sw", Switch).value)
            self.cfg.compile_model = bool(self.query_one("#compile_sw", Switch).value)
            self.cfg.c_chirality = bool(self.query_one("#cchir_sw", Switch).value)

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "run_btn":
                self.action_run_sampling()
            elif event.button.id == "export_btn":
                self.action_export_sdf()

        def action_show_cli(self) -> None:
            log = self.query_one("#log_panel", Log)
            try:
                self._sync_cfg_from_widgets()
            except ValueError as exc:
                log.write_line(f"Invalid input: {exc}")
                return
            log.write_line(f"CLI: {self.cfg.to_cli_command()}")

        def action_export_sdf(self) -> None:
            log = self.query_one("#log_panel", Log)
            if self.result is None:
                log.write_line("No results to export yet.")
                return
            out = Path("conformers.sdf")
            try:
                n = _export_result(self.result, out)
            except (ValueError, OSError) as exc:
                log.write_line(f"Export failed: {exc}")
                return
            log.write_line(f"Exported {n} conformer(s) to {out.resolve()}")

        def action_run_sampling(self) -> None:
            if self.sampling:
                return
            try:
                self._sync_cfg_from_widgets()
            except ValueError as exc:
                self.query_one("#log_panel", Log).write_line(f"Invalid input: {exc}")
                return
            self._set_sampling(True)
            self.result = None
            self.query_one("#molecule_sel", Select).disabled = True
            self.query_one("#confs_table", DataTable).clear()
            self.query_one("#preview", Static).update("")
            # Widget changes replace the input lists, so each run keeps its
            # original records and settings even if the user edits the form.
            self._run_worker(replace(self.cfg), self.query_one("#log_panel", Log))

        def _set_sampling(self, active: bool) -> None:
            self.sampling = active
            self.query_one("#run_btn", Button).disabled = active
            if not active:
                self._refresh_smiles_preview()

        @work(thread=True)
        def _run_worker(self, snapshot: TuiConfig, log: Log) -> None:
            try:
                res = execute_pipeline(
                    snapshot,
                    model_cache=self.model_cache,
                    on_status=lambda m: self.call_later(log.write_line, m),
                )
                self.call_later(self._populate_results, res)
            except Exception as exc:
                self.call_later(log.write_line, f"Error: {exc}")
            finally:
                self.call_later(self._set_sampling, False)

        def _populate_results(self, res: TuiRunResult) -> None:
            self.result = res
            log = self.query_one("#log_panel", Log)
            for warning in res.warnings:
                log.write_line(f"Warning: {warning}")
            if not res.molecules:
                return
            selector = self.query_one("#molecule_sel", Select)
            selector.set_options(
                [
                    (Text(f"{idx + 1}. {mr.name} ({mr.mol.GetNumConformers()} conformers)"), idx)
                    for idx, mr in enumerate(res.molecules)
                ]
            )
            selector.value = 0
            selector.disabled = len(res.molecules) < 2
            self._show_molecule(0)
            log.write_line(
                f"Done: {res.total_conformers} confs in {res.total_time_s:.2f}s "
                f"({res.throughput_conf_per_s:.1f} conf/s, solver {res.solver})"
            )

        def _show_molecule(self, index: int) -> None:
            self.active_mol_idx = index
            table = self.query_one("#confs_table", DataTable)
            table.clear()
            mr = self.result.molecules[index]
            for i in range(mr.mol.GetNumConformers()):
                e_str = (
                    f"{mr.energies[i]:.3f}"
                    if mr.energies is not None and i < len(mr.energies) and math.isfinite(mr.energies[i])
                    else "—"
                )
                rel_vals = mr.energy_stats.relative_energies
                rel_str = f"{rel_vals[i]:.3f}" if i < len(rel_vals) and math.isfinite(rel_vals[i]) else "—"
                t_str = "✓" if (i < len(mr.topology_ok) and mr.topology_ok[i]) else "✗"
                s_str = "—" if not mr.has_stereo else ("✓" if mr.stereo_ok[i] else "✗")
                table.add_row(str(i + 1), e_str, rel_str, t_str, s_str)
            best = mr.energy_stats.best_idx or 0
            table.move_cursor(row=best)
            self.query_one("#preview", Static).update(render_ascii_conformer(mr.mol, conf_id=best))

        def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
            if self.result is None or not self.result.molecules:
                return
            mr = self.result.molecules[self.active_mol_idx]
            if 0 <= event.cursor_row < mr.mol.GetNumConformers():
                self.query_one("#preview", Static).update(render_ascii_conformer(mr.mol, conf_id=event.cursor_row))

    LoqiTextualApp(cfg).run()
    return 0


def run_tui(
    *,
    initial_smiles: str | None = None,
    input_path: Path | None = None,
    model: str = DEFAULT_MODEL,
    device: str | None = None,
    classic: bool = False,
) -> int:
    """Launch the LoQI interactive TUI (Textual if installed, else built-in Rich workbench)."""
    cfg = _build_initial_config(
        initial_smiles=initial_smiles,
        input_path=input_path,
        model=model,
        device=device,
    )
    if not classic and importlib.util.find_spec("textual") is not None:
        return _run_textual_tui(cfg)
    if not classic and sys.stderr.isatty():
        print(
            "tip: install `pip install 'loqi[tui]'` for the full-screen Textual TUI; "
            "launching built-in Rich interactive workbench.",
            file=sys.stderr,
        )
    return run_rich_tui(cfg)
