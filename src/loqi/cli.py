"""Commands for checkpoint downloads and SDF generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loqi.registry import DEFAULT_MODEL, MODELS, checkpoint_path, default_cache_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="loqi", description="LoQI molecular conformer generation.")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample", help="Generate conformers for SMILES and write them to an SDF file.")
    sample.add_argument("--smiles", action="append", default=[], metavar="SMILES", help="SMILES string; repeatable.")
    sample.add_argument(
        "--input", type=Path, help="Text file with one SMILES per line (first whitespace-separated token is used)."
    )
    sample.add_argument("--n-confs", type=int, default=10, help="Conformers per molecule (default: 10).")
    sample.add_argument("--output", type=Path, required=True, help="Output SDF file (one record per conformer).")
    sample.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Registered model ({', '.join(MODELS)}) or checkpoint path (default: {DEFAULT_MODEL}).",
    )
    sample.add_argument(
        "--config", default=None, help="Bundled config name or YAML path; needed for checkpoints outside the registry."
    )
    sample.add_argument("--device", default=None, help="torch device (default: cuda if available, else cpu).")
    sample.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    sample.add_argument("--steps", type=int, default=None, help="Sampling steps (default: the model's training value).")
    sample.add_argument(
        "--batch-atoms", type=int, default=None, help="Atom budget per batch at the 50-atom reference size."
    )
    sample.add_argument(
        "--no-add-hs", dest="add_hs", action="store_false", help="Do not add hydrogens to the input SMILES."
    )
    sample.add_argument(
        "--c-chirality",
        action="store_true",
        default=False,
        help="Restrict tetrahedral R/S conditioning to four-neighbor carbon centers (for legacy checkpoints).",
    )
    sample.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp32"),
        default="auto",
        help="Compute precision for the fast GPU engine (default: auto -> bf16 on Ampere+ GPUs, fp32 on CPU).",
    )
    sample.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        default=False,
        help="Enable torch.compile(mode='reduce-overhead') for maximum GPU throughput on repeated/large batches.",
    )
    sample.add_argument(
        "--cuda-graphs",
        action="store_true",
        default=False,
        help="Enable per-bucket CUDA Graph capture (low-latency GPU speedup without Inductor compile wait).",
    )
    sample.add_argument(
        "--no-fast",
        dest="fast",
        action="store_false",
        default=True,
        help="Disable the fast dense GPU engine and use the legacy PyG sampler.",
    )
    sample.add_argument(
        "--solver",
        choices=("euler", "heun"),
        default="euler",
        help="ODE solver for flow-matching models (default: euler; try heun with --steps 8 for large macrocycles).",
    )
    sample.add_argument(
        "--relax",
        action="store_true",
        default=False,
        help="Relax generated conformers with bundled AIMNet2 wB97M/CPCM and annotate Energy_kcal_mol.",
    )
    sample.add_argument(
        "--relax-fmax",
        type=float,
        default=0.05,
        help="AIMNet2 FIRE force threshold in eV/A when --relax is set (default: 0.05).",
    )
    sample.add_argument(
        "--relax-steps",
        type=int,
        default=250,
        help="Maximum AIMNet2 FIRE steps per conformer when --relax is set (default: 250).",
    )
    sample.add_argument(
        "--irmsd",
        action="store_true",
        default=False,
        help="Prune duplicate conformers per molecule using irmsd (requires `loqi[postprocess]`).",
    )
    sample.add_argument(
        "--irmsd-rthr",
        type=float,
        default=0.125,
        help="RMSD threshold in A for --irmsd deduplication (default: 0.125).",
    )

    download = sub.add_parser("download", help="Download a registered checkpoint into the cache and print its path.")
    download.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Registered model ({', '.join(MODELS)}); default: {DEFAULT_MODEL}.",
    )
    download.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help=f"Cache directory (default: $LOQI_CACHE_DIR or {default_cache_dir()}).",
    )
    return parser


def _load_smiles_file(path: Path) -> list[str]:
    smiles = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                smiles.append(line.split()[0])
    return smiles


def _sample_to_sdf(args: argparse.Namespace) -> int:
    from rdkit import Chem

    from loqi.api import generate_conformers, load_model
    from loqi.featurize import legacy_stereo_perception, prepare_molecule

    smiles = list(args.smiles)
    if args.input is not None:
        smiles.extend(_load_smiles_file(args.input))
    if not smiles:
        print("error: provide at least one --smiles or an --input file", file=sys.stderr)
        return 2

    valid = []
    with legacy_stereo_perception():
        for smi in smiles:
            try:
                prepare_molecule(smi, add_hs=args.add_hs)
            except ValueError as exc:
                print(f"skipping: {exc}", file=sys.stderr)
                continue
            valid.append(smi)
    if not valid:
        print("error: no valid SMILES", file=sys.stderr)
        return 1

    loaded = load_model(
        args.model,
        device=args.device,
        config=args.config,
        precision=args.precision,
        fast=args.fast,
        compile_model=args.compile_model,
        use_cuda_graphs=args.cuda_graphs,
    )
    mols = generate_conformers(
        valid,
        args.n_confs,
        model=loaded,
        seed=args.seed,
        steps=args.steps,
        add_hs=args.add_hs,
        batch_atoms=args.batch_atoms,
        c_chirality=args.c_chirality,
        fast=args.fast,
        precision=args.precision,
        compile_model=args.compile_model,
        use_cuda_graphs=args.cuda_graphs,
        solver=args.solver,
    )

    energies_per_mol: list[list[float]] | None = None
    if args.relax:
        from loqi.postprocess import relax_conformers

        mols, energies_per_mol = relax_conformers(
            mols,
            fmax=args.relax_fmax,
            max_nstep=args.relax_steps,
            device=loaded.device,
        )

    if args.irmsd:
        from loqi.postprocess import select_unique_irmsd

        deduped = []
        deduped_energies: list[list[float]] | None = [] if energies_per_mol is not None else None
        for idx, mol in enumerate(mols):
            pruned, keep = select_unique_irmsd(mol, rthr=args.irmsd_rthr)
            deduped.append(pruned)
            if deduped_energies is not None and energies_per_mol is not None:
                deduped_energies.append([energies_per_mol[idx][k] for k in keep])
        mols = deduped
        energies_per_mol = deduped_energies

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with Chem.SDWriter(str(args.output)) as writer:
        for mol_idx, (smi, mol) in enumerate(zip(valid, mols, strict=True)):
            mol.SetProp("_Name", smi)
            mol.SetProp("loqi_model", loaded.name)
            mol_energies = energies_per_mol[mol_idx] if energies_per_mol is not None else None
            for conf_pos, conf in enumerate(mol.GetConformers()):
                mol.SetIntProp("loqi_conformer_id", conf.GetId())
                if mol_energies is not None and conf_pos < len(mol_energies):
                    mol.SetProp("Energy_kcal_mol", f"{mol_energies[conf_pos]:.4f}")
                writer.write(mol, confId=conf.GetId())
                n_written += 1
    n_failed = sum(mol.GetIntProp("loqi_failed") for mol in mols)
    print(
        f"wrote {n_written} conformers for {len(mols)} molecules to {args.output}"
        + (f" ({n_failed} samples failed)" if n_failed else ""),
        file=sys.stderr,
    )
    return 0


def _download_checkpoint(args: argparse.Namespace) -> int:
    if args.model not in MODELS:
        print(f"error: unknown model {args.model!r}; choose from {', '.join(MODELS)}", file=sys.stderr)
        return 2
    print(checkpoint_path(args.model, cache_dir=args.cache_dir))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "sample":
        return _sample_to_sdf(args)
    if args.command == "download":
        return _download_checkpoint(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
