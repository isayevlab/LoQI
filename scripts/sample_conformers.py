"""Sample LoQI conformers with optional optimization, pruning, and evaluation."""

import os
import pickle
from argparse import ArgumentParser, BooleanOptionalAction
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from rdkit import Chem
from tqdm import tqdm

from loqi.api import iter_sampled_batches, load_model
from loqi.featurize import build_sampling_loader, load_molecules, mols_to_data_list
from loqi.postprocess import validate_relaxation_inputs
from megalodon.data.statistics import Statistics
from megalodon.metrics.conformer_evaluation_callback import (
    ConformerEvaluationCallback,
    write_coords_to_mol,
)
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics

Chem.SetUseLegacyStereoPerception(True)

BUNDLED_AIMNET2_MODEL = files("megalodon").joinpath("metrics/aimnet2/cpcm_model/wb97m_cpcms_v2_0.jpt")
RELEASE_CHECKPOINT = Path(__file__).resolve().parents[1] / "data/loqi_flow_v1.1.0.ckpt"


def optimize_with_aimnet(
    molecules,
    cfg,
    opt_batch_size=None,
    fmax=0.05,
    max_nstep=250,
):
    aimnet_path = cfg.evaluation.energy_metrics_args.model_path or str(BUNDLED_AIMNET2_MODEL)
    if not os.path.exists(str(aimnet_path)):
        return None, None, f"AIMNet2 model not found: {aimnet_path}"
    validate_relaxation_inputs(molecules, bundled=str(aimnet_path) == str(BUNDLED_AIMNET2_MODEL))
    if opt_batch_size is None:
        opt_batch_size = int(getattr(cfg.evaluation.energy_metrics_args, "batchsize", 100))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    energy_metrics = MoleculeAIMNet2Metrics(
        model_path=str(aimnet_path),
        batchsize=int(opt_batch_size),
        opt_metrics=True,
        opt_params={"fmax": float(fmax), "max_nstep": int(max_nstep)},
        device=device,
    )
    try:
        _, _, opt_mols, opt_energies = energy_metrics(molecules, reference_molecules=None, return_molecules=True)
        return opt_mols, opt_energies, None
    except Exception as exc:
        return None, None, f"Optimization failed: {exc}"


def select_unique_with_irmsd(molecules, rthr=0.125):
    if molecules is None:
        return None, None, "No molecules provided for iRMSD pruning."
    if len(molecules) == 0:
        return [], [], None
    if len(molecules) == 1:
        return molecules, [0], None

    try:
        from irmsd import sorter_irmsd_rdkit
    except Exception:
        return None, None, "iRMSD is not installed. Install with: pip install irmsd"
    try:
        groups, _ = sorter_irmsd_rdkit(molecules, rthr=float(rthr), iinversion=2, allcanon=True, printlvl=0)
        groups = np.asarray(groups).reshape(-1)
        if groups.shape[0] != len(molecules):
            return None, None, f"iRMSD returned unexpected group shape {groups.shape}; expected ({len(molecules)},)."
        selected_indices = []
        seen = set()
        for idx, gid in enumerate(groups.tolist()):
            if gid not in seen:
                seen.add(gid)
                selected_indices.append(idx)
        if not selected_indices:
            return None, None, "iRMSD did not produce any unique representatives."
        unique_mols = [molecules[i] for i in selected_indices]
        return unique_mols, selected_indices, None
    except Exception as exc:
        return None, None, f"iRMSD pruning failed: {exc}"


def main():
    parser = ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config YAML. Defaults to the inference config bundled with the loqi package for the checkpoint.",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=str(RELEASE_CHECKPOINT) if RELEASE_CHECKPOINT.is_file() else "loqi_flow_v1.1.0",
        help=(
            "Checkpoint path or registered model name (loqi, loqi_flow, loqi_flow_v1.1.0). "
            "Defaults to v1.1.0; downloaded if not available locally."
        ),
    )
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--n_confs", type=int, default=1)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Sampling batch size. If omitted, uses data.inference_batch_size from config.",
    )
    parser.add_argument(
        "--n_steps",
        type=int,
        default=25,
        help=(
            "Sampling steps (default: 25). Diffusion models were trained with 25 steps and "
            "are not expected to work well for other values. Flow-matching models can be "
            "run with different step counts."
        ),
    )
    parser.add_argument(
        "--add-hs",
        action=BooleanOptionalAction,
        default=True,
        help=(
            "Add hydrogens during SMILES validation/featurization. "
            "Use --no-add-hs when input already contains explicit hydrogens."
        ),
    )
    parser.add_argument("--eval", action="store_true", help="Run evaluation (off by default)")
    parser.add_argument(
        "--postprocess",
        choices=["none", "optimization", "optimization+irmsd"],
        default="none",
        help="Optional postprocessing of generated conformers.",
    )
    parser.add_argument(
        "--optimization_batch_size",
        type=int,
        default=None,
        help="Batch size for AIMNet2 optimization (default: cfg.evaluation.energy_metrics_args.batchsize).",
    )
    parser.add_argument(
        "--opt_fmax",
        type=float,
        default=None,
        help="Optimization force threshold (default: cfg.evaluation.energy_metrics_args.opt_params.fmax).",
    )
    parser.add_argument(
        "--opt_max_nstep",
        type=int,
        default=None,
        help="Maximum optimization steps (default: cfg.evaluation.energy_metrics_args.opt_params.max_nstep).",
    )
    parser.add_argument("--irmsd_rthr", type=float, default=0.125, help="iRMSD pruning threshold.")
    parser.add_argument(
        "--atom-aware-batching",
        action=BooleanOptionalAction,
        default=True,
        help="Enable atom-aware batching with AdaptiveBatchSampler. Use --no-atom-aware-batching to disable.",
    )
    parser.add_argument(
        "--target-molecule-size",
        type=int,
        default=50,
        help="Target molecule size for atom-aware batching (default: 50).",
    )
    parser.add_argument(
        "--shuffle",
        action=BooleanOptionalAction,
        default=False,
        help="Shuffle conformer replicas before batching. Use --no-shuffle to disable.",
    )
    parser.add_argument(
        "--use-stereo-bonds",
        action=BooleanOptionalAction,
        default=True,
        help=(
            "Add stereochemistry-derived graph edges during featurization. "
            "Use --no-use-stereo-bonds for ablation experiments."
        ),
    )
    parser.add_argument(
        "--c-chirality",
        "--c_chirality",
        dest="c_chirality",
        action="store_true",
        help="Legacy checkpoint option: encode R/S edges only for four-neighbor carbon centers; E/Z unchanged.",
    )
    args = parser.parse_args()

    mols, validation_errors = load_molecules(args.input, add_hs=args.add_hs)
    for err in validation_errors:
        print(f"WARNING: {err}")
    if not mols:
        raise ValueError("No valid molecules left after validation/revalidation checks.")
    loaded = load_model(args.ckpt, config=args.config)
    cfg = loaded.config
    cfg_opt_params = getattr(getattr(cfg.evaluation, "energy_metrics_args", None), "opt_params", None)
    opt_fmax = float(args.opt_fmax) if args.opt_fmax is not None else float(getattr(cfg_opt_params, "fmax", 0.05))
    opt_max_nstep = (
        int(args.opt_max_nstep) if args.opt_max_nstep is not None else int(getattr(cfg_opt_params, "max_nstep", 250))
    )
    sample_batch_size = args.batch_size if args.batch_size is not None else loaded.default_batch_size

    input_is_sdf = os.path.isfile(args.input) and args.input.endswith(".sdf")
    has_3d_input = any(mol.GetNumConformers() > 0 for mol in mols) if input_is_sdf else False
    use_3d_input = input_is_sdf and has_3d_input
    data_list = mols_to_data_list(
        mols,
        n_confs=args.n_confs,
        use_3d_input=use_3d_input,
        use_stereo_bonds=bool(args.use_stereo_bonds),
        c_chirality=args.c_chirality,
    )
    loader = build_sampling_loader(
        data_list,
        sample_batch_size,
        atom_aware_batching=bool(args.atom_aware_batching),
        shuffle=bool(args.shuffle),
        target_molecule_size=int(args.target_molecule_size),
    )

    generated = []
    skip_eval = not args.eval
    references = [] if not skip_eval else None
    ids = []
    source_indices = []
    timesteps = args.n_steps

    n_failed = 0
    for batch, coords_list in tqdm(iter_sampled_batches(loaded, loader, steps=timesteps), desc="Sampling"):
        for mol, coords, source in zip(batch["mol"], coords_list, batch.mol_idx.tolist(), strict=True):
            if not np.isfinite(coords).all():
                n_failed += 1
                continue
            generated.append(write_coords_to_mol(mol, coords))
            if not skip_eval:
                references.append(mol)
            source_indices.append(source)
            ids.append(mol.GetProp("_Name") if mol.HasProp("_Name") else "NA")
    if n_failed:
        print(f"Skipped {n_failed} conformers with non-finite coordinates.")

    energies = None
    if args.postprocess in {"optimization", "optimization+irmsd"}:
        from megalodon.metrics.molecule_metrics_aimnet2 import is_valid

        valid_mask = [is_valid(m) for m in generated]
        optimized, energies, opt_error = optimize_with_aimnet(
            generated,
            cfg,
            opt_batch_size=args.optimization_batch_size,
            fmax=opt_fmax,
            max_nstep=opt_max_nstep,
        )
        if opt_error is not None:
            raise RuntimeError(opt_error)
        generated = optimized
        if len(optimized) != len(valid_mask):
            source_indices = [idx for idx, ok in zip(source_indices, valid_mask, strict=True) if ok]
            ids = [item for item, ok in zip(ids, valid_mask, strict=True) if ok]
            if references is not None:
                references = [item for item, ok in zip(references, valid_mask, strict=True) if ok]
        if hasattr(energies, "detach"):
            energies = energies.detach().cpu().numpy()
        else:
            energies = np.asarray(energies)
        print(f"Optimization complete: {len(generated)} conformers.")

    if args.postprocess == "optimization+irmsd":
        # Group conformers by molecule identity before iRMSD so multi-molecule inputs never collide.
        groups_by_mol: dict[int, list[int]] = {}
        for idx, source in enumerate(source_indices):
            groups_by_mol.setdefault(source, []).append(idx)
        selected_indices: list[int] = []
        for idxs in groups_by_mol.values():
            sub_mols = [generated[i] for i in idxs]
            sub_e = [float(energies[i]) for i in idxs] if energies is not None else None
            if sub_e is not None:
                order = sorted(range(len(sub_mols)), key=lambda k: sub_e[k])
                sub_mols = [sub_mols[k] for k in order]
                idxs = [idxs[k] for k in order]
            _, local_sel, irmsd_error = select_unique_with_irmsd(sub_mols, rthr=args.irmsd_rthr)
            if irmsd_error is not None:
                raise RuntimeError(irmsd_error)
            selected_indices.extend(idxs[k] for k in local_sel)
        generated = [generated[i] for i in selected_indices]
        ids = [ids[i] for i in selected_indices]
        if references is not None:
            references = [references[i] for i in selected_indices]
        if energies is not None:
            energies = energies[selected_indices]
        print(f"iRMSD unique selection complete: {len(generated)} conformers.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.output.endswith(".sdf"):
        from rdkit.Chem import SDWriter

        writer = SDWriter(args.output)
        ev2kcalpermol = 23.060547830619026
        for idx, mol in enumerate(generated):
            if energies is not None:
                mol.SetProp("Energy_kcal_mol", f"{float(energies[idx]) * ev2kcalpermol:.6f}")
            writer.write(mol)
        writer.close()
    else:
        output_dict = {"generated": generated, "ids": ids}
        if energies is not None:
            output_dict["energies"] = energies
        if references is not None:
            output_dict["reference"] = references
        with open(args.output, "wb") as f:
            pickle.dump(output_dict, f)

    if not skip_eval and references and has_3d_input:
        if not cfg.data.get("dataset_root"):
            raise ValueError("--eval needs a config with data.dataset_root (e.g. scripts/conf/loqi/loqi_flow.yaml).")
        stats = Statistics.load_statistics(cfg.data.dataset_root + "/processed", "train")
        eval_cb = ConformerEvaluationCallback(
            timesteps=timesteps,
            compute_3D_metrics=cfg.evaluation.compute_3D_metrics,
            compute_energy_metrics=cfg.evaluation.compute_energy_metrics,
            energy_metrics_args=OmegaConf.to_container(cfg.evaluation.energy_metrics_args, resolve=True),
            statistics=stats,
            scale_coords=cfg.evaluation.scale_coords,
            compute_stereo_metrics=True,
        )
        for gen, ref in zip(generated, references, strict=True):
            if ref.GetNumConformers() == 0:
                ref.AddConformer(Chem.Conformer(gen.GetConformer(0)), assignId=True)
        results = eval_cb.evaluate_molecules(generated, reference_molecules=references, device=loaded.model.device)
        print("Evaluation Results:")
        print(results)

    print(f"Generated {len(generated)} conformers for {len(mols)} unique molecules.")


if __name__ == "__main__":
    main()
