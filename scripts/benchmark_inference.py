"""Measure the public LoQI sampling API on CUDA with verified, preloaded flow weights.

Run the short release panel with
    python scripts/benchmark_inference.py --output outputs/inference.json
The optional --matrix runs all selected combinations. Isolate engines in separate
processes and use fresh compiler caches to measure independent cold starts.
"""

from __future__ import annotations

import argparse
import cProfile
import gc
import hashlib
import itertools
import json
import platform
import pstats
import statistics
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import loqi
from loqi.defaults import DEFAULT_MAX_CUDA_GRAPHS
from loqi.featurize import prepare_molecule
from loqi.registry import sha256sum

SMALL = ["C1CCCCC1", "CC(=O)Oc1ccccc1C(=O)O", "C[NH2+]Cc1ccccc1", "C[C@H](O)CCCCC"]
MEDIUM = ["CCCCCCCCCCCCCCCCO", "C1CCCCCCCCCCCCCCCCC1", "C[C@H](O)CCCCCCCCCCCCCCC", "CCCCCCCCCCCCCCCCCC"]
MIXED = [MEDIUM[2], MEDIUM[3], "OCC" * 13 + "C"]
PANELS = {
    "small": SMALL,
    "medium": MEDIUM,
    "large": ["OCC" * n + "C" for n in (13, 14, 15, 16)],
    "macrocycles": ["C1" + "C" * n + "1" for n in (11, 13, 15, 17)],
    "mixed": MIXED,
}
ENGINES = {
    "pyg": {"fast": False},
    "fp32-pt": {"precision": "fp32", "use_triton": False},
    "fp32-triton": {"precision": "fp32"},
    "bf16-pt": {"precision": "bf16", "use_triton": False},
    "bf16-triton": {"precision": "bf16"},
    "fp32-graphs": {"precision": "fp32", "use_cuda_graphs": True},
    "fp32-compile": {"precision": "fp32", "compile_model": True},
    "graphs": {"precision": "bf16", "use_cuda_graphs": True},
    "compile": {"precision": "bf16", "compile_model": True},
    "throughput": {"precision": "bf16", "throughput": True},
}
PILOT = ["fp32-triton", "bf16-triton", "graphs"]
STRESS = ["CCO", SMALL[1], "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"]
# Alkane sizes 11, 20, 29, 38, 47, 53, 62, 71, 77 map to nine distinct buckets.
OVERFLOW = ["C" * n for n in (3, 6, 9, 12, 15, 17, 20, 23, 25)]


def cases(args):
    if args.throughput_panel:
        # Same precision, public sampling API, solver and step count on each backend.
        # Include both launch-limited batches and a nearly full pair budget.
        diverse = ["CCO", "CCCCO", "N[C@H](C)C(=O)O", "CC/C=C/CC", "F/C=C\\c1ccccc1",
                   SMALL[1], "C1CCCCCCCCCCC1", MEDIUM[0]]
        for name, smiles, counts in [
            ("small", SMALL, [4] * 4),
            ("medium", MEDIUM, [4] * 4),
            ("mixed", MIXED, [1, 2, 1]),
            ("diverse", diverse, [1] * len(diverse)),
            ("library", SMALL + MEDIUM + MIXED, [4] * 11),
            ("large-ensemble", SMALL, [64] * 4),
        ]:
            yield name, smiles, counts, 25, "euler", args.max_cuda_graphs, args.engines
        return
    if not args.matrix:
        yield "small", SMALL, [4] * 4, 8, "euler", 8, ["pyg", "fp32-pt", "bf16-pt", *PILOT]
        yield "medium", MEDIUM, [4] * 4, 8, "euler", 8, ["bf16-pt", *PILOT]
        yield "mixed", MIXED, [1, 2, 1], 25, "euler", 8, PILOT
        for panel, smiles, cap in [("stress", STRESS, 2), ("stress", STRESS, 3), ("overflow", OVERFLOW, 8)]:
            yield panel, smiles, [2] * len(smiles), 2, "euler", cap, ["bf16-triton", "graphs"]
        return

    for name, layout, count, steps, solver in itertools.product(
        args.panels, args.layouts, args.counts, args.steps, args.solvers
    ):
        smiles = PANELS[name] if layout == "heterogeneous" else PANELS[name][:1]
        engines = [e for e in args.engines if solver == "euler" or e != "pyg"]
        if engines:
            yield f"{name}-{layout}", smiles, [count] * len(smiles), steps, solver, args.max_cuda_graphs, engines


def timed(call, device):
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = call()
    torch.cuda.synchronize(device)
    return result, round(1000 * (time.perf_counter() - start), 3)


def memory(device):
    return {
        "allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def host_profile(sample):
    """Profile a separate warm call. A synchronous CPU transfer includes waiting for GPU work."""
    profiler = cProfile.Profile()
    profiler.runcall(sample)
    result = {}
    for (_, _, name), (_, n, _, elapsed, _) in pstats.Stats(profiler).stats.items():
        if name in {"_prepare_graph", "replay", "conformers_to_mol", "pack_dense_batches", "data_to_dense_graph"} or (
            "'cpu'" in name or "'copy_'" in name or ".equal" in name
        ):
            result[name] = {"calls": n, "cumulative_ms": round(1000 * elapsed, 4)}
    return result


def measure(model, device, smiles, counts, steps, solver, cap, engine, args):
    options = dict(ENGINES[engine], max_cuda_graphs=cap)
    # Each peak includes one loaded model and at most one sampler.
    model.clear_sampler_cache()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    sampler = None
    if engine != "pyg":
        # Initialize the sampler separately so its weight-copy cost is visible.
        sampler, setup_ms = timed(lambda: model.get_fast_sampler(**options), device)
        if sampler is None:
            raise RuntimeError("Requested dense sampler unavailable")
        if options.get("use_triton", True) != sampler.dense_net.use_triton:
            raise RuntimeError(f"Requested backend {engine} unavailable")
        if options["precision"] == "bf16" and sampler.compute_dtype != torch.bfloat16:
            raise RuntimeError("BF16 unavailable")
    else:
        setup_ms = 0.0

    def sample():
        return loqi.generate_conformers(
            smiles, counts, model=model, seed=args.seed, steps=steps, solver=solver, **options
        )

    shapes = []
    if sampler is not None:
        sample_batch = sampler.sample_batch

        def observe(batch, *a, **kw):
            shapes.append([batch.batch_size, batch.pad_size])
            return sample_batch(batch, *a, **kw)

        with patch.object(sampler, "sample_batch", observe):
            _, first_ms = timed(sample, device)
    else:
        _, first_ms = timed(sample, device)
    _, warmup_ms = timed(sample, device)
    first_peak = memory(device)
    torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(args.repeats):
        out, duration = timed(sample, device)
        times.append(duration)
        if [m.GetNumConformers() for m in out] != counts:
            raise RuntimeError(f"{engine} returned incomplete conformer counts")
    stats = {
        "engine": engine,
        "batch_shapes": shapes,
        "sampler_setup_ms": setup_ms,
        "first_ms": first_ms,
        "warmup_ms": warmup_ms,
        "setup_peak": first_peak,
        "warm_peak": memory(device),
        "warm_ms": times,
        "median_ms": statistics.median(times),
        "p95_ms": float(np.percentile(times, 95)),
        "conf_per_s": 1000 * sum(counts) / statistics.median(times),
    }
    if sampler is not None and sampler.use_cuda_graphs:
        stats["graph_batches"] = asdict(sampler.graph_stats)
    if args.profile:
        stats["host_profile"] = host_profile(sample)
    stereo = []
    positions = []
    for mol, smi in zip(out, smiles, strict=True):
        has_stereo, flags, _ = loqi.check_mol_stereochemistry(mol, prepare_molecule(smi)[0])
        if has_stereo:
            stereo.extend(flags)
        positions.extend(conf.GetPositions() for conf in mol.GetConformers())
    if not all(np.isfinite(p).all() for p in positions):
        raise RuntimeError(f"Nonfinite coordinates in {engine}")
    stats["coordinates_sha256"] = hashlib.sha256(np.vstack(positions).astype("<f8").tobytes()).hexdigest()
    stats.update(
        bonded_pass=sum(sum(loqi.check_mol_topology(m)) for m in out),
        stereo_pass=sum(stereo),
        stereo_scored=len(stereo),
        clashes=sum(sum(loqi.check_mol_clashes(m)) for m in out),
    )
    energies = None
    if args.relax_steps:
        result, stats["relax_ms"] = timed(
            lambda: loqi.relax_conformers(out, device=device, max_nstep=args.relax_steps, return_stats=True), device
        )
        out, energies, relaxation = result
        stats["relax_converged_fraction"] = relaxation.converged_fraction
    with tempfile.TemporaryDirectory() as directory:
        _, stats["export_ms"] = timed(
            lambda: loqi.write_conformers(out, Path(directory) / "result.sdf", energies=energies), device
        )
    return stats, positions


def compare(reference, positions):
    delta = np.vstack(positions) - np.vstack(reference)
    distances = []
    for a, b in zip(reference, positions, strict=True):
        i, j = np.triu_indices(len(a), k=1)
        distances.append(np.linalg.norm(a[i] - a[j], axis=1) - np.linalg.norm(b[i] - b[j], axis=1))
    return {
        "rms_displacement_angstrom": float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))),
        "max_component_angstrom": float(np.abs(delta).max()),
        "rms_pair_distance_change_angstrom": float(np.sqrt(np.mean(np.concatenate(distances) ** 2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.09)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--relax-steps", type=int, default=0, help="Optional AIMNet2 step cap, 0 skips relaxation")
    parser.add_argument("--profile", action="store_true", help="Include a separate host-side profile")
    group = parser.add_argument_group("custom matrix (with --matrix)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--matrix", action="store_true", help="Replace the fixed release panel with a Cartesian product")
    modes.add_argument("--throughput-panel", action="store_true", help="Compare six fixed 25-step GPU workloads")
    group.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    group.add_argument(
        "--layouts", nargs="+", choices=["uniform", "heterogeneous"], default=["uniform", "heterogeneous"]
    )
    group.add_argument("--counts", type=int, nargs="+", default=[1, 4, 16, 64])
    group.add_argument("--steps", type=int, nargs="+", default=[8, 15, 25])
    group.add_argument("--solvers", nargs="+", choices=["euler", "heun"], default=["euler", "heun"])
    panels = parser.add_argument_group("engine options (with --matrix or --throughput-panel)")
    panels.add_argument("--engines", nargs="+", choices=ENGINES)
    panels.add_argument("--max-cuda-graphs", type=int, default=DEFAULT_MAX_CUDA_GRAPHS)
    args = parser.parse_args()
    if args.engines is not None and not (args.matrix or args.throughput_panel):
        parser.error("--engines requires --matrix or --throughput-panel")
    if args.engines is None:
        args.engines = (
            ["bf16-triton", "graphs", "throughput"]
            if args.throughput_panel
            else [name for name in ENGINES if name != "throughput"]
        )
    if min(args.repeats, args.max_cuda_graphs, *args.steps, *args.counts) < 1 or args.relax_steps < 0:
        parser.error("Expected positive sampling parameters and a nonnegative relaxation limit")
    if args.matrix and set(args.solvers) == {"heun"} and set(args.engines) == {"pyg"}:
        parser.error("Heun requires a dense sampler")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("CUDA is required")
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must lie in (0, 1]")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, load_ms = timed(lambda: loqi.load_model(device=device, progress=False), device)
    report = {
        "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "triton", "rdkit", "torch-geometric")},
        "device": torch.cuda.get_device_name(device),
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "seed": args.seed,
        "memory_fraction": args.memory_fraction,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "excluded": "Legacy PyG does not implement Heun" if args.matrix else None,
        "model": model.name,
        "weights_sha256": sha256sum(model.checkpoint),
        "config_sha256": sha256sum(model.config_path),
        "load_ms": load_ms,
        "relax_steps": args.relax_steps,
        "cases": [],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for name, smiles, counts, steps, solver, cap, engines in cases(args):
        case = dict(panel=name, smiles=smiles, counts=counts, steps=steps, solver=solver, graph_cap=cap, results={})
        report["cases"].append(case)
        outputs = {}
        for engine in engines:
            stats, coords = measure(model, device, smiles, counts, steps, solver, cap, engine, args)
            case["results"][engine] = stats
            outputs[engine] = coords
            print(name, counts, steps, solver, engine, f"{stats['conf_per_s']:.2f} conf/s", flush=True)
        # Only the release panels include matched padding for graph/eager comparisons.
        if not args.matrix and not args.throughput_panel and name in ("small", "medium", "mixed"):
            case["bf16_vs_fp32"] = compare(outputs["fp32-triton"], outputs["bf16-triton"])
            case["graph_vs_eager"] = compare(outputs["bf16-triton"], outputs["graphs"])
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.matrix and not args.throughput_panel:
        panels = report["cases"][:3]
        for key in ("bonded_pass", "stereo_pass"):
            loss = sum(c["results"]["fp32-triton"][key] - c["results"]["bf16-triton"][key] for c in panels)
            if loss > 1:
                raise SystemExit(f"BF16 lost {loss} passes for {key}")
        if any(c["graph_vs_eager"]["max_component_angstrom"] > 1e-5 for c in panels):
            raise SystemExit("Graph/eager coordinate mismatch")


if __name__ == "__main__":
    main()
