"""Checkpoint loading and conformer sampling."""

from __future__ import annotations

import inspect
import random
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from rdkit import Chem
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from loqi import featurize
from loqi.fast_inference import (
    DEFAULT_EDGE_BUDGET,
    DEFAULT_MAX_CUDA_GRAPHS,
    FastDenseSampler,
    can_use_fast_dense_engine,
    data_to_dense_graph,
)
from loqi.registry import DEFAULT_MODEL, MODELS, checkpoint_path
from megalodon.data.batch_preprocessor import BatchPreProcessor
from megalodon.inference.runtime import inference_lock
from megalodon.metrics.conformer_evaluation_callback import convert_coords_to_np
from megalodon.models.module import Graph3DInterpolantModel

TARGET_MOLECULE_SIZE = 50
_MAX_SAMPLER_VARIANTS = 2

__all__ = [
    "TARGET_MOLECULE_SIZE",
    "LoadedModel",
    "generate_conformers",
    "iter_sampled_batches",
    "load_config",
    "load_model",
    "resolve_device",
    "seed_everything",
]


def bundled_config_path(name: str) -> Path:
    """Locate a YAML configuration in the installed package."""
    return Path(str(files("loqi").joinpath("configs", name)))


def load_config(name_or_path: str | Path) -> DictConfig:
    """Read a bundled configuration or a YAML file.

    Disable the node-count prior because conformer sampling supplies a molecular graph.
    """
    path = Path(name_or_path)
    if not path.is_file():
        path = bundled_config_path(str(name_or_path))
    if not path.is_file():
        bundled = sorted(entry.config for entry in MODELS.values())
        raise FileNotFoundError(f"Config {str(name_or_path)!r} not found; pass a YAML path or one of {bundled}.")
    cfg = OmegaConf.load(path)
    OmegaConf.update(cfg, "sample.node_distribution", None, force_add=True)
    return cfg


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Use the requested device, or select CUDA when available and CPU otherwise."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class LoadedModel:
    """A loaded model with its configuration, checkpoint path, and device."""

    model: Graph3DInterpolantModel
    config: DictConfig
    name: str
    checkpoint: Path
    device: torch.device
    precision: str = "auto"
    fast: bool = True
    compile_model: bool = False
    compile_mode: str = "default"
    compile_dynamic: bool = True
    use_cuda_graphs: bool = False
    max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS
    use_triton: bool = True
    _fast_samplers: OrderedDict[tuple[str, bool, str, bool, bool, int, bool], FastDenseSampler] = field(
        default_factory=OrderedDict, repr=False
    )

    @property
    def default_steps(self) -> int:
        """Return the configured sampling step count."""
        return int(self.config.interpolant.timesteps)

    @property
    def default_batch_size(self) -> int:
        """Return the configured batch size at the reference molecule size."""
        data = self.config.data
        return int(data.get("inference_batch_size", data.get("batch_size", 32)))

    @property
    def is_flow_model(self) -> bool:
        """Return True for continuous flow-matching checkpoints, False for discrete diffusion."""
        x_interp = self.model.interpolants["x"] if "x" in getattr(self.model, "interpolants", {}) else None
        if x_interp is not None:
            return not hasattr(x_interp, "diffusion_type")
        return str(self.config.interpolant.get("type", "")).lower() != "diffusion"

    def clear_cuda_graphs(self) -> None:
        """Release cached CUDA graphs on any attached fast samplers."""
        with inference_lock:
            for sampler in self._fast_samplers.values():
                sampler.clear_cuda_graphs()

    def get_fast_sampler(
        self,
        *,
        precision: str | None = None,
        compile_model: bool | None = None,
        compile_mode: str | None = None,
        compile_dynamic: bool | None = None,
        use_cuda_graphs: bool | None = None,
        max_cuda_graphs: int | None = None,
        use_triton: bool | None = None,
    ) -> FastDenseSampler | None:
        """Lazily build and cache a FastDenseSampler if the backbone is MegaFNV3Conf."""
        if not can_use_fast_dense_engine(self.model):
            return None
        prec = self.precision if precision is None else precision
        comp = self.compile_model if compile_model is None else bool(compile_model)
        cmode = self.compile_mode if compile_mode is None else str(compile_mode)
        cdyn = self.compile_dynamic if compile_dynamic is None else bool(compile_dynamic)
        graphs = self.use_cuda_graphs if use_cuda_graphs is None else bool(use_cuda_graphs)
        mgraphs = self.max_cuda_graphs if max_cuda_graphs is None else max(1, int(max_cuda_graphs))
        triton = self.use_triton if use_triton is None else bool(use_triton)
        if self.device.type != "cuda":
            comp = graphs = triton = False
        if not comp:
            cmode, cdyn = "default", True
        elif graphs:
            warnings.warn("torch.compile disables CUDA Graphs.", stacklevel=2)
        if not graphs or comp:
            graphs, mgraphs = False, DEFAULT_MAX_CUDA_GRAPHS
        key = (str(prec).lower(), comp, cmode, cdyn, graphs, mgraphs, triton)
        with inference_lock:
            if key in self._fast_samplers:
                self._fast_samplers.move_to_end(key)
                return self._fast_samplers[key]
            if len(self._fast_samplers) >= _MAX_SAMPLER_VARIANTS:
                self._fast_samplers.popitem(last=False)
            scale_coords = float(self.config.data.get("scale_coords", 1.0) or 1.0)
            sampler = FastDenseSampler(
                self.model,
                precision=prec,
                compile_model=comp,
                compile_mode=cmode,
                compile_dynamic=cdyn,
                use_cuda_graphs=graphs,
                max_cuda_graphs=mgraphs,
                use_triton=triton,
                scale_coords=scale_coords,
            )
            self._fast_samplers[key] = sampler
        return sampler


def load_model(
    name_or_path: str | Path = DEFAULT_MODEL,
    *,
    device: str | torch.device | None = None,
    cache_dir: str | Path | None = None,
    config: str | Path | None = None,
    progress: bool = True,
    precision: str = "auto",
    fast: bool = True,
    compile_model: bool = False,
    compile_mode: str = "default",
    compile_dynamic: bool = True,
    use_cuda_graphs: bool = False,
    max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS,
    use_triton: bool = True,
) -> LoadedModel:
    """Load a registered model or a local checkpoint for inference.

    Registered checkpoints are downloaded and verified on first use. ``config`` may
    be a bundled name or a YAML path; it is required for unregistered checkpoint names.
    """
    name = str(name_or_path)
    ckpt = checkpoint_path(name, cache_dir=cache_dir, progress=progress)
    if config is None:
        key = name if name in MODELS else Path(name).stem
        if key not in MODELS:
            raise ValueError(
                f"No bundled config is associated with {name!r}; pass config='loqi.yaml', "
                "config='loqi_flow.yaml' or a path to a config YAML."
            )
        config = MODELS[key].config
    cfg = load_config(config)
    dev = resolve_device(device)

    preprocessor = BatchPreProcessor(cfg.data.aug_rotations, cfg.data.scale_coords)
    kwargs = {
        "loss_params": cfg.loss,
        "interpolant_params": cfg.interpolant,
        "sampling_params": cfg.sample,
        "batch_preprocessor": preprocessor,
    }
    if "weights_only" in inspect.signature(Graph3DInterpolantModel.load_from_checkpoint).parameters:
        kwargs["weights_only"] = False
    # Lightning constructs randomly initialized layers before restoring their weights.
    with inference_lock:
        model = Graph3DInterpolantModel.load_from_checkpoint(str(ckpt), map_location=dev, **kwargs)
    model.batch_preprocessor = preprocessor
    model = model.to(dev).eval()
    return LoadedModel(
        model=model,
        config=cfg,
        name=name,
        checkpoint=Path(ckpt),
        device=dev,
        precision=precision,
        fast=fast,
        compile_model=compile_model,
        compile_mode=compile_mode,
        compile_dynamic=compile_dynamic,
        use_cuda_graphs=use_cuda_graphs,
        max_cuda_graphs=max_cuda_graphs,
        use_triton=use_triton,
    )


def seed_everything(seed: int | None, *, deterministic: bool = False) -> None:
    """Set the RNGs when a seed is supplied and optionally enable deterministic algorithms."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    if deterministic and not torch.are_deterministic_algorithms_enabled():
        torch.use_deterministic_algorithms(True, warn_only=True)


@contextmanager
def _sampling_context() -> Iterator[None]:
    """Serialize seeding through graph replay and restore the caller's determinism policy."""
    with inference_lock:
        mode = torch.get_deterministic_debug_mode()
        try:
            yield
        finally:
            if torch.get_deterministic_debug_mode() != mode:
                torch.set_deterministic_debug_mode(mode)


def iter_sampled_batches(
    loaded: LoadedModel,
    loader: DataLoader,
    *,
    steps: int | None = None,
) -> Iterator[tuple[Batch, list[np.ndarray]]]:
    """Yield each graph batch and its sampled coordinate arrays in batch order.

    Each molecule has an ``(n_atoms, 3)`` array. ``steps`` defaults to the model configuration.
    """
    if loaded is None:
        raise ValueError("A model is required for neural sampling")
    steps = loaded.default_steps if steps is None else int(steps)
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    if not loaded.is_flow_model and steps != loaded.default_steps:
        raise ValueError(
            f"Discrete diffusion checkpoints require steps={loaded.default_steps} (got {steps})."
        )
    model = loaded.model
    for batch in loader:
        if model is None:
            raise ValueError("A model is required for neural sampling")
        for mol in batch.mol:
            mol.SetProp("loqi_generator", "loqi")
        batch = batch.to(model.device)
        sample = model.sample(batch=batch, timesteps=steps, pre_format=True)
        scale_coords = loaded.config.data.get("scale_coords", 1.0)
        if scale_coords is not None and float(scale_coords) != 1.0:
            sample["x"] = sample["x"] * float(scale_coords)
        yield batch, convert_coords_to_np(sample)


@_sampling_context()
def generate_conformers(
    smiles: str | Chem.Mol | Iterable[str | Chem.Mol],
    n_conformers: int | Sequence[int] = 10,
    *,
    model: str | Path | LoadedModel = DEFAULT_MODEL,
    device: str | torch.device | None = None,
    config: str | Path | None = None,
    cache_dir: str | Path | None = None,
    progress: bool = True,
    seed: int | None = 42,
    deterministic: bool = False,
    steps: int | None = None,
    add_hs: bool = True,
    batch_atoms: int | None = None,
    c_chirality: bool = False,
    use_stereo_bonds: bool = True,
    fast: bool | None = None,
    precision: str | None = None,
    compile_model: bool | None = None,
    compile_mode: str | None = None,
    compile_dynamic: bool | None = None,
    use_cuda_graphs: bool | None = None,
    max_cuda_graphs: int | None = None,
    use_triton: bool | None = None,
    solver: str = "euler",
    on_batch: Callable[[int, int, int], None] | None = None,
) -> list[Chem.Mol]:
    """Sample conformers and return one RDKit molecule per input SMILES/Mol, in input order.

    Supports both single SMILES (or an RDKit ``Chem.Mol``) and arbitrary heterogeneous
    batches with different atom counts. ``n_conformers`` may be an integer or a per-item
    sequence.

    Each result contains up to ``n_conformers`` conformers with consecutive IDs.
    Non-finite samples are omitted and counted in the ``loqi_failed`` property.
    Hydrogens are explicit unless ``add_hs=False``. Invalid inputs raise ``ValueError``.
    All molecule sizes use the neural model; there is no RDKit fallback.
    ``c_chirality=True`` restricts R/S conditioning to four-neighbor carbon
    centers for legacy checkpoints; E/Z conditioning and input stereo are unchanged.

    ``model`` accepts a registry name, checkpoint path, or ``LoadedModel``. ``device``,
    ``config``, and ``cache_dir`` apply when loading a model. Reuse a loaded model for
    repeated calls.

    ``fast=True`` (default) uses the dense padded-bucket GPU engine (with BF16 GEMMs
    and fused Triton XEGNNK on Ampere+ GPUs, falling back automatically to FP32/PyTorch
    on CPU). Set ``compile_model=True`` or ``use_cuda_graphs=True`` for peak throughput.
    """
    if solver not in {"euler", "heun"}:
        raise ValueError(f"Unsupported solver {solver!r}; expected 'euler' or 'heun'.")
    items = [smiles] if isinstance(smiles, (str, Chem.Mol)) else list(smiles)
    if not items:
        return []
    if isinstance(n_conformers, int):
        if n_conformers < 1:
            raise ValueError("n_conformers must be at least 1.")
        n_confs_per_mol: int | list[int] = int(n_conformers)
    else:
        n_confs_list = [int(c) for c in n_conformers]
        if len(n_confs_list) != len(items):
            raise ValueError("n_conformers sequence length must match the number of input SMILES.")
        if any(c < 1 for c in n_confs_list):
            raise ValueError("All entries in n_conformers must be at least 1.")
        n_confs_per_mol = n_confs_list

    seed_everything(seed, deterministic=deterministic)

    with featurize.legacy_stereo_perception():
        mols: list[Chem.Mol] = []
        for item in items:
            if isinstance(item, Chem.Mol):
                mols.append(featurize.prepare_rdkit_molecule(item, add_hs=add_hs))
            else:
                mols.append(featurize.prepare_molecule(item, add_hs=add_hs)[0])
        unique_data_list = featurize.mols_to_data_list(
            mols, 1, use_3d_input=False, use_stereo_bonds=use_stereo_bonds, c_chirality=c_chirality
        )

    loaded = (
        model
        if isinstance(model, LoadedModel)
        else load_model(
            model,
            device=device,
            config=config,
            cache_dir=cache_dir,
            progress=progress,
        )
    )
    use_fast = loaded.fast if fast is None else bool(fast)
    fast_sampler = (
        loaded.get_fast_sampler(
            precision=precision,
            compile_model=compile_model,
            compile_mode=compile_mode,
            compile_dynamic=compile_dynamic,
            use_cuda_graphs=use_cuda_graphs,
            max_cuda_graphs=max_cuda_graphs,
            use_triton=use_triton,
        )
        if use_fast
        else None
    )

    if solver == "heun" and (fast_sampler is None or not loaded.is_flow_model):
        warnings.warn(
            "solver='heun' is only used by the fast engine with flow-matching checkpoints; "
            "falling back to standard stepping.",
            UserWarning,
            stacklevel=2,
        )

    if batch_atoms is None:
        reference_batch_size = loaded.default_batch_size
    else:
        reference_batch_size = max(1, int(batch_atoms) // TARGET_MOLECULE_SIZE)

    coords_per_mol: list[list[np.ndarray]] = [[] for _ in mols]
    n_failed = [0] * len(mols)

    if fast_sampler is not None:
        effective_steps = loaded.default_steps if steps is None else int(steps)
        edge_budget = (
            max(1, int(batch_atoms) * TARGET_MOLECULE_SIZE)
            if batch_atoms is not None
            else DEFAULT_EDGE_BUDGET
        )
        preserve_stereo = bool(getattr(loaded.model.batch_preprocessor, "preserve_stereo_edges", False))
        unique_graphs = [
            data_to_dense_graph(
                d,
                mol_idx=int(d.mol_idx),
                charge_offset=fast_sampler.charge_offset,
                preserve_stereo_edges=preserve_stereo,
            )
            for d in unique_data_list
        ]
        grouped = fast_sampler.sample_graphs(
            unique_graphs,
            n_confs_per_mol,
            timesteps=effective_steps,
            edge_budget=edge_budget,
            solver=solver,
            on_batch=on_batch,
        )
        for mol_idx, coords_list in grouped.items():
            for coords in coords_list:
                if np.isfinite(coords).all():
                    coords_per_mol[mol_idx].append(coords)
                else:
                    n_failed[mol_idx] += 1
    else:
        # Legacy PyG DataLoader fallback (e.g., fast=False or non-MegaFNV3Conf backbone).
        if isinstance(n_confs_per_mol, int):
            with featurize.legacy_stereo_perception():
                data_list = featurize.mols_to_data_list(
                    mols,
                    n_confs_per_mol,
                    use_3d_input=False,
                    use_stereo_bonds=use_stereo_bonds,
                    c_chirality=c_chirality,
                )
        else:
            data_list = []
            with featurize.legacy_stereo_perception():
                for mol_idx, (mol, count) in enumerate(zip(mols, n_confs_per_mol, strict=True)):
                    sub = featurize.mols_to_data_list(
                        [mol],
                        count,
                        use_3d_input=False,
                        use_stereo_bonds=use_stereo_bonds,
                        c_chirality=c_chirality,
                    )
                    for item in sub:
                        item.mol_idx = mol_idx
                    data_list.extend(sub)
        loader = featurize.build_sampling_loader(
            data_list,
            reference_batch_size,
            atom_aware_batching=True,
            shuffle=False,
            target_molecule_size=TARGET_MOLECULE_SIZE,
        )
        # AdaptiveBatchSampler.__len__ is an upper bound. This loader never shuffles.
        total_batches = sum(1 for _ in loader.batch_sampler) if on_batch is not None else 0
        for batch_idx, (batch, coords_list) in enumerate(iter_sampled_batches(loaded, loader, steps=steps), start=1):
            for mol_idx, coords in zip(batch.mol_idx.tolist(), coords_list, strict=True):
                if np.isfinite(coords).all():
                    coords_per_mol[mol_idx].append(coords)
                else:
                    n_failed[mol_idx] += 1
            if on_batch is not None:
                on_batch(batch_idx, total_batches, len(coords_list))

    results = []
    for mol, coords, failed in zip(mols, coords_per_mol, n_failed, strict=True):
        out = featurize.conformers_to_mol(mol, coords)
        out.SetIntProp("loqi_failed", failed)
        out.SetProp("loqi_generator", "loqi")
        results.append(out)
    return results
