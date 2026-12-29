"""Checkpoint loading and conformer sampling."""

from __future__ import annotations

import inspect
import random
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from importlib.resources import files
from numbers import Integral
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
    validate_dense_size,
)
from loqi.registry import DEFAULT_MODEL, MODELS, checkpoint_path
from megalodon.data.batch_preprocessor import BatchPreProcessor
from megalodon.inference.runtime import inference_lock
from megalodon.metrics.conformer_evaluation_callback import convert_coords_to_np
from megalodon.models.module import Graph3DInterpolantModel

TARGET_MOLECULE_SIZE = 50
_MAX_SAMPLER_VARIANTS = 2
_DEFAULT_SEED = 42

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
    """Resolve an implicit CUDA index now so cached models stay on the chosen GPU."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved = torch.device(device)
    if resolved.type == "cuda" and resolved.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return resolved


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
    use_cuda_graphs: bool | None = None
    max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS
    use_triton: bool = True
    config_path: Path | None = None
    throughput: bool = False
    _fast_samplers: OrderedDict[tuple[str, bool, str, bool, bool, int, bool, bool], FastDenseSampler] = field(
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

    def clear_sampler_cache(self) -> None:
        """Release cached dense models and graph pools while retaining the checkpoint."""
        with inference_lock:
            self.clear_cuda_graphs()
            self._fast_samplers.clear()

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
        throughput: bool | None = None,
    ) -> FastDenseSampler | None:
        """Lazily build and cache a FastDenseSampler if the backbone is MegaFNV3Conf."""
        if not can_use_fast_dense_engine(self.model):
            return None
        prec = self.precision if precision is None else precision
        comp = self.compile_model if compile_model is None else bool(compile_model)
        cmode = self.compile_mode if compile_mode is None else str(compile_mode)
        cdyn = self.compile_dynamic if compile_dynamic is None else bool(compile_dynamic)
        compact = self.throughput if throughput is None else bool(throughput)
        graph_setting = self.use_cuda_graphs if use_cuda_graphs is None else use_cuda_graphs
        graphs = compact if graph_setting is None else bool(graph_setting)
        mgraphs = self.max_cuda_graphs if max_cuda_graphs is None else max(1, int(max_cuda_graphs))
        triton = self.use_triton if use_triton is None else bool(use_triton)
        if self.device.type != "cuda":
            comp = graphs = triton = compact = False
        if comp and compact:
            raise ValueError("throughput=True is incompatible with compile_model=True.")
        if not comp:
            cmode, cdyn = "default", True
        elif graphs:
            warnings.warn("torch.compile disables CUDA Graphs.", stacklevel=2)
        if not graphs or comp:
            graphs, mgraphs = False, DEFAULT_MAX_CUDA_GRAPHS
        key = (str(prec).lower(), comp, cmode, cdyn, graphs, mgraphs, triton, compact)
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
                throughput=compact,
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
    use_cuda_graphs: bool | None = None,
    max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS,
    use_triton: bool = True,
    throughput: bool = False,
) -> LoadedModel:
    """Load a registered model or a local checkpoint for inference.

    Registered checkpoints are downloaded and verified on first use. ``config`` may
    be a bundled name or a YAML path; it is required for unregistered checkpoint names.
    ``throughput=True`` defaults to compact CUDA batches and first-use graph capture.
    Explicit ``use_cuda_graphs=False`` disables capture even in throughput mode.
    """
    _positive_int(max_cuda_graphs, "max_cuda_graphs")
    if throughput and (not fast or compile_model):
        raise ValueError("throughput=True requires fast=True and compile_model=False.")
    name = str(name_or_path)
    ckpt = checkpoint_path(name, cache_dir=cache_dir, progress=progress)
    if config is None:
        key = name if name in MODELS else Path(name).stem
        if key not in MODELS:
            raise ValueError(
                f"No bundled config is associated with {name!r}; pass config='loqi.yaml', "
                "config='loqi_flow.yaml' or a path to a config YAML."
            )
        config = bundled_config_path(MODELS[key].config)
    config_path = Path(config)
    if not config_path.is_file():
        config_path = bundled_config_path(str(config))
    cfg = load_config(config_path)
    dev = resolve_device(device)

    preprocessor = BatchPreProcessor(cfg.data.aug_rotations, cfg.data.scale_coords)
    kwargs = {
        "loss_params": cfg.loss,
        "interpolant_params": cfg.interpolant,
        "sampling_params": cfg.sample,
        "batch_preprocessor": preprocessor,
        "inference_dtype": torch.float32,
    }
    if "weights_only" in inspect.signature(Graph3DInterpolantModel.load_from_checkpoint).parameters:
        kwargs["weights_only"] = False
    # Lightning constructs randomly initialized layers before restoring their weights.
    with inference_lock, _preserve_rng(dev):
        model = Graph3DInterpolantModel.load_from_checkpoint(str(ckpt), map_location=dev, **kwargs)
    model.batch_preprocessor = preprocessor
    model = model.to(dev).eval()
    return LoadedModel(
        model=model,
        config=cfg,
        name=name,
        checkpoint=Path(ckpt),
        config_path=config_path.resolve(),
        device=model.device,
        precision=precision,
        fast=fast,
        compile_model=compile_model,
        compile_mode=compile_mode,
        compile_dynamic=compile_dynamic,
        use_cuda_graphs=use_cuda_graphs,
        max_cuda_graphs=max_cuda_graphs,
        use_triton=use_triton,
        throughput=throughput,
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


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


@contextmanager
def _preserve_rng(device: torch.device, *, enabled: bool = True) -> Iterator[None]:
    """Fork only the requested CUDA device, without initializing every visible GPU."""
    if not enabled:
        yield
        return
    devices = [device] if device.type == "cuda" else []
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _sampling_context(sample):
    """Serialize inference while isolating seeded calls and global determinism settings."""
    @wraps(sample)
    def isolated(*args, **kwargs):
        model = kwargs.get("model")
        device = model.device if isinstance(model, LoadedModel) else resolve_device(kwargs.get("device"))
        seed = kwargs.get("seed", _DEFAULT_SEED)
        with inference_lock, _preserve_rng(device, enabled=seed is not None):
            mode = torch.get_deterministic_debug_mode()
            try:
                if seed is not None:
                    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
                        raise ValueError("seed must be an integer from 0 to 2**32 - 1 or None.")
                    # Model loading forks these streams again so random layer
                    # initialization never changes the sampling starting point.
                    random.seed(int(seed))
                    np.random.seed(int(seed))
                    torch.random.default_generator.manual_seed(int(seed))
                    if device.type == "cuda":
                        with torch.cuda.device(device):
                            torch.cuda.manual_seed(int(seed))
                seed_everything(None, deterministic=kwargs.get("deterministic", False))
                # Precision is controlled by the sampler. An enclosing AMP
                # context would also downcast operations promised as FP32.
                with torch.autocast(device.type, enabled=False):
                    return sample(*args, **kwargs)
            finally:
                if torch.get_deterministic_debug_mode() != mode:
                    torch.set_deterministic_debug_mode(mode)

    return isolated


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
        with torch.autocast(model.device.type, enabled=False):
            sample = model.sample(batch=batch, timesteps=steps, pre_format=True)
        scale_coords = loaded.config.data.get("scale_coords", 1.0)
        if scale_coords is not None and float(scale_coords) != 1.0:
            sample["x"] = sample["x"] * float(scale_coords)
        yield batch, convert_coords_to_np(sample)


@_sampling_context
def generate_conformers(
    smiles: str | Chem.Mol | Iterable[str | Chem.Mol],
    n_conformers: int | Sequence[int] = 10,
    *,
    model: str | Path | LoadedModel = DEFAULT_MODEL,
    device: str | torch.device | None = None,
    config: str | Path | None = None,
    cache_dir: str | Path | None = None,
    progress: bool = True,
    seed: int | None = _DEFAULT_SEED,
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
    throughput: bool | None = None,
    solver: str = "euler",
    on_batch: Callable[[int, int, int], None] | None = None,
) -> list[Chem.Mol]:
    """Sample conformers and return one RDKit molecule per input SMILES/Mol, in input order.

    Supports both single SMILES (or an RDKit ``Chem.Mol``) and arbitrary heterogeneous
    batches with different atom counts. ``n_conformers`` may be an integer or a per-item
    sequence.

    Each result contains up to ``n_conformers`` conformers with consecutive IDs.
    Non-finite samples are omitted and counted in the ``loqi_failed`` property.
    Seeded requests preserve the caller's random streams. With ``seed=None``
    the current random streams advance normally. Keep execution settings,
    input order and batch layout fixed for repeatable sampling.
    Hydrogens are explicit unless ``add_hs=False``. Invalid inputs raise ``ValueError``.
    All molecule sizes use the neural model; there is no RDKit fallback.
    ``c_chirality=True`` restricts R/S conditioning to four-neighbor carbon
    centers for legacy checkpoints; E/Z conditioning and input stereo are unchanged.

    ``model`` accepts a registry name, checkpoint path, or ``LoadedModel``. ``device``,
    ``config``, and ``cache_dir`` apply when loading a model. Reuse a loaded model for
    repeated calls.

    ``fast=True`` (default) uses the dense padded-bucket GPU engine (with BF16 GEMMs
    and fused Triton XEGNNK on Ampere+ GPUs, falling back automatically to FP32/PyTorch
    on CPU). On CUDA, ``throughput=True`` combines small batches and captures
    the denoiser on first use. Changed batch shapes can change seeded samples.
    Pass ``use_cuda_graphs=False`` to use the same packing without capture.
    """
    if solver not in {"euler", "heun"}:
        raise ValueError(f"Unsupported solver {solver!r}; expected 'euler' or 'heun'.")
    items = [smiles] if isinstance(smiles, (str, Chem.Mol)) else list(smiles)
    if not items:
        return []
    for key, value in (("steps", steps), ("batch_atoms", batch_atoms), ("max_cuda_graphs", max_cuda_graphs)):
        if value is not None:
            _positive_int(value, key)
    if isinstance(n_conformers, Integral):
        n_confs_per_mol: int | list[int] = _positive_int(n_conformers, "n_conformers")
    else:
        try:
            n_confs_per_mol = [_positive_int(c, "n_conformers") for c in n_conformers]
        except TypeError as exc:
            raise ValueError("n_conformers must be an integer or sequence of integers.") from exc
        if len(n_confs_per_mol) != len(items):
            raise ValueError("n_conformers sequence length must match the number of input SMILES.")

    fast_requested = fast if fast is not None else getattr(model, "fast", True)
    throughput_requested = getattr(model, "throughput", False) if throughput is None else throughput
    compile_requested = getattr(model, "compile_model", False) if compile_model is None else compile_model
    if throughput_requested and (not fast_requested or compile_requested):
        raise ValueError("throughput=True requires fast=True and compile_model=False.")
    with featurize.legacy_stereo_perception():
        mols: list[Chem.Mol] = []
        for item in items:
            if isinstance(item, Chem.Mol):
                mols.append(featurize.prepare_rdkit_molecule(item, add_hs=add_hs))
            else:
                mols.append(featurize.prepare_molecule(item, add_hs=add_hs)[0])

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
    fast_sampler = (
        loaded.get_fast_sampler(
            precision=precision,
            compile_model=compile_model,
            compile_mode=compile_mode,
            compile_dynamic=compile_dynamic,
            use_cuda_graphs=use_cuda_graphs,
            max_cuda_graphs=max_cuda_graphs,
            use_triton=use_triton,
            throughput=throughput,
        )
        if fast_requested
        else None
    )

    if solver == "heun" and (fast_sampler is None or not loaded.is_flow_model):
        warnings.warn(
            "solver='heun' is only used by the fast engine with flow-matching checkpoints; "
            "falling back to standard stepping.",
            UserWarning,
            stacklevel=2,
        )
        solver = "euler"

    if batch_atoms is None:
        reference_batch_size = loaded.default_batch_size
    else:
        reference_batch_size = max(1, int(batch_atoms) // TARGET_MOLECULE_SIZE)

    coords_per_mol: list[list[np.ndarray]] = [[] for _ in mols]
    n_failed = [0] * len(mols)

    effective_steps = loaded.default_steps if steps is None else int(steps)
    if fast_sampler is not None:
        # Only the dense engine pads graphs. Validate the actual bucket width
        # before constructing quadratic adjacency matrices for this request.
        edge_budget = int(batch_atoms) * TARGET_MOLECULE_SIZE if batch_atoms is not None else DEFAULT_EDGE_BUDGET
        use_buckets = (fast_sampler.compile_model or fast_sampler.use_cuda_graphs) and not fast_sampler.throughput
        for mol in mols:
            validate_dense_size(mol.GetNumAtoms(), edge_budget=edge_budget, use_buckets=use_buckets)
        with featurize.legacy_stereo_perception():
            unique_data_list = featurize.mols_to_data_list(
                mols, 1, use_3d_input=False, use_stereo_bonds=use_stereo_bonds, c_chirality=c_chirality
            )
        preserve_stereo = bool(getattr(loaded.model.batch_preprocessor, "preserve_stereo_edges", False))
        unique_graphs = [
            data_to_dense_graph(
                d,
                mol_idx=int(d.mol_idx),
                charge_offset=fast_sampler.charge_offset,
                preserve_stereo_edges=preserve_stereo,
                edge_budget=edge_budget,
                use_buckets=use_buckets,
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

    engine = "legacy"
    if fast_sampler is not None:
        engine = "dense_triton" if fast_sampler.dense_net.use_triton else "dense"
    dtype = fast_sampler.compute_dtype if fast_sampler is not None else torch.float32
    results = []
    for mol, coords, failed in zip(mols, coords_per_mol, n_failed, strict=True):
        out = featurize.conformers_to_mol(mol, coords)
        out.SetIntProp("loqi_failed", failed)
        out.SetProp("loqi_generator", "loqi")
        out.SetProp("loqi_engine", engine)
        out.SetBoolProp("loqi_throughput", bool(fast_sampler and fast_sampler.throughput))
        out.SetProp("loqi_precision", "bf16" if dtype == torch.bfloat16 else "fp32")
        out.SetProp("loqi_solver", solver if loaded.is_flow_model else "diffusion")
        out.SetIntProp("loqi_steps", effective_steps)
        out.SetProp("loqi_device", str(loaded.device))
        if loaded.config_path is not None:
            out.SetProp("loqi_config", loaded.config_path.name)
        results.append(out)
    return results
