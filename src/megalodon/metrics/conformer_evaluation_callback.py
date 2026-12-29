from copy import deepcopy

import numpy as np
import torch
from lightning import pytorch as pl
from rdkit import Chem

from megalodon.data.chemistry import FULL_ATOM_DECODER as full_atom_decoder
from megalodon.data.chemistry import FULL_ATOM_ENCODER as full_atom_encoder
from megalodon.metrics.molecule_metrics_3d import Molecule3DMetrics
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics, is_valid
from megalodon.metrics.preserved_stereo import StereoMetrics


def convert_coords_to_np(out):
    """
    Converts the output dictionary containing 'x' (coordinates) and 'batch' (molecule indices)
    into a list of NumPy arrays, where each entry represents coordinates for one molecule.

    Parameters:
        out (dict): Dictionary containing:
            - 'x' (torch.Tensor): Tensor of atomic coordinates (N, 3)
            - 'batch' (torch.Tensor): Tensor indicating molecule index for each atom

    Returns:
        List[np.ndarray]: List where each element is a NumPy array (M, 3) for a molecule.
    """
    coords_list = []

    x = out["x"].cpu().numpy()  # Convert tensor to NumPy (N, 3)
    batch = out["batch"].cpu().numpy()  # Convert tensor to NumPy (N,)

    unique_mols = np.unique(batch)  # Get unique molecule indices

    for mol_id in unique_mols:
        coords_list.append(x[batch == mol_id])  # Select coordinates for each molecule

    return coords_list


def write_coords_to_mol(mol, coord):
    """
    Embeds 3D coordinates into an RDKit molecule and assigns stereochemistry.
    """

    # Deserialize RDKit molecule
    rdkit_mol = Chem.Mol(mol)

    rdkit_mol.RemoveAllConformers()
    conf = Chem.Conformer(rdkit_mol.GetNumAtoms())

    coords = np.asarray(coord)

    conf.SetPositions(np.ascontiguousarray(coords, dtype=np.float64))

    rdkit_mol.AddConformer(conf)

    return rdkit_mol


class ConformerEvaluationCallback(pl.Callback):
    """Evaluate a bounded global panel of generated and reference pairs.

    The panel uses validation dataset positions before sharding. All metrics
    are calculated over the same panel and then shared with every rank.
    """

    def __init__(
            self,
            compute_3D_metrics=True,
            compute_energy_metrics=True,
            energy_metrics_args=None,
            compute_stereo_metrics=True,
            statistics=None,
            scale_coords=1.0,
            max_molecules=100,
            timesteps=100,
    ):
        super().__init__()
        self.full_atom_decoder = full_atom_decoder
        self.dataset_info = {
            "atom_decoder": full_atom_decoder,
            "atom_encoder": full_atom_encoder,
            "statistics": statistics,
        }
        self.scale_coords = 1.0 if scale_coords is None else scale_coords
        self.molecules = []
        self.reference_molecules = []
        self.record_ids = []
        self.max_molecules = max_molecules
        self.timesteps = timesteps
        self.compute_3D_metrics = compute_3D_metrics
        self.compute_energy_metrics = compute_energy_metrics
        self.energy_metrics_args = energy_metrics_args
        self.compute_stereo_metrics = compute_stereo_metrics
        self._cached_energy_metrics = None
        self._cached_energy_metrics_key = None

    def gather_default_values(self):
        """
        Gather default values for metrics when evaluation fails.

        Returns:
            Dict: Default values for each metric.
        """
        defaults = {}
        if self.compute_3D_metrics:
            defaults.update(Molecule3DMetrics.default_values())
        if self.compute_energy_metrics:
            opt_metrics = bool(self.energy_metrics_args.get("opt_metrics", False)) if self.energy_metrics_args else False
            defaults.update(MoleculeAIMNet2Metrics.empty_values(opt_metrics=opt_metrics, has_reference=True))
        return defaults

    def evaluate_molecules(self, molecules, reference_molecules, device, return_molecules=False):
        """
        Evaluate generated molecules on specified metrics.

        Args:
            trainer: PyTorch Lightning trainer instance.
            pl_module: PyTorch Lightning module instance.

        Returns:
            Dict: Results of the evaluation.
        """
        results = {}
        if return_molecules:
            results["molecules"] = deepcopy(molecules)
        if self.compute_3D_metrics:
            mol_3d_metrics = Molecule3DMetrics(
                self.dataset_info, device=device
            )
            mol_3d_res = mol_3d_metrics(molecules)
            results.update(mol_3d_res)

        if self.compute_energy_metrics:
            if reference_molecules is not None:
                assert len(molecules) == len(reference_molecules)
            valid_indices = [i for i, mol in enumerate(molecules) if is_valid(mol)]
            if valid_indices:
                cache_key = (
                    self.energy_metrics_args["model_path"],
                    self.energy_metrics_args["batchsize"],
                    self.energy_metrics_args["opt_metrics"],
                    str(device),
                )
                if self._cached_energy_metrics is None or self._cached_energy_metrics_key != cache_key:
                    self._cached_energy_metrics = MoleculeAIMNet2Metrics(
                        model_path=self.energy_metrics_args["model_path"],
                        batchsize=self.energy_metrics_args["batchsize"],
                        opt_metrics=self.energy_metrics_args["opt_metrics"],
                        opt_params=self.energy_metrics_args["opt_params"],
                        device=device,
                    )
                    self._cached_energy_metrics_key = cache_key
                else:
                    self._cached_energy_metrics.opt_params = self.energy_metrics_args["opt_params"] or {}
                energy_metrics = self._cached_energy_metrics
                references = ([reference_molecules[i] for i in valid_indices]
                              if reference_molecules is not None else None)
                energy_res = energy_metrics([molecules[i] for i in valid_indices],
                                            reference_molecules=references)
            else:
                # Do not even load AIMNet when no usable molecules remain.
                energy_res = MoleculeAIMNet2Metrics.empty_values(
                    self.energy_metrics_args["opt_metrics"], reference_molecules is not None)
            results.update(energy_res)

        if self.compute_stereo_metrics:
            stereo_res = StereoMetrics()(molecules, reference_molecules)
            results.update(stereo_res)
        return results

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        # The ID is assigned before sharding. A partial final batch must not
        # expand the requested panel or include padding from another rank.
        record_ids = getattr(batch, "record_id", None)
        if record_ids is None:
            remaining = self.max_molecules - len(self.molecules)
            selected = range(min(len(batch.mol), remaining))
        else:
            record_ids = record_ids.tolist()
            selected = [i for i, record_id in enumerate(record_ids) if record_id < self.max_molecules]
        if not selected:
            return
        batch.pos = None
        out = pl_module.sample(batch=batch, timesteps=self.timesteps, pre_format=False)
        out["x"] = self.scale_coords * out["x"]
        coords = convert_coords_to_np(out)
        for index in selected:
            reference = batch.mol[index]
            self.molecules.append(write_coords_to_mol(reference, coords[index]))
            self.reference_molecules.append(reference)
            if record_ids is not None:
                self.record_ids.append(record_ids[index])

    @torch.inference_mode(False)
    def _evaluate_panel(self, device):
        """Evaluate the bounded global panel once, including empty shards.

        Rank medians and distribution distances cannot be averaged. Gather
        double-precision RDKit records on rank zero and broadcast the resulting
        scalars so every checkpoint callback sees the same measurements.
        """
        dist = torch.distributed
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return self.evaluate_molecules(self.molecules, self.reference_molecules, device)

        flags = Chem.PropertyPickleOptions.AllProps | Chem.PropertyPickleOptions.CoordsAsDouble
        ids = self.record_ids or [None] * len(self.molecules)
        local = [(record_id, mol.ToBinary(flags), ref.ToBinary(flags))
                 for record_id, mol, ref in zip(ids, self.molecules, self.reference_molecules, strict=True)]
        shards = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(local, shards, dst=0)
        payload = [None, None]
        if shards is not None:
            try:
                # Other Lightning loaders may repeat records for distributed
                # padding. Keep the first occurrence of each dataset position.
                unique = {}
                for shard in shards:
                    for record_id, mol, ref in shard:
                        key = len(unique) if record_id is None else record_id
                        unique.setdefault(key, (mol, ref))
                pairs = [unique[key] for key in sorted(unique)[:self.max_molecules]]
                generated = [Chem.Mol(mol) for mol, _ in pairs]
                references = [Chem.Mol(ref) for _, ref in pairs]
                payload[0] = self.evaluate_molecules(generated, references, device)
            except Exception as exc:
                # No worker should wait indefinitely if the shared evaluation fails.
                payload[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(payload, src=0)
        if payload[1] is not None:
            raise RuntimeError(f"Distributed conformer evaluation failed: {payload[1]}")
        return payload[0]

    def on_validation_epoch_end(self, trainer, pl_module):
        try:
            results = self._evaluate_panel(pl_module.device)
        finally:
            self.molecules.clear()
            self.reference_molecules.clear()
            self.record_ids.clear()
        pl_module.log_dict(dict(sorted(results.items())), sync_dist=False)
