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


def mean_available_metrics(metrics, device):
    """Average observed rank-level metrics, excluding empty-rank NaNs.

    Every rank must supply the same keys, including unavailable measurements.
    If no rank observed a metric, retain NaN instead of reporting a false zero.
    """
    if not metrics or not torch.distributed.is_initialized():
        return metrics
    keys = sorted(metrics)
    values = torch.tensor([metrics[key] for key in keys], device=device, dtype=torch.float64)
    available = torch.isfinite(values)
    totals = torch.stack((torch.where(available, values, 0.0), available.to(values.dtype)))
    torch.distributed.all_reduce(totals)
    means = totals[0] / totals[1]
    return dict(zip(keys, means.tolist()))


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

    for i in range(rdkit_mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(coords[i][0]), float(coords[i][1]), float(coords[i][2])))

    rdkit_mol.AddConformer(conf)

    return rdkit_mol


class ConformerEvaluationCallback(pl.Callback):
    """
    Callback for evaluating generated molecules on various metrics.

    Args:
        n_graphs (int): Number of molecules to generate for evaluation.
        batch_size (int): Batch size for molecule generation.
        timesteps (Optional[int]): Number of timesteps for sampling.
        train_smiles (Optional[List[str]]): Training dataset SMILES strings for calculating similarity and novelty.
        statistics (Optional[Dict]): Precomputed dataset statistics.
        compute_2D_metrics (bool): Whether to compute 2D metrics.
        compute_3D_metrics (bool): Whether to compute 3D metrics.
        compute_dihedrals (bool): Whether to compute dihedral angles in 3D metrics.
        compute_train_data_metrics (bool): Whether to compute train data metrics (similarity and novelty).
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
            streo_metrics = StereoMetrics()
            stereo_res = streo_metrics(molecules, reference_molecules)
            results.update(stereo_res)
        return results

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
            dataloader_idx=0):
        if len(self.molecules) < self.max_molecules:
            batch.pos = None
            out = pl_module.sample(batch=batch, timesteps=self.timesteps, pre_format=False)
            out["x"] = self.scale_coords * out["x"]
            coords_list = convert_coords_to_np(out)
            molecules = [write_coords_to_mol(mol, coord) for mol, coord in
                         zip(batch["mol"], coords_list)]
            self.molecules.extend(molecules)
            self.reference_molecules.extend(batch["mol"])

    def on_validation_epoch_end(self, trainer, pl_module):
        """
        Called at the end of the validation epoch to evaluate molecules and log metrics.

        Args:
            trainer: PyTorch Lightning trainer instance.
            pl_module: PyTorch Lightning module instance.
        """
        results = self.evaluate_molecules(self.molecules, self.reference_molecules,
                                          pl_module.device)
        if self.compute_energy_metrics:
            energy_keys = MoleculeAIMNet2Metrics.empty_values(
                self.energy_metrics_args["opt_metrics"], True)
            results.update(mean_available_metrics(
                {key: results[key] for key in energy_keys}, pl_module.device))
        self.molecules = []
        self.reference_molecules = []
        # Empty and populated evaluations can insert identical keys in different
        # orders. Lightning reduces each logged value separately: order must match.
        pl_module.log_dict(dict(sorted(results.items())), sync_dist=True)
