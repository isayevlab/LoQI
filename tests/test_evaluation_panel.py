"""Controls for partition-independent, capped validation metrics."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from megalodon.metrics.conformer_evaluation_callback import ConformerEvaluationCallback
from megalodon.metrics.molecule_metrics_3d import Molecule3DMetrics, collect_geometry, compute_bond_lengths


def _molecule(smi):
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return mol


def test_missing_3d_support_is_not_perfect_agreement():
    mol = _molecule("CCO")
    stats = SimpleNamespace(bond_lengths=collect_geometry([mol], compute_bond_lengths), bond_angles={}, dihedrals={})
    metric = Molecule3DMetrics({"statistics": stats})
    for sample in ([], [_molecule("N#N")] * 2):
        result = metric(sample)
        assert np.isnan(result["bond_lengths"])
        assert result["bond_lengths_coverage"] == 0
    result = metric([mol, mol])
    assert result["bond_lengths"] == pytest.approx(0)
    assert result["bond_lengths_coverage"] == 1
    assert np.isnan(result["dihedrals"])


def test_panel_limit_uses_global_record_ids_even_with_unsorted_batches():
    from torch_geometric.data import Batch, Data

    callback = ConformerEvaluationCallback(max_molecules=2)
    module = Mock()
    batch = Batch.from_data_list([
        Data(mol=_molecule("C"), record_id=i, pos=torch.zeros(5, 3)) for i in (3, 0, 1)
    ])
    module.sample.return_value = {"x": batch.pos, "batch": batch.batch}
    callback.on_validation_batch_end(None, module, None, batch, 0)
    assert len(callback.molecules) == len(callback.reference_molecules) == 2
    batch.record_id = torch.tensor([4, 5, 6])
    callback.on_validation_batch_end(None, module, None, batch, 1)
    module.sample.assert_called_once()


def _check_epoch_losses(rank):
    """Exercise Lightning's actual epoch reducer without starting a second DDP job."""
    from lightning.pytorch.strategies import DDPStrategy
    from lightning.pytorch.trainer.connectors.logger_connector.result import _ResultCollection
    from torch_geometric.data import Batch, Data

    from megalodon.dynamics.utils import InterpolantLossFunction
    from megalodon.models.module import Graph3DInterpolantModel

    # Rank 0 has one graph with MSE 1. Rank 1 has two graphs with MSE 4.
    # The pooled mean is 3, unlike the rank mean (2.5) or truncated divisor (4.5).
    batch = Batch.from_data_list([Data(x=torch.zeros(2, 3)) for _ in range(rank + 1)])
    output = {"x_hat": torch.full_like(batch.x, rank + 1)}
    module = SimpleNamespace(
        global_variable="x", interpolants={"x": SimpleNamespace(loss_weight_t=torch.ones_like)},
        loss_functions={"x": InterpolantLossFunction()}, use_loss_clamps=False, loss_fn=None,
    )
    for stage in ("train", "val"):
        training = stage == "train"
        results = _ResultCollection(training=training)
        reduce = Mock(wraps=DDPStrategy().reduce)

        hook = "training_step" if training else "validation_step"
        module.log = partial(results.log, hook, on_step=training, on_epoch=not training, sync_dist_fn=reduce)
        Graph3DInterpolantModel.calculate_loss(module, batch, output, torch.ones(batch.num_graphs), stage)
        reduce.assert_not_called()
        if training:
            assert results.metrics(on_step=True)["log"]["train/loss"].item() == (rank + 1) ** 2
        metrics = results.metrics(on_step=False)["callback"]
        assert metrics[f"{stage}/loss_epoch"].item() == pytest.approx(3.0)
        if not training:
            assert metrics["val/x_loss"].item() == metrics["val/loss"].item() == pytest.approx(3.0)


def _rank_test(rank, path):
    torch.distributed.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        _check_epoch_losses(rank)
        # Model an unevenly sharded panel, then a rank without any observations.
        for left in ([0.0], []):
            callback = ConformerEvaluationCallback(compute_energy_metrics=False)
            for value in (left if rank == 0 else [10.0] * 3):
                mol = _molecule("CCO")
                mol.SetDoubleProp("measurement", value)
                callback.molecules.append(mol)
            callback.reference_molecules = list(callback.molecules)

            def evaluate(mols, refs, device):
                values = [mol.GetDoubleProp("measurement") for mol in mols]
                assert values == [ref.GetDoubleProp("measurement") for ref in refs]
                return {"mean": np.mean(values), "median": np.median(values)}

            callback.evaluate_molecules = evaluate
            module = Mock(device="cpu")
            with torch.inference_mode():
                callback.on_validation_epoch_end(None, module)
            metrics = module.log_dict.call_args.args[0]
            assert metrics["mean"] == (7.5 if left else 10.0)
            assert metrics["median"] == 10.0
        # Repeated dataset positions from distributed padding cannot bias scores.
        callback.record_ids = [2, 0] if rank == 0 else [1, 0]
        for i in callback.record_ids:
            mol = _molecule("CCO")
            mol.SetDoubleProp("measurement", float(i))
            callback.molecules.append(mol)
            callback.reference_molecules.append(mol)
        callback.on_validation_epoch_end(None, module)
        assert module.log_dict.call_args.args[0]["mean"] == 1.0
        callback.evaluate_molecules = Mock(side_effect=ValueError("bad panel"))
        with pytest.raises(RuntimeError, match="bad panel"):
            callback.on_validation_epoch_end(None, module)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo is unavailable")
def test_pooled_metrics_on_uneven_and_empty_ranks(tmp_path):
    torch.multiprocessing.spawn(_rank_test, args=(tmp_path / "rendezvous",), nprocs=2)


def test_undefined_angles_have_no_support():
    mol = _molecule("CCO")
    mol.GetConformer().SetPositions(np.zeros((mol.GetNumAtoms(), 3)))
    stats = SimpleNamespace(bond_lengths={}, bond_angles={(1, 1, 6, 1, 1): ([109.5], 1)}, dihedrals={})
    result = Molecule3DMetrics({"statistics": stats})([mol, mol])
    assert result["bond_angles_coverage"] == 0 and np.isnan(result["bond_angles"])
