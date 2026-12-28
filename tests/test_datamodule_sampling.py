"""Ensure size-tail weighting is restricted to the training loader."""

import torch
from torch.utils.data import RandomSampler, SequentialSampler
from torch_geometric.data import Data

from megalodon.data.molecule_datamodule import MoleculeDataModule
from megalodon.data.size_sampler import SizeTailSampler


def _module():
    module = MoleculeDataModule.__new__(MoleculeDataModule)
    module.data_loader_type = "midi"
    module.train_size_sampling = {
        "small_max_nodes": 10,
        "small_factor": 5,
        "large_min_nodes": 110,
        "large_factor": 5,
        "seed": 42,
    }
    module.sampler_kwargs = {}
    module.pin_memory = False
    return module


def test_only_training_loader_uses_size_tail_sampler():
    dataset = [Data(x=torch.zeros((size, 1))) for size in (5, 50, 120)]
    module = _module()

    train_loader = module._create_dataloader(dataset, batch_size=16, shuffle=True, is_train=True)
    val_loader = module._create_dataloader(dataset, batch_size=16, shuffle=True)
    test_loader = module._create_dataloader(dataset, batch_size=16, shuffle=False)

    assert isinstance(train_loader.batch_sampler.sampler, SizeTailSampler)
    assert isinstance(val_loader.batch_sampler.sampler, RandomSampler)
    assert isinstance(test_loader.batch_sampler.sampler, SequentialSampler)
    assert len(train_loader.batch_sampler.sampler) == 11
    assert len(val_loader.batch_sampler.sampler) == len(test_loader.batch_sampler.sampler) == 3


def test_training_sampler_uses_distributed_rank(monkeypatch):
    dataset = [Data(x=torch.zeros((size, 1))) for size in (5, 50, 120)]
    module = _module()
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    loader = module._create_dataloader(
        dataset, batch_size=16, shuffle=True, is_train=True
    )

    assert isinstance(loader.batch_sampler.sampler, SizeTailSampler)
    assert loader.batch_sampler.sampler.num_replicas == 2
    assert loader.batch_sampler.sampler.rank == 1
    assert len(loader.batch_sampler.sampler) == 6


def test_disabled_tail_sampling_returns_to_normal_shuffle():
    dataset = [Data(x=torch.zeros((size, 1))) for size in (5, 50, 120)]
    module = _module()
    module.train_size_sampling = {}

    loader = module._create_dataloader(dataset, batch_size=16, shuffle=True, is_train=True)

    assert isinstance(loader.batch_sampler.sampler, RandomSampler)
    assert not isinstance(loader.batch_sampler.sampler, SizeTailSampler)
    assert len(loader.batch_sampler.sampler) == len(dataset)
    assert sorted(loader.batch_sampler.sampler) == [0, 1, 2]


def _graphs(sizes):
    return [Data(x=torch.zeros((n, 1)), record_id=i) for i, n in enumerate(sizes)]


def _observed(loader):
    return [int(i) for batch in loader for i in batch.record_id]


def test_evaluation_is_lossless_stable_and_within_budget():
    module = _module()
    module.inference_batch_size = 150
    module.val_dataset = module.test_dataset = _graphs([10, 25, 50, 110] * 150)
    for loader in (module.val_dataloader(), module.test_dataloader(), module.predict_dataloader()):
        assert _observed(loader) == _observed(loader) == list(range(600))
        for batch in loader:
            width = int(batch.ptr.diff().max())
            assert batch.num_graphs <= max(1, int(150 * (20 / width) ** 2))


def test_tail_multiplicity_reaches_the_model():
    from collections import Counter

    for size, factor in [(10, 5), (25, 1), (50, 1), (110, 5)]:
        data = _graphs([size] * 150)
        loader = _module()._create_dataloader(data, batch_size=150, shuffle=True, is_train=True)
        assert Counter(_observed(loader)) == Counter({i: factor for i in range(150)})
        assert len(loader) == sum(1 for _ in loader)


def test_rank_sharding_handles_mixed_sizes_and_incomplete_batches(monkeypatch):
    from collections import Counter

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 3)
    dataset = _graphs([6, 25, 42, 110, 48] * 7)
    for train in (False, True):
        records, steps = [], []
        for rank in range(3):
            monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
            loader = _module()._create_dataloader(dataset, batch_size=150, shuffle=train, is_train=train)
            steps.append(len(loader))
            records.extend(_observed(loader))
        assert len(set(steps)) == 1
        assert Counter(records) == Counter({
            i: 5 if train and mol.num_nodes in (6, 110) else 1 for i, mol in enumerate(dataset)
        })


def test_predict_wraps_midi_batches_without_losing_indices():
    import lightning.pytorch as pl

    class Prediction(pl.LightningModule):
        def predict_step(self, batch, batch_idx):
            return batch.record_id

    module = _module()
    module.inference_batch_size = 4
    module.test_dataset = _graphs([7, 24, 110, 13, 14])
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, use_distributed_sampler=False, logger=False,
        enable_checkpointing=False, enable_progress_bar=False,
    )
    result = trainer.predict(Prediction(), dataloaders=module.predict_dataloader())
    assert torch.cat(result).tolist() == list(range(5))


def test_unshuffled_singletons_equalize_training_only(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    module = _module()
    module.train_size_sampling["shuffle"] = False
    dataset = _graphs([60, 60, 60])
    train_batches = []
    val_indices = []
    for rank in (0, 1):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=rank: rank)
        train_batches.append(len(module._create_dataloader(dataset, 1, False, is_train=True)))
        val_indices.extend(_observed(module._create_dataloader(dataset, 1, False)))
    assert train_batches == [2, 2]
    assert sorted(val_indices) == [0, 1, 2]
