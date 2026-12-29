"""CLI parsing, preflight checks, subcommands, and mocked end-to-end wiring tests."""

from __future__ import annotations

import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from loqi.cli import _load_smiles_file, build_parser, main
from loqi.registry import MODELS


def _make_embedded_mol(smiles: str, n_confs: int = 3, seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    assert len(ids) == n_confs
    mol.SetIntProp("loqi_failed", 0)
    mol.SetProp("loqi_generator", "loqi")
    return mol


def test_sample_parser_defaults_and_repeatable_smiles():
    args = build_parser().parse_args(
        ["sample", "--smiles", "CCO", "--smiles", "c1ccccc1", "--n-confs", "3", "--output", "out.sdf"]
    )
    assert args.command == "sample"
    assert args.smiles == ["CCO", "c1ccccc1"]
    assert args.n_confs == 3
    assert args.output == Path("out.sdf")
    assert args.model == "loqi_flow_v1.1.0"
    assert args.device is None
    assert args.seed == 42
    assert args.steps is None
    assert args.batch_atoms is None
    assert args.add_hs is True
    assert args.c_chirality is False
    assert args.relax is False
    assert args.irmsd is False
    assert args.input is None


def test_sample_parser_options():
    args = build_parser().parse_args(
        [
            "sample",
            "--input",
            "mols.smi",
            "--output",
            "o.sdf",
            "--model",
            "loqi_flow",
            "--device",
            "cpu",
            "--seed",
            "1",
            "--steps",
            "50",
            "--batch-atoms",
            "1000",
            "--no-add-hs",
            "--c-chirality",
        ]
    )
    assert args.input == Path("mols.smi")
    assert args.model == "loqi_flow"
    assert args.device == "cpu"
    assert (args.seed, args.steps, args.batch_atoms, args.add_hs, args.c_chirality) == (1, 50, 1000, False, True)


def test_sample_parser_modern_flags():
    args = build_parser().parse_args(
        [
            "sample",
            "CCO",
            "c1ccccc1",
            "--output-dir",
            "out_dir",
            "--format",
            "xyz",
            "--cache-dir",
            "/tmp/cache",
            "--precision",
            "bf16",
            "--compile",
            "--compile-mode",
            "max-autotune",
            "--no-compile-dynamic",
            "--max-cuda-graphs",
            "16",
            "--no-triton",
            "--solver",
            "heun",
            "--deterministic",
            "--random-seed",
            "--relax",
            "--relax-batch-size",
            "32",
            "--relax-device",
            "cpu",
            "--energy-window",
            "5.0",
            "--top-k",
            "4",
            "--stereo-check",
            "--filter-topology",
            "--strict",
            "--quiet",
            "--summary-json",
            "summary.json",
        ]
    )
    assert args.positional_smiles == ["CCO", "c1ccccc1"]
    assert args.output is None and args.output_dir == Path("out_dir")
    assert args.format == "xyz"
    assert args.cache_dir == Path("/tmp/cache")
    assert args.precision == "bf16"
    assert args.compile_model is True and args.compile_mode == "max-autotune" and args.compile_dynamic is False
    assert args.max_cuda_graphs == 16 and args.use_triton is False
    assert args.solver == "heun" and args.deterministic is True and args.random_seed is True
    assert args.relax_batch_size == 32 and args.relax_device == "cpu"
    assert args.energy_window == 5.0 and args.top_k == 4
    assert args.stereo_check is True and args.filter_topology is True
    assert args.strict is True and args.quiet is True
    assert args.summary_json == Path("summary.json")


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    assert "loqi" in capsys.readouterr().out


def test_sample_requires_output():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["sample", "--smiles", "CCO"])


def test_subcommand_is_required():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_download_parser():
    args = build_parser().parse_args(["download", "--model", "loqi_flow", "--cache-dir", "/tmp/c"])
    assert args.command == "download"
    assert args.model == "loqi_flow"
    assert args.cache_dir == Path("/tmp/c")
    assert build_parser().parse_args(["download"]).model == "loqi_flow_v1.1.0"
    assert build_parser().parse_args(["download", "--all", "--force", "--quiet"]).download_all is True


def test_download_unknown_model_exits_2(capsys):
    assert main(["download", "--model", "nope"]) == 2
    assert "unknown model" in capsys.readouterr().err


def test_download_all_happy_path(monkeypatch, tmp_path, capsys):
    calls = []

    def fake_ckpt(name, cache_dir=None, progress=True, force=False):
        calls.append((name, cache_dir, progress))
        return tmp_path / f"{name}.ckpt"

    monkeypatch.setattr("loqi.cli.checkpoint_path", fake_ckpt)
    rc = main(["download", "--all", "--cache-dir", str(tmp_path), "--quiet"])
    assert rc == 0
    assert [c[0] for c in calls] == list(MODELS)
    assert all(c[2] is False for c in calls)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == len(MODELS)


def test_sample_without_smiles_exits_2(tmp_path, capsys):
    assert main(["sample", "--output", str(tmp_path / "out.sdf")]) == 2
    assert "--smiles" in capsys.readouterr().err


def test_sample_with_only_invalid_smiles_exits_1(tmp_path, capsys):
    assert main(["sample", "--smiles", "C(C", "--output", str(tmp_path / "out.sdf")]) == 1
    err = capsys.readouterr().err
    assert "skipping" in err and "no valid SMILES" in err
    assert not (tmp_path / "out.sdf").exists()


def test_sample_preflight_validation(tmp_path, capsys):
    out = str(tmp_path / "out.sdf")
    for flag in ("--compile", "--no-fast"):
        assert main(["sample", "--smiles", "CCO", "--throughput", flag, "--output", out]) == 2
        assert "--throughput" in capsys.readouterr().err

    assert main(["sample", "--smiles", "CCO", "--n-confs", "0", "--output", out]) == 2
    assert "--n-confs" in capsys.readouterr().err

    assert main(["sample", "--smiles", "CCO", "--energy-window", "5.0", "--output", out]) == 2
    assert "--energy-window requires --relax" in capsys.readouterr().err

    assert main(["sample", "--smiles", "CCO", "--model", "loqi", "--steps", "10", "--output", out]) == 2
    assert "requires --steps 25" in capsys.readouterr().err

    assert main(["sample", "--input", str(tmp_path / "missing.smi"), "--output", out]) == 2
    assert "not found" in capsys.readouterr().err


def test_sample_preflight_irmsd_missing_fails_before_model_load(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "irmsd" else object())

    def fail_load(*args, **kwargs):
        raise AssertionError("load_model must not be called when irmsd preflight fails!")

    monkeypatch.setattr("loqi.api.load_model", fail_load)
    rc = main(["sample", "--smiles", "CCO", "--irmsd", "--output", str(tmp_path / "out.sdf")])
    assert rc == 1
    assert "loqi[postprocess]" in capsys.readouterr().err


def test_read_smiles_file_skips_comments_and_names(tmp_path):
    path = tmp_path / "in.smi"
    path.write_text("# header\nCCO ethanol\n\nc1ccccc1\tbenzene\n")
    assert _load_smiles_file(path) == ["CCO", "c1ccccc1"]


def test_models_and_info_json(tmp_path, capsys):
    assert main(["models", "--cache-dir", str(tmp_path), "--json"]) == 0
    models_data = json.loads(capsys.readouterr().out)
    assert len(models_data["models"]) == len(MODELS)
    assert any(m["name"] == "loqi_flow_v1.1.0" and m["default"] for m in models_data["models"])

    assert main(["info", "--cache-dir", str(tmp_path), "--json"]) == 0
    info_data = json.loads(capsys.readouterr().out)
    assert "torch" in info_data and "rdkit" in info_data and info_data["default_model"] == "loqi_flow_v1.1.0"

    # doctor alias works identically
    assert main(["doctor", "--cache-dir", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["default_model"] == "loqi_flow_v1.1.0"


def test_sample_mocked_full_pipeline_energy_ordered_irmsd_and_formats(monkeypatch, tmp_path):
    class FakeLoaded:
        name = "loqi_flow_v1.1.0"
        device = "cpu"
        is_flow_model = True

        def clear_cuda_graphs(self):
            pass

    def fake_load_model(*args, **kwargs):
        assert kwargs["throughput"] and kwargs["use_cuda_graphs"]
        return FakeLoaded()

    def fake_generate(mols, n_confs, **kwargs):
        out = []
        for idx, m in enumerate(mols):
            smi = Chem.MolToSmiles(Chem.RemoveHs(m))
            out.append(_make_embedded_mol(smi, n_confs=3, seed=10 + idx))
        if kwargs.get("on_batch") is not None:
            kwargs["on_batch"](1, 1, 3 * len(mols))
        return out

    from loqi.postprocess import RelaxationStats

    def fake_relax(mols, **kwargs):
        # Assign energies where conf index 2 is lowest (-100.0), conf 0 is -90.0, conf 1 is -95.0.
        energies = [[-90.0, -95.0, -100.0] for _ in mols]
        stats = RelaxationStats(0.1, 2.0, 2.0, 1.0, 3 * len(mols), 3 * len(mols), 0)
        return (list(mols), energies, stats) if kwargs.get("return_stats") else (list(mols), energies)

    # Fake irmsd module clustering all conformers into 2 groups: group 1 = [0, 1], group 2 = [2] in input order.
    # Because select_unique_irmsd sorts by energy FIRST (-100, -95, -90), group 1 picks -100 and group 2 picks -90!
    fake_irmsd = types.ModuleType("irmsd")

    def fake_sorter(singles, **kwargs):
        return np.array([1, 1, 2][: len(singles)]), None

    fake_irmsd.sorter_irmsd_rdkit = fake_sorter
    monkeypatch.setitem(sys.modules, "irmsd", fake_irmsd)
    monkeypatch.setattr("importlib.util.find_spec", lambda name: object())
    monkeypatch.setattr("loqi.api.load_model", fake_load_model)
    monkeypatch.setattr("loqi.api.generate_conformers", fake_generate)
    monkeypatch.setattr("loqi.postprocess.relax_conformers", fake_relax)

    smi_in = tmp_path / "in.smi"
    smi_in.write_text("CCO ethanol\nC[C@H](O)Cl chiral_mol\n")
    out_sdf = tmp_path / "out.sdf.gz"
    summary_json = tmp_path / "summary.json"

    rc = main(
        [
            "sample",
            "--input",
            str(smi_in),
            "--output",
            str(out_sdf),
            "--n-confs",
            "3",
            "--throughput",
            "--relax",
            "--irmsd",
            "--stereo-check",
            "--topology-check",
            "--summary-json",
            str(summary_json),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_sdf.is_file()
    assert summary_json.is_file()

    with gzip.open(out_sdf, "rb") as fh:
        written = [m for m in Chem.ForwardSDMolSupplier(fh, removeHs=False) if m is not None]
    # 2 molecules * 2 unique clusters = 4 conformers
    assert len(written) == 4
    # First conformer of ethanol must be the lowest energy (-100.0000), NOT -90.0000!
    assert written[0].GetProp("_Name") == "ethanol"
    assert written[0].GetProp("loqi_smiles") == "CCO"
    assert written[0].GetProp("Energy_kcal_mol") == "-100.0000"
    assert written[0].GetProp("Relative_Energy_kcal_mol") == "0.0000"
    assert written[0].GetProp("Is_Lowest_Energy") == "True"
    assert written[0].HasProp("loqi_topology_ok")
    assert not written[0].HasProp("loqi_stereo_ok")
    assert written[2].HasProp("loqi_stereo_ok")

    summary = json.loads(summary_json.read_text())
    assert summary["settings"]["throughput"] is False  # CPU backend
    assert summary["n_molecules"] == 2
    assert summary["n_confs_written"] == 4
    assert summary["molecules"][0]["min_energy_kcal_mol"] == -100.0


def test_sample_csv_output_dir_and_strict(monkeypatch, tmp_path):
    class FakeLoaded:
        name = "loqi_flow_v1.1.0"
        device = "cpu"
        is_flow_model = True

        def clear_cuda_graphs(self):
            pass

    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: FakeLoaded())
    monkeypatch.setattr(
        "loqi.api.generate_conformers",
        lambda mols, n_confs, **kw: [_make_embedded_mol(Chem.MolToSmiles(Chem.RemoveHs(m)), n_confs=2) for m in mols],
    )

    csv_path = tmp_path / "mols.csv"
    csv_path.write_text("id,smiles\nmolA,CCO\nbad_mol,NOT_A_SMILES\n")
    out_dir = tmp_path / "per_mol"

    rc = main(
        [
            "sample",
            "--input",
            str(csv_path),
            "--output-dir",
            str(out_dir),
            "--format",
            "xyz",
            "--strict",
            "--quiet",
        ]
    )
    # --strict returns 1 because bad_mol was skipped, even though molA.xyz was written.
    assert rc == 1
    xyz_file = out_dir / "molA.xyz"
    assert xyz_file.is_file()
    assert "molA conf=0" in xyz_file.read_text()


def test_check_subcommand_json(tmp_path, capsys):
    # Embed from canonical SMILES, store non-canonical SMILES in loqi_smiles to verify atom-order alignment.
    non_canon = "O=C1CCC(=O)N1[C@H]2CCC(=O)NC2=O"
    canon = Chem.MolToSmiles(Chem.MolFromSmiles(non_canon), canonical=True, isomericSmiles=True)
    mol = _make_embedded_mol(canon, n_confs=2, seed=42)
    sdf = tmp_path / "chiral.sdf"
    with Chem.SDWriter(str(sdf)) as w:
        mol.SetProp("_Name", "thalidomide")
        mol.SetProp("loqi_smiles", non_canon)
        for c in mol.GetConformers():
            w.write(mol, confId=c.GetId())

    assert main(["check", "--input", str(sdf), "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["n_molecules"] == 1
    assert rep["n_conformers"] == 2
    assert rep["topology_rate"] == 1.0
    assert rep["stereo_rate"] == 1.0


def test_tui_parser():
    args = build_parser().parse_args(["tui", "--smiles", "CCO", "--model", "loqi_flow_v1.1.0", "--classic"])
    assert args.command == "tui"
    assert args.smiles == "CCO"
    assert args.classic is True
