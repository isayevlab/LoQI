"""Release regressions for input accounting, quality reporting, and output safety."""

import io
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from loqi.cli import main


def _generate(mols, n_confs, **kwargs):
    counts = [n_confs] * len(mols) if isinstance(n_confs, int) else n_confs
    for mol, n in zip(mols, counts, strict=True):
        assert len(AllChem.EmbedMultipleConfs(mol, n, randomSeed=42)) == n
        mol.SetProp("loqi_solver", "euler")
        mol.SetProp("loqi_engine", "legacy")
        mol.SetProp("loqi_precision", "fp32")
        mol.SetIntProp("loqi_steps", 25)
        mol.SetProp("loqi_config", "resolved.yaml")
        mol.SetProp("loqi_device", "cpu")
    return mols


@pytest.fixture
def sampler(monkeypatch):
    model = SimpleNamespace(name="test", device="cpu", clear_cuda_graphs=lambda: None)
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: model)
    monkeypatch.setattr("loqi.api.generate_conformers", _generate)


def test_csv_row_accounting_and_unscored_stereo(tmp_path, sampler):
    inp, out, report = (tmp_path / f"sample.{ext}" for ext in ("csv", "sdf", "json"))
    inp.write_text('smiles, name, count\nCCO,ethanol,2\n,bad,1\nCN,"line\nbreak",2\nO,water,\n')
    rc = main(
        [
            "sample",
            "-i",
            str(inp),
            "--n-confs-col",
            "count",
            "-n",
            "1",
            "-o",
            str(out),
            "--stereo-check",
            "--strict",
            "--summary-json",
            str(report),
        ]
    )
    assert rc == 1
    data = json.loads(report.read_text())
    assert data["n_input_records"] == 4
    assert data["n_skipped_inputs"] == 2
    assert [skip["source_row"] for skip in data["skipped_inputs"]] == [3, 4]
    assert all(skip["reason"] for skip in data["skipped_inputs"])
    assert data["n_confs_requested"] == data["n_confs_written"] == 3
    assert data["molecules"][0]["stereo_pass"] is None
    assert data["molecules"][0]["stereo_strict_pass"] is None
    assert data["molecules"][0]["stereo_reflection_tolerant_pass"] is None
    assert data["molecules"][0]["stereo_total"] == 0
    assert data["settings"]["engine"] == "legacy"
    assert data["settings"]["config"] == "resolved.yaml"
    assert data["model_load_time_s"] >= 0 and data["export_time_s"] >= 0
    records = list(Chem.SDMolSupplier(str(out)))
    assert [m.GetProp("_Name") for m in records] == ["ethanol", "ethanol", "water"]
    assert all(not m.HasProp("loqi_stereo_ok") for m in records)


def test_stdin_count_column_selects_tabular_input(tmp_path, sampler, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO("smiles, name, n\nCCO,ethanol,2\n"))
    out = tmp_path / "out.sdf"
    assert main(["sample", "-i", "-", "--n-confs-col", "n", "-n", "1", "-o", str(out), "--strict"]) == 0
    assert [m.GetProp("_Name") for m in Chem.SDMolSupplier(str(out))] == ["ethanol", "ethanol"]


@pytest.mark.parametrize("legacy", [False, True])
def test_named_smiles_round_trip_uses_validated_reference(tmp_path, sampler, capsys, legacy):
    from loqi.featurize import legacy_stereo_perception

    inp, out, report = (tmp_path / f"named.{ext}" for ext in ("csv", "sdf", "json"))
    inp.write_text("smiles,name\nCC/C=C/C pentene,ligand\n")
    with legacy_stereo_perception(legacy):
        args = ["sample", "CCO ethanol", "-i", str(inp), "-o", str(out), "-n", "1", "--strict", "--stereo-check"]
        assert main([*args, "--summary-json", str(report)]) == 0
        records = list(Chem.SDMolSupplier(str(out), removeHs=False))
        assert [m.GetProp("_Name") for m in records] == ["CCO ethanol", "ligand"]
        assert records[0].GetNumAtoms() == 9
        refs = [m.GetProp("loqi_smiles") for m in records]
        assert refs == ["CCO", Chem.MolToSmiles(Chem.MolFromSmiles("CC/C=C/C"))]
        summary = json.loads(report.read_text())["molecules"]
        assert [row["smiles"] for row in summary] == ["CCO ethanol", "CC/C=C/C pentene"]
        assert [row["reference_smiles"] for row in summary] == refs
        assert main(["check", "-i", str(out), "--json"]) == 0
        check = json.loads(capsys.readouterr().out)
        assert check["stereo_total"] == 1 and check["stereo_strict_rate"] == 1
        assert all(row["reference_source"] == "loqi_smiles" for row in check["molecules"])
        assert Chem.GetUseLegacyStereoPerception() == legacy


@pytest.mark.parametrize("legacy", [False, True])
def test_mapped_hydrogen_reference_survives_sampling_and_sdf_reload(tmp_path, sampler, capsys, legacy):
    from loqi.featurize import legacy_stereo_perception

    smi = "[H:5]OC([H])([H])[H]"
    first, second = tmp_path / "mapped.sdf", tmp_path / "resampled.sdf"
    with legacy_stereo_perception(legacy):
        for inputs, output in [([smi, "--no-add-hs"], first), (["-i", str(first)], second)]:
            assert main(["sample", *inputs, "-n", "1", "-o", str(output), "--strict", "--stereo-check"]) == 0
            (mol,) = Chem.SDMolSupplier(str(output), removeHs=False)
            assert mol.GetNumAtoms() == 6
            assert [a.GetSymbol() for a in mol.GetAtoms() if a.GetAtomMapNum() == 5] == ["H"]
            assert "[H:5]" in mol.GetProp("loqi_smiles")
            for override in ([], ["--ref-smiles", smi]):
                assert main(["check", "-i", str(output), "--json", *override]) == 0
                result = json.loads(capsys.readouterr().out)
                assert result["n_conformers"] == 1 and result["stereo_total"] == 0
        assert Chem.GetUseLegacyStereoPerception() == legacy


def test_json_accounting_and_invalid_titles(tmp_path, sampler):
    inp, out, report = (tmp_path / name for name in ("input.json", "sample.xyz", "summary.json"))
    items = [None, [], 42, {"smiles": "CCO", "name": "line\nbreak"}]
    items += [{"smiles": "CN", "n_confs": n} for n in [1.8, True, 0, -1]]
    inp.write_text(json.dumps(items + ["CCO"]))
    args = ["sample", "-i", str(inp), "-o", str(out), "-n", "1", "--summary-json", str(report), "--strict"]
    assert main(args) == 1
    data = json.loads(report.read_text())
    assert data["n_input_records"] == 9 and data["n_skipped_inputs"] == 8
    assert [s["input_index"] for s in data["skipped_inputs"]] == list(range(1, 9))
    assert Chem.MolFromXYZFile(str(out)).GetNumAtoms() == 9
    inp.write_text(json.dumps(items))
    assert main(args) == 1
    data = json.loads(report.read_text())
    assert data["n_input_records"] == data["n_skipped_inputs"] == 8
    assert data["n_confs_written"] == 0 and data["molecules"] == []


@pytest.mark.parametrize("case", ["direct", "split", "input", "alias"])
def test_output_collision_rejected_before_sampling(tmp_path, monkeypatch, case):
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: pytest.fail("unexpected load"))
    inp, out = tmp_path / "source.smi", tmp_path / "ethanol.sdf"
    inp.write_text("CCO ethanol\n")
    out.write_text("original")
    summary = inp if case == "input" else out
    if case == "alias":
        summary = tmp_path / "linked.json"
        summary.hardlink_to(out)
    outputs = ["--output-dir", str(tmp_path)] if case == "split" else ["-o", str(out)]
    assert main(["sample", "-i", str(inp), *outputs, "--summary-json", str(summary)]) == 2
    assert inp.read_text() == "CCO ethanol\n" and out.read_text() == "original"


@pytest.mark.parametrize(
    "args",
    [
        "sample CCO --relax-fmax nan",
        "sample CCO --irmsd-rthr inf",
        "sample CCO --seed -1",
        "relax -i absent --fmax inf",
        "relax -i absent --irmsd-rthr -1",
        "relax -i absent --top-k 0",
        "dedup -i absent --rthr nan",
        "dedup -i absent --rthr inf",
    ],
)
def test_numeric_preflight(args, tmp_path, monkeypatch):
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: pytest.fail("unexpected load"))
    assert main([*args.split(), "-o", str(tmp_path / "output.sdf")]) == 2


def test_sdf_reference_sources_and_reflection(tmp_path, capsys):
    sdf = tmp_path / "input.sdf"
    m = Chem.AddHs(Chem.MolFromSmiles("F[C@@H](Cl)Br"))
    assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
    m.SetProp("_Name", "F[C@H](Cl)Br")
    m.SetProp("loqi_smiles", "broken")
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(m)
    args = ["check", "-i", str(sdf), "--json"]
    assert main(args) == 1
    assert "loqi_smiles" in capsys.readouterr().err
    assert main([*args, "--ref-smiles", "F[C@H](Cl)Br"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stereo_strict_rate"] == report["stereo_rate"] == 0
    assert report["stereo_reflection_tolerant_rate"] == 1
    assert report["molecules"][0]["reference_source"] == "explicit"
    m.ClearProp("loqi_smiles")
    with Chem.SDWriter(str(sdf)) as writer:
        writer.write(m)
    assert main([*args, "--allow-enantiomer"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stereo_rate"] == 1 and report["stereo_strict_rate"] == 0
    assert report["molecules"][0]["reference_source"] == "title"


def test_achiral_report_and_rich_literals(tmp_path, sampler, capsys):
    sdf = tmp_path / "pyrrole.sdf"
    assert main(["sample", "c1cc[nH]c1", "-o", str(sdf), "-n", "1", "--clash-check"]) == 0
    assert Chem.SDMolSupplier(str(sdf))[0].HasProp("loqi_clash_ok")
    args = ["check", "-i", str(sdf)]
    assert main(args) == 0
    assert "c1cc[nH]c1" in capsys.readouterr().out
    assert main([*args, "--json", "--clash-check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["stereo_rate"] is None and report["stereo_total"] == 0
    assert report["molecules"][0]["stereo_pass"] is None
    assert report["clash_free_rate"] == 1


def test_model_verification_fails_on_corruption(tmp_path, capsys):
    (tmp_path / "loqi.ckpt").write_bytes(b"corrupt")
    args = ["models", "--cache-dir", str(tmp_path), "--verify"]
    assert main([*args, "--json"]) == 1
    assert "CORRUPT" in capsys.readouterr().out
    assert main(args) == 1


def test_strict_filter_keeps_unscored_stereo_and_detects_removed_clash(tmp_path, sampler, monkeypatch):
    def with_clash(*args, **kwargs):
        mols = _generate(*args, **kwargs)
        conf = mols[0].GetConformer(0)
        conf.SetAtomPosition(2, conf.GetAtomPosition(0))
        return mols

    monkeypatch.setattr("loqi.api.generate_conformers", with_clash)
    sdf, report = tmp_path / "out.sdf", tmp_path / "report.json"
    args = [
        "sample",
        "CCO",
        "-n",
        "2",
        "-o",
        str(sdf),
        "--strict",
        "--filter-clashes",
        "--filter-stereo",
        "--summary-json",
        str(report),
    ]
    assert main(args) == 1
    (mol,) = list(Chem.SDMolSupplier(str(sdf)))
    assert mol.GetProp("loqi_clash_ok") == "True" and not mol.HasProp("loqi_stereo_ok")
    data = json.loads(report.read_text())
    assert data["n_confs_generated"] == 2 and data["n_confs_written"] == 1
    assert data["n_confs_filtered_qc"] == 1
    assert data["molecules"][0]["stereo_pass"] is None


def test_metadata_commands_are_lightweight():
    code = """from loqi.cli import main
import sys
for command in (['--version'], ['models', '--json']):
    try:
        assert main(command) == 0
    except SystemExit as e:
        assert e.code == 0
assert not {'torch', 'rdkit', 'lightning', 'loqi.api', 'loqi.fast_inference'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_shim_duplicate_key_rejected_before_loading(tmp_path, monkeypatch):
    from scripts import loqi_inference_shim as shim

    inp = tmp_path / "records.json"
    inp.write_text(json.dumps([{"inchikey": "SAME", "smiles": "CO"}, {"inchikey": "SAME", "smiles": "CN"}]))
    monkeypatch.setattr("loqi.registry.checkpoint_path", lambda *a, **kw: pytest.fail("unexpected download"))
    assert shim.main(["--input", str(inp), "--output_dir", str(tmp_path)]) == 2
    assert not (tmp_path / "SAME.conformers.sdf").exists()
