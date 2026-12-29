"""Tests for the LoQI TUI, shared analysis helpers, postprocess improvements, and app utils."""

from __future__ import annotations

import json
import math
import shlex
import sys
import types

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from app.utils import (
    _clean_spurious_stereo,
    check_stereochemistry_preservation,
    check_topology_preservation,
    create_sdf_content,
    get_energy_statistics,
)
from loqi.analysis import (
    check_mol_stereochemistry,
    check_mol_topology,
    compute_energy_stats,
    load_input_records,
    render_ascii_conformer,
    summarize_smiles,
    write_conformers,
)
from loqi.api import seed_everything
from loqi.cli import build_parser
from loqi.postprocess import relax_conformers, select_unique_irmsd, sort_conformers_by_energy
from loqi.tui import MoleculeResult, TuiConfig, TuiRunResult, run_rich_tui


def _embed(smiles: str, n_confs: int = 3, seed: int = 42) -> Chem.Mol:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
    assert len(ids) == n_confs
    return mol


def test_tui_config_to_cli_command_parses_cleanly():
    cfg = TuiConfig(
        smiles_list=["CCO", "C[C@H](O)F"],
        names=["ethanol", "fluoroethanol"],
        model="loqi_flow_v1.1.0",
        device="cuda",
        n_confs=12,
        steps=8,
        solver="heun",
        precision="bf16",
        compile_model=True,
        c_chirality=False,
        seed=7,
        batch_atoms=2000,
        relax=True,
        relax_fmax=0.02,
        relax_steps=150,
        irmsd=True,
        irmsd_rthr=0.2,
    )
    cmd = cfg.to_cli_command(output="out.sdf")
    tokens = shlex.split(cmd)
    assert tokens[0] == "loqi"
    parsed = build_parser().parse_args(tokens[1:])
    assert parsed.command == "sample"
    assert parsed.smiles == ["CCO", "C[C@H](O)F"]
    assert parsed.n_confs == 12
    assert parsed.steps == 8
    assert parsed.solver == "heun"
    assert parsed.precision == "bf16"
    assert parsed.compile_model is True
    assert parsed.seed == 7
    assert parsed.batch_atoms == 2000
    assert parsed.relax is True and parsed.relax_fmax == 0.02 and parsed.relax_steps == 150
    assert parsed.irmsd is True and parsed.irmsd_rthr == 0.2


def test_run_rich_tui_interactive_workflow(tmp_path):
    cfg = TuiConfig(smiles_list=["CCO"], names=["ethanol"])
    out_sdf = tmp_path / "exported.sdf"
    out_json = tmp_path / "exported.json"

    def fake_pipeline(run_cfg, *, model_cache=None, on_status=None):
        if on_status is not None:
            on_status("Sampling...")
        mol = _embed(run_cfg.smiles_list[0], n_confs=2)
        energies = [-50.0, -48.5]
        topo = check_mol_topology(mol)
        has_st, st_ok, _ = check_mol_stereochemistry(mol, mol)
        estats = compute_energy_stats(energies, topology_ok=topo, stereo_ok=st_ok)
        return TuiRunResult(
            model_name=run_cfg.model,
            device="cpu",
            molecules=[
                MoleculeResult(
                    name=run_cfg.names[0],
                    smiles=run_cfg.smiles_list[0],
                    mol=mol,
                    energies=energies,
                    energy_stats=estats,
                    topology_ok=topo,
                    has_stereo=has_st,
                    stereo_ok=st_ok,
                    n_failed=0,
                )
            ],
            gen_time_s=0.1,
            relax_time_s=0.05,
            total_time_s=0.15,
            relax_stats=None,
        )

    commands = iter(
        [
            "s",
            "C[C@H](O)F",
            "c",
            "solver=heun steps=8 n_confs=2 relax=true",
            "r",
            "v",
            "2",
            "e",
            str(out_sdf),
            "e",
            str(out_json),
            "p",
            "d",
            "q",
        ]
    )
    from rich.console import Console

    console = Console(record=True, width=100)
    rc = run_rich_tui(cfg, input_fn=lambda _prompt: next(commands), console=console, pipeline_fn=fake_pipeline)
    assert rc == 0
    assert cfg.solver == "heun" and cfg.steps == 8 and cfg.relax is True
    assert out_sdf.is_file()
    assert out_json.is_file()
    summary = json.loads(out_json.read_text())
    assert summary["molecules"][0]["n_confs"] == 2
    rendered = console.export_text()
    assert "loqi sample" in rendered and "--solver heun" in rendered


def test_analysis_summary_io_and_ascii_preview(tmp_path):
    s_ok = summarize_smiles("C[C@H](O)F")
    assert s_ok.valid is True
    assert s_ok.n_rs_specified == 1
    assert s_ok.n_heavy == 4

    s_bad = summarize_smiles("not_a_smiles")
    assert s_bad.valid is False and s_bad.error is not None

    # JSON & TSV input record loading
    jpath = tmp_path / "in.json"
    jpath.write_text(json.dumps([{"inchikey": "IK1", "smiles": "CCO", "n_confs": 5}]))
    recs = load_input_records(input_path=jpath)
    assert len(recs) == 1 and recs[0].name == "IK1" and recs[0].n_confs == 5

    tsv_path = tmp_path / "in.tsv"
    tsv_path.write_text("name\tsmiles\nmol1\tCCO\n")
    recs_tsv = load_input_records(input_path=tsv_path)
    assert len(recs_tsv) == 1 and recs_tsv[0].name == "mol1" and recs_tsv[0].smiles == "CCO"

    mol = _embed("CC(=O)Oc1ccccc1C(=O)O", n_confs=2)
    ascii_art = render_ascii_conformer(mol, conf_id=0, width=48, height=14)
    assert "O" in ascii_art and "C" in ascii_art

    # Write PDB & XYZ cleanly
    pdb_out = tmp_path / "out.pdb"
    assert write_conformers([mol], pdb_out, names=["aspirin"]) == 2
    pdb_text = pdb_out.read_text()
    assert "HETATM" in pdb_text or "ATOM" in pdb_text


def test_sort_and_energy_ordered_irmsd(monkeypatch):
    mol = _embed("CCO", n_confs=3)
    energies = [-10.0, -15.0, -12.0]

    sorted_mol, sorted_e, orig_idx = sort_conformers_by_energy(mol, energies, energy_window=3.5, top_k=2)
    assert orig_idx == [1, 2]
    assert sorted_e == [-15.0, -12.0]
    assert sorted_mol.GetNumConformers() == 2

    # Mock irmsd returning all 3 conformers in the same cluster (group 1) -> must pick lowest energy (orig index 1).
    fake_irmsd = types.ModuleType("irmsd")
    fake_irmsd.sorter_irmsd_rdkit = lambda singles, **kw: (np.ones(len(singles), dtype=int), None)
    monkeypatch.setitem(sys.modules, "irmsd", fake_irmsd)

    pruned, keep = select_unique_irmsd(mol, rthr=0.5, energies=energies)
    assert keep == [1]
    assert pruned.GetNumConformers() == 1


def test_relax_conformers_disconnected_fragment_warning_and_keep_unrelaxed():
    dimer = _embed("CCO.O", n_confs=1)
    with pytest.warns(UserWarning, match="skipped 1/1"):
        relaxed, energies, stats = relax_conformers(
            [dimer],
            fmax=0.1,
            max_nstep=5,
            device="cpu",
            keep_unrelaxed_invalid=True,
            return_stats=True,
        )
    assert stats.n_skipped == 1 and stats.n_relaxed == 0
    assert relaxed[0].GetNumConformers() == 1
    assert math.isnan(energies[0][0])


def test_app_utils_bugfixes():
    # Non-carbon 4-neighbor tetrahedral stereocenter (chiral phosphonium) must NOT be stripped in 2D preview.
    mol_p = Chem.MolFromSmiles("C[P@+](CC)(CCC)CCCC")
    cleaned = _clean_spurious_stereo(mol_p)
    p_atom = next(a for a in cleaned.GetAtoms() if a.GetAtomicNum() == 15)
    assert p_atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED

    # Empty / all-NaN energies must never crash get_energy_statistics.
    empty_stats = get_energy_statistics([float("nan")])
    assert empty_stats["has_energies"] is False and empty_stats["min_idx"] is None

    # Topology & stereo checks work cleanly on single-conformer list.
    m = _embed("C[C@H](O)F", n_confs=1)
    t_res = check_topology_preservation([m])
    s_res = check_stereochemistry_preservation([m], [Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)F"))])
    assert t_res["topology_preserved_count"] == 1
    assert s_res["has_stereochemistry"] is True and s_res["stereo_preserved_count"] == 1


def test_legacy_app_export_metadata_and_stereo_applicability():
    mol = _embed("CCO", n_confs=1)
    ref = Chem.MolFromSmiles("CCO")
    result = check_stereochemistry_preservation([mol], [ref])
    assert result["stereo_preserved_count"] is None and result["stereo_preserved_percentage"] is None
    assert result["stereo_total"] == 0
    with pytest.raises(ValueError, match="energies"):
        create_sdf_content([mol], energies_kcal=[1, 2])
    mol.SetProp("_Name", "invalid\nname")
    with pytest.raises(ValueError, match="single-line"):
        create_sdf_content([mol])


def test_seed_everything_none_is_allowed():
    seed_everything(None)
    seed_everything(42, deterministic=False)


def test_rich_replay_preserves_bracketed_smiles():
    from rich.console import Console

    cfg = TuiConfig(smiles_list=["c1cc[nH]c1"])
    commands = iter(["p", "q"])
    console = Console(record=True, width=120)
    assert run_rich_tui(cfg, input_fn=lambda _: next(commands), console=console) == 0
    text = console.export_text()
    assert "[r]un" in text
    assert cfg.to_cli_command() in text


def test_file_identity_counts_and_manual_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from loqi import tui

    path = tmp_path / "source.json"
    path.write_text(json.dumps([{"name": "ethanol", "smiles": "CCO", "n_confs": 2}]))
    cfg = TuiConfig()
    cfg.load_file(path)
    cfg.set_smiles(["CCO"])
    assert cfg.names == ["ethanol"] and "--input" in cfg.to_cli_command()
    model = SimpleNamespace(name="test", is_flow_model=True, device="cpu")
    monkeypatch.setattr(tui, "load_model", lambda *a, **kw: model)

    def generate(mols, counts, **kwargs):
        assert mols[0].GetProp("_Name") == "ethanol"
        assert counts == [2]
        return [_embed("CCO", n_confs=counts[0])]

    monkeypatch.setattr(tui, "generate_conformers", generate)
    assert tui.execute_pipeline(cfg).total_conformers == 2
    cfg.set_smiles(["CCN"])
    assert cfg.names == ["CCN"] and not cfg.file_records
    assert "--input" not in cfg.to_cli_command() and "--smiles CCN" in cfg.to_cli_command()
    with pytest.raises(ValueError, match="at least one SMILES"):
        cfg.set_smiles([])
    assert not cfg.smiles_list


def test_export_separates_input_text_from_stereo_reference(tmp_path, monkeypatch):
    from loqi import tui

    model = types.SimpleNamespace(name="test", is_flow_model=True, device="cpu")
    monkeypatch.setattr(tui, "load_model", lambda *a, **kw: model)
    monkeypatch.setattr(tui, "generate_conformers", lambda *a, **kw: [_embed("CCO", 1)])
    cfg = TuiConfig(smiles_list=["OCC ethanol"], n_confs=1, relax=False, irmsd=False)
    result = tui.execute_pipeline(cfg)
    assert result.molecules[0].smiles == "OCC ethanol"
    output = tmp_path / "ethanol.sdf"
    tui._export_result(result, output)
    assert Chem.SDMolSupplier(str(output))[0].GetProp("loqi_smiles") == "CCO"


def test_textual_keeps_running_request_isolated(monkeypatch):
    import asyncio
    from threading import Event

    pytest.importorskip("textual")
    from textual.app import App
    from textual.widgets import Input

    from loqi import tui

    started, release = Event(), Event()
    seen = []

    def sample(cfg, **kwargs):
        started.set()
        assert release.wait(timeout=10)
        seen.append((cfg.seed, cfg.smiles_list))
        return TuiRunResult("fake", "cpu", [], 0, 0, 0, None)

    async def exercise(app):
        async with app.run_test(size=(120, 48)) as pilot:
            app.action_run_sampling()
            try:
                assert await asyncio.to_thread(started.wait, 5)
                app.query_one("#smiles_in", Input).value = "CN"
                app.query_one("#seed_in", Input).value = "56"
                app.action_show_cli()
                assert app.cfg.smiles_list == ["CN"]
                app.action_run_sampling()
            finally:
                release.set()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert not app.sampling

    monkeypatch.setattr(tui, "execute_pipeline", sample)
    monkeypatch.setattr(App, "run", lambda self: asyncio.run(exercise(self)))
    assert tui.run_tui(initial_smiles="CCO") == 0
    assert seen == [(42, ["CCO"])]


def test_preview_preserves_implicit_h_tetrahedral_center():
    for smiles in ("C[C@H](O)F", "O=C1CCC(=O)N1[C@H]2CCC(=O)NC2=O"):
        mol = Chem.MolFromSmiles(smiles)
        assert Chem.MolToSmiles(_clean_spurious_stereo(mol)) == Chem.MolToSmiles(mol)


def test_tui_replay_keeps_invalid_and_records_skip_reasons(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from loqi import tui

    path = tmp_path / "source.json"
    path.write_text(json.dumps([None, {"name": "dimer", "smiles": "CCO.O", "n_confs": 1}]))
    cfg = TuiConfig(relax=True)
    cfg.load_file(path)
    replay = build_parser().parse_args(shlex.split(cfg.to_cli_command())[1:])
    assert replay.keep_invalid and replay.stereo_check and replay.topology_check
    model = SimpleNamespace(name="test", is_flow_model=True, device="cpu")
    monkeypatch.setattr(tui, "load_model", lambda *a, **kw: model)
    monkeypatch.setattr(tui, "generate_conformers", lambda *a, **kw: [_embed("CCO.O", 1)])
    with pytest.warns(UserWarning):
        res = tui.execute_pipeline(cfg)
    assert res.total_conformers == 1 and res.relax_stats.n_skipped == 1
    assert any("row 1" in warning for warning in res.warnings)


def test_textual_navigation_and_warnings(monkeypatch):
    import asyncio

    pytest.importorskip("textual")
    from textual.app import App
    from textual.widgets import DataTable, Log, Select

    from loqi import tui

    def sample(cfg, **kwargs):
        results = []
        for count, smi in enumerate(["CCO", "CN"], 1):
            mol = _embed(smi, count)
            results.append(
                MoleculeResult(
                    smi, smi, mol, None, compute_energy_stats(None), [True] * count, False, [True] * count, 0
                )
            )
        return TuiRunResult("fake", "cpu", results, 1, 0, 1, None, ["Skipped bad input"])

    async def exercise(app):
        async with app.run_test(size=(120, 48)) as pilot:
            app.action_run_sampling()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.query_one("#confs_table", DataTable).row_count == 1
            assert any("Skipped bad input" in line for line in app.query_one("#log_panel", Log).lines)
            app.query_one("#molecule_sel", Select).value = 1
            await pilot.pause()
            assert app.query_one("#confs_table", DataTable).row_count == 2

    monkeypatch.setattr(tui, "execute_pipeline", sample)
    monkeypatch.setattr(App, "run", lambda self: asyncio.run(exercise(self)))
    assert tui.run_tui(initial_smiles="CCO CN") == 0
