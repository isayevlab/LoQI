"""Check the documented Streamlit entry point and results, including optional dependencies."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit.Chem import AllChem


def test_streamlit_script_and_downloads(monkeypatch):
    from loqi import __version__

    pytest.importorskip("py3Dmol")
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

    # Earlier tests may have imported the namespace package from the repository root.
    for name in ("app", "app.utils", "utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: SimpleNamespace(name="test", device="cpu"))

    def generate(mols, count, **kwargs):
        for mol in mols:
            AllChem.EmbedMultipleConfs(mol, count, randomSeed=42)
        return mols

    monkeypatch.setattr("loqi.api.generate_conformers", generate)
    script = Path(__file__).resolve().parents[1] / "app" / "app.py"
    app = AppTest.from_file(str(script), default_timeout=30).run()
    assert not app.exception
    assert any(f"LoQI v{__version__}" in block.value for block in app.markdown)
    app.text_area[0].set_value("[H:5]OC([H])([H])[H]")
    next(s for s in app.selectbox if s.label == "Postprocessing").select("none")
    next(b for b in app.button if b.label == "Generate Conformers").click()
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert len(app.get("download_button")) == 2
    entry = app.session_state["generated_results"]["molecules"][0]
    assert entry["name"] == "[H:5]OC([H])([H])[H]"
    assert entry["smiles"] == "CO"


def test_streamlit_effective_solver(monkeypatch):
    pytest.importorskip("py3Dmol")
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: SimpleNamespace(name="test", device="cpu"))

    def generate(mols, count, **kwargs):
        assert not kwargs["fast"] and kwargs["solver"] == "euler"
        for mol in mols:
            AllChem.EmbedMultipleConfs(mol, count, randomSeed=42)
            mol.SetProp("loqi_solver", "euler")
        return mols

    monkeypatch.setattr("loqi.api.generate_conformers", generate)
    script = Path(__file__).resolve().parents[1] / "app" / "app.py"
    app = AppTest.from_file(str(script), default_timeout=30).run()
    next(s for s in app.selectbox if s.label == "ODE Solver").select("heun").run()
    next(c for c in app.checkbox if c.label == "Fast dense GPU engine").uncheck().run()
    assert all("heun" not in s.options for s in app.selectbox if s.label == "ODE Solver")
    app.text_area[0].set_value("CCO")
    next(s for s in app.selectbox if s.label == "Postprocessing").select("none")
    next(b for b in app.button if b.label == "Generate Conformers").click().run()
    assert not app.exception
    assert any("euler" in c.value.lower() and "solver" in c.value.lower() for c in app.caption)
