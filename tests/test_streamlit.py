"""Check the documented Streamlit entry point and results, including optional dependencies."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from rdkit.Chem import AllChem


def test_streamlit_script_and_downloads(monkeypatch):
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
    app.text_area[0].set_value("CCO")
    next(s for s in app.selectbox if s.label == "Postprocessing").select("none")
    next(b for b in app.button if b.label == "Generate Conformers").click()
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert len(app.get("download_button")) == 2
