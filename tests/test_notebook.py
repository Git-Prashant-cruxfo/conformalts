"""The Colab notebook must be generated from src/, structurally valid, free of outputs and self-contained."""

import ast
import importlib.util
import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "ConformalTS_Colab.ipynb"
ALLOWED_IMPORTS = {"numpy", "pandas", "matplotlib", "lightgbm", "google", "ipywidgets", "IPython"}  # plus the standard library


@pytest.fixture(scope="module")
def notebook():
    return json.loads(NOTEBOOK.read_text())


def code_cells(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def test_notebook_matches_the_source_modules():
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "tools" / "build_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert NOTEBOOK.read_text() == module.notebook_text(), "run: python tools/build_notebook.py"


def test_structure_is_valid_and_has_no_outputs(notebook):
    import nbformat
    nbformat.validate(nbformat.reads(NOTEBOOK.read_text(), as_version=4))
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None  # no stored (fabricated) results


def test_every_code_cell_is_valid_python(notebook):
    for number, source in enumerate(code_cells(notebook)):
        cleaned = "\n".join(line for line in source.splitlines() if not line.strip().startswith(("%", "!")))
        ast.parse(cleaned, filename=f"code cell {number}")


def test_both_modes_are_present(notebook):
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for needle in ("Research mode", "CSV upload mode", "run_dataset(", "run_csv_workflow(", "select_single_upload(",
                   "timestamp_dropdown", "target_dropdown", "frequency_input", "run_button.on_click"):
        assert needle in text, needle


def test_only_open_source_dependencies_and_no_local_paths(notebook):
    sources = code_cells(notebook)
    for source in sources:
        cleaned = "\n".join(line for line in source.splitlines() if not line.strip().startswith(("%", "!")))
        for node in ast.walk(ast.parse(cleaned)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                root = name.split(".")[0]
                assert root in ALLOWED_IMPORTS or root in sys.stdlib_module_names, name
        assert not re.search(r"(/Users/|/home/|C:\\\\|/mnt/|/content/drive)", source)
    installs = [line for source in sources for line in source.splitlines() if line.strip().startswith("%pip")]
    assert installs == ["%pip -q install lightgbm scikit-learn"]


def test_embedded_library_code_has_the_csv_selection_logic(notebook):
    library = next(source for source in code_cells(notebook) if "ConformalTS library code" in source)
    for name in ("def default_lags", "def candidate_lags", "def select_single_upload", "class AdaptiveConformalPredictor"):
        assert name in library


def test_notebook_has_run_guide_workflow_diagram_and_code_guide(notebook):
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for needle in ("Week-by-week run guide", "How to use this notebook", "def draw_workflow", "Section 0b", "Section 7",
                   "Understanding and Working with the Provided Code", "Possible future improvements",
                   "src/conformalts/  ->  tools/build_notebook.py  ->  ConformalTS_Colab.ipynb",
                   "colab.research.google.com/github/Git-Prashant-cruxfo/conformalts/blob/master/ConformalTS_Colab.ipynb",
                   "RUN_MODE", "week2_baseline", "full_research"):
        assert needle in text, needle


def test_section_7_documents_the_common_csv_upload_test(notebook):
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    for needle in (
        "UCI Appliances Energy Prediction dataset page",
        "original `energydata_complete.csv`",
        "`date` as the timestamp column",
        "`Appliances` as the numeric target column",
        "10-minute sampling frequency",
        "first 150 data rows",
        "fewer than 200 observations",
    ):
        assert needle in text, needle


def test_notebook_uses_github_only_collaboration_workflow(notebook):
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "WhatsApp" in text
    assert "GitHub Research Observation issue" in text
    assert "Google Drive link" not in text


def test_internal_notebook_links_point_to_existing_cell_ids(notebook):
    ids = {cell["id"] for cell in notebook["cells"]}
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown")
    targets = set(re.findall(r"\(#scrollTo=([\w-]+)\)", text))
    assert targets and targets <= ids, targets - ids


def test_display_controls_are_defined_before_use(notebook):
    sources = code_cells(notebook)
    first = next(i for i, s in enumerate(sources) if "VIEW = " in s and "DATA_KEYS = " in s)
    for i, source in enumerate(sources):
        if "VIEW ==" in source or "VIEW !=" in source:
            assert i > first


def test_week2_execution_mode_does_not_filter_only_the_display(notebook):
    sources = code_cells(notebook)
    run_source = next(source for source in sources if "selected_scenarios = baseline_scenarios" in source)
    assert "scenarios=selected_scenarios" in run_source
    assert "gammas=selected_gammas" in run_source
    assert "RUN_MODE == \"week2_baseline\"" in run_source
