"""Tests for the cells of notebooks/kaggle_pipeline.ipynb that decide what a run does.

The cells run in a separate Python process, with stand-ins for what earlier cells
define: which run Kaggle gets from each button, and what the end of a run does when
the export fails or is skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "kaggle_pipeline.ipynb"
# What the cells before the export cell define: run() stands in for the pipeline steps.
END_OF_RUN_PRELUDE = """
import os
GATES_PASSED, QUICK_TEST, HUB_MODEL_ID, CONFIG = {gates_passed}, {quick_test}, "", "configs/run.yaml"
EXIT_CODES = {{"src/export.py": {export_code}, "src/run_summary.py": 0}}
def run(*args):
    print("ran", *args)
    return EXIT_CODES[args[0]]
"""


def cell(start: str) -> str:
    """The code cell that starts with start. Not by id: the pre-commit hook renumbers the ids."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    return next(source for source in sources if source.startswith(start))


def settings_cell(mode: str) -> str:
    return cell('RUN_MODE = "auto"').replace('RUN_MODE = "auto"', f'RUN_MODE = "{mode}"', 1)


def run_python(source: str, run_type: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key != "KAGGLE_KERNEL_RUN_TYPE"}
    if run_type is not None:
        env["KAGGLE_KERNEL_RUN_TYPE"] = run_type
    return subprocess.run(
        [sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=60, check=False
    )


@pytest.mark.parametrize(
    ("run_type", "mode", "quick"),
    [
        ("Batch", "auto", False),  # Save Version > Save & Run All: the full run
        ("Interactive", "auto", True),  # Run All in the editor: the quick test
        (None, "auto", True),  # not on Kaggle
        ("", "auto", True),
        ("Batch", "quick", True),
        ("Interactive", "full", False),
    ],
)
def test_the_settings_pick_the_run(run_type: str | None, mode: str, quick: bool):
    result = run_python(settings_cell(mode) + "\nprint('QUICK_TEST is', QUICK_TEST)", run_type)
    assert result.returncode == 0, result.stderr
    assert f"QUICK_TEST is {quick}" in result.stdout
    assert ("QUICK TEST:" if quick else "FULL RUN:") in result.stdout


def test_the_settings_refuse_an_unknown_run_mode():
    result = run_python(settings_cell("Full"), "Batch")
    assert result.returncode == 1
    assert 'RUN_MODE must be "auto", "quick" or "full"' in result.stderr


def end_of_run(gates_passed: bool, quick_test: bool, export_code: int) -> subprocess.CompletedProcess[str]:
    """The export cell, then the summary cell."""
    prelude = END_OF_RUN_PRELUDE.format(gates_passed=gates_passed, quick_test=quick_test, export_code=export_code)
    return run_python("\n".join([prelude, cell("EXPORT_OK = None"), cell('assert run("src/run_summary.py"')]))


def test_a_failed_export_still_prints_the_summary_then_stops_the_run():
    result = end_of_run(gates_passed=True, quick_test=False, export_code=1)
    assert "ran src/run_summary.py --config configs/run.yaml\n" in result.stdout
    assert result.returncode == 1
    assert "Step 5 (export) failed" in result.stderr


def test_the_summary_follows_a_good_export_or_failed_gates():
    exported = end_of_run(gates_passed=True, quick_test=False, export_code=0)
    assert exported.returncode == 0, exported.stderr
    assert "ran src/export.py" in exported.stdout
    gates_failed = end_of_run(gates_passed=False, quick_test=False, export_code=1)
    assert gates_failed.returncode == 0, gates_failed.stderr
    assert "ran src/export.py" not in gates_failed.stdout  # skipped, so its exit code is never read
    assert "ran src/run_summary.py --config configs/run.yaml\n" in gates_failed.stdout


def test_a_quick_test_is_labelled_in_the_summary():
    result = end_of_run(gates_passed=False, quick_test=True, export_code=0)
    assert result.returncode == 0, result.stderr
    assert "ran src/run_summary.py --config configs/run.yaml --quick-test" in result.stdout
