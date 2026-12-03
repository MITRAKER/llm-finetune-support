"""Tests for the cells of notebooks/kaggle_pipeline.ipynb that decide what a run does.

The cells run in a separate Python process, with stand-ins for what earlier cells
define: which run each platform and button gives, where a run keeps its files, which
steps a run resumed after a disconnect skips, and what the end of a run does when the
export fails or is skipped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "kaggle_pipeline.ipynb"
COLAB = {"COLAB_RELEASE_TAG": "release-colab"}  # set on every Colab machine, and on Kaggle's too
# Set by Colab or Kaggle, or by secrets: removed, so that each test sets the ones it needs.
CLEARED_VARIABLES = (
    "KAGGLE_KERNEL_RUN_TYPE",
    "COLAB_RELEASE_TAG",
    "HF_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
)
# What the cells before the config cell define (settings, Google Drive, clone).
SETUP = """
import os, subprocess, sys, types
from pathlib import Path
QUICK_TEST, TRAIN_EXAMPLES, HUB_MODEL_ID = {quick_test}, {train_examples}, {hub_model_id!r}
DRIVE_DIR = {drive_dir}
REPO_DIR = Path({root!r})
# IPython is not installed for the unit tests: display() prints instead.
sys.modules["IPython"] = sys.modules["IPython.display"] = types.SimpleNamespace(Markdown=str, display=print)
"""
# Replaces the config cell's run(), which would start the real pipeline steps.
STUB_RUN = """
EXIT_CODES = {{"src/export.py": {export_code}}}
def run(*args):
    print("ran", *args)
    return EXIT_CODES.get(args[0], 0)
GATES_PASSED = {gates_passed}
"""
SHOW_CONFIG = """
import json
print(json.dumps({"RUN_DIR": str(RUN_DIR), "EXPORTED_GGUF": str(EXPORTED_GGUF), "cfg": cfg}))
"""


def cell(start: str) -> str:
    """The code cell that starts with start. Not by id: the pre-commit hook renumbers the ids."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
    return next(source for source in sources if source.startswith(start))


def settings_cell(mode: str, colab_train_examples: str = "6000") -> str:
    source = cell('RUN_MODE = "auto"').replace('RUN_MODE = "auto"', f'RUN_MODE = "{mode}"', 1)
    return source.replace("COLAB_TRAIN_EXAMPLES = 6000", f"COLAB_TRAIN_EXAMPLES = {colab_train_examples}", 1)


def run_python(
    source: str, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    clean = {key: value for key, value in os.environ.items() if key not in CLEARED_VARIABLES}
    return subprocess.run(
        [sys.executable, "-c", source],
        env={**clean, **(env or {})},
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(
    ("env", "mode", "quick", "train_examples"),
    [
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, "auto", False, None),  # Save Version > Save & Run All: the full run
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "auto", True, None),  # Run All in the editor: the quick test
        ({}, "auto", True, None),  # neither Colab nor Kaggle
        ({"KAGGLE_KERNEL_RUN_TYPE": ""}, "auto", True, None),
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}, "quick", True, None),
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "full", False, None),
        (COLAB, "auto", False, 6000),  # Run all on Colab: the full run, on fewer examples to fit one session
        (COLAB, "quick", True, None),
        # Kaggle's machines are built from Colab's, and set COLAB_RELEASE_TAG too: still Kaggle.
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch", **COLAB}, "auto", False, None),
        ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive", **COLAB}, "auto", True, None),
    ],
)
def test_the_settings_pick_the_run(env: dict[str, str], mode: str, quick: bool, train_examples: int | None):
    result = run_python(settings_cell(mode) + "\nprint('QUICK_TEST is', QUICK_TEST, TRAIN_EXAMPLES)", env)
    assert result.returncode == 0, result.stderr
    assert f"QUICK_TEST is {quick} {train_examples}" in result.stdout
    assert ("QUICK TEST:" if quick else "FULL RUN:") in result.stdout
    run_type, colab = env.get("KAGGLE_KERNEL_RUN_TYPE"), "COLAB_RELEASE_TAG" in env
    platform = f"Kaggle, run type {run_type}" if run_type else "Colab" if colab else "not Colab or Kaggle"
    assert f"({platform})" in result.stdout


@pytest.mark.parametrize(
    ("env", "mode", "mounted"),
    [
        (COLAB, "auto", True),  # the full run keeps its files in Google Drive
        (COLAB, "quick", False),  # a quick test runs every step every time
        ({"KAGGLE_KERNEL_RUN_TYPE": "Batch", **COLAB}, "full", False),
        ({}, "full", False),
    ],
)
def test_only_a_full_run_on_colab_uses_google_drive(tmp_path: Path, env: dict[str, str], mode: str, mounted: bool):
    fake = tmp_path / "google" / "colab"  # a stand-in for Colab's google.colab.drive
    fake.mkdir(parents=True)
    for package in (fake.parent, fake):
        (package / "__init__.py").write_text("", encoding="utf-8")
    (fake / "drive.py").write_text("def mount(mountpoint, timeout_ms):\n    print('mounted', mountpoint)\n")
    source = "\n".join(
        [settings_cell(mode), cell("from pathlib import Path\n\nDRIVE_DIR"), "print('DRIVE_DIR', DRIVE_DIR)"]
    )
    result = run_python(source, {**env, "PYTHONPATH": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    if mounted:
        assert "mounted /content/drive\nDRIVE_DIR /content/drive/MyDrive/llm-finetune-support\n" in result.stdout
    else:
        assert result.stdout.endswith("\nDRIVE_DIR None\n")
        assert "mounted" not in result.stdout


def test_colab_can_train_on_every_example():
    result = run_python(settings_cell("auto", colab_train_examples="None") + "\nprint(TRAIN_EXAMPLES)", COLAB)
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("None\n")
    assert "FULL RUN: the settings in configs/qwen3_4b_qlora.yaml" in result.stdout


@pytest.mark.parametrize(
    ("mode", "colab_train_examples", "error"),
    [
        ("Full", "6000", 'RUN_MODE must be "auto", "quick" or "full"'),
        ("auto", '"6000"', "COLAB_TRAIN_EXAMPLES must be a whole number above 0, or None"),
        ("auto", "0", "COLAB_TRAIN_EXAMPLES must be a whole number above 0, or None"),
    ],
)
def test_the_settings_refuse_unknown_values(mode: str, colab_train_examples: str, error: str):
    result = run_python(settings_cell(mode, colab_train_examples), COLAB)
    assert result.returncode == 1
    assert error in result.stderr


def notebook_run(
    tmp_path: Path,
    cells: list[str],
    *,
    drive: bool = True,
    quick_test: bool = False,
    train_examples: int | None = 6000,
    hub_model_id: str = "",
    env: dict[str, str] | None = None,
    stub: str = "",
    repo: Path = ROOT,
) -> subprocess.CompletedProcess[str]:
    """The config cell, then the given cells, in a working folder with a copy of configs/ (repo: the code)."""
    if not (tmp_path / "configs").exists():
        shutil.copytree(ROOT / "configs", tmp_path / "configs")
    setup = SETUP.format(
        quick_test=quick_test,
        train_examples=train_examples,
        hub_model_id=hub_model_id,
        drive_dir=f"Path({str(tmp_path / 'drive')!r})" if drive else None,
        root=str(repo),
    )
    return run_python("\n".join([setup, cell("import hashlib"), stub, *cells]), env, cwd=tmp_path)


def run_config(tmp_path: Path, **options: object) -> dict[str, object]:
    result = notebook_run(tmp_path, [SHOW_CONFIG], **options)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_a_colab_run_keeps_its_files_in_a_drive_folder_named_after_its_settings(tmp_path: Path):
    shown = run_config(tmp_path)
    run_dir = Path(str(shown["RUN_DIR"]))
    assert run_dir.parent == tmp_path / "drive"
    assert run_dir.name.startswith("full-run-")
    cfg = shown["cfg"]
    assert isinstance(cfg, dict)
    assert cfg["train"]["max_train_samples"] == 6000
    assert cfg["data"]["out_dir"] == str(run_dir / "data")
    assert cfg["train"]["output_dir"] == str(run_dir / "outputs" / "qwen3-4b-support-lora")
    assert cfg["eval"]["results_dir"] == str(run_dir / "results")
    assert cfg["export"]["output_dir"] == str(run_dir / "outputs")
    assert not cfg["export"]["merged_dir"].startswith(str(tmp_path))  # the 8 GB merge stays off Drive
    assert shown["EXPORTED_GGUF"] == str(run_dir / "outputs" / "qwen3-4b-support.Q4_K_M.gguf")
    assert yaml.safe_load((tmp_path / "configs" / "run.yaml").read_text(encoding="utf-8")) == cfg  # what steps read

    # The same settings find the same folder and file, also with an upload added later: that resumes the run.
    upload = run_config(tmp_path, hub_model_id="someone/support-bot")
    assert (upload["RUN_DIR"], upload["EXPORTED_GGUF"]) == (shown["RUN_DIR"], shown["EXPORTED_GGUF"])
    # Settings that change the results get a new folder, so they never reuse old results.
    assert run_config(tmp_path, train_examples=None)["RUN_DIR"] != shown["RUN_DIR"]


def test_a_run_says_when_the_code_that_makes_its_results_changed(tmp_path: Path):
    """The folder is named after the settings only, so that a later session finds the run after a push to
    GitHub (to resume it, or to upload its model). The run records its code version, to say when that push
    changed what makes the results: the steps that finished are kept, so the run would mix two versions."""
    repo = tmp_path / "repo"
    for folder in ("src", "data", "requirements"):
        shutil.copytree(ROOT / folder, repo / folder, ignore=shutil.ignore_patterns("__pycache__", "processed"))
    first = notebook_run(tmp_path, [SHOW_CONFIG], repo=repo)
    assert first.returncode == 0, first.stderr
    run_dir = json.loads(first.stdout.strip().splitlines()[-1])["RUN_DIR"]
    assert (Path(run_dir) / "code_version.json").is_file()
    changes = [
        ("src/export.py", False),  # the export and the summary come after the results
        ("src/run_summary.py", False),
        ("requirements/dev.txt", False),  # test tools
        ("src/common.py", True),  # the system prompt and the chat format
        ("data/out_of_scope.jsonl", True),
        ("requirements/train.txt", True),
    ]
    for changed, noted in changes:
        original = (repo / changed).read_bytes()
        (repo / changed).write_bytes(original + b"\n# changed\n")
        later = notebook_run(tmp_path, [SHOW_CONFIG], repo=repo)
        (repo / changed).write_bytes(original)  # each change on its own, so that none hides another
        assert later.returncode == 0, later.stderr
        assert json.loads(later.stdout.strip().splitlines()[-1])["RUN_DIR"] == run_dir, changed
        assert ("NOTE: this run started with code version" in later.stdout) is noted, changed


def git(*args: str, cwd: Path) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    return subprocess.run(["git", *identity, *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def test_running_the_notebook_again_gets_repo_ref_again(tmp_path: Path):
    """A fix pushed in the meantime, or another branch set in REPO_REF, is used without a new session."""
    origin = tmp_path / "origin"
    origin.mkdir()
    git("init", "--quiet", "--initial-branch", "main", cwd=origin)
    work = tmp_path / "work"
    work.mkdir()

    def commit_and_clone(subject: str, ref: str) -> str:
        if subject:
            with (origin / "history.txt").open("a", encoding="utf-8") as file:
                file.write(subject + "\n")
            git("add", ".", cwd=origin)
            git("commit", "--quiet", "-m", subject, cwd=origin)
        settings = f"ON_COLAB = False\nREPO_URL = {origin.as_uri()!r}\nREPO_REF = {ref!r}\n"
        result = run_python(settings + cell("import os\nimport shutil"), cwd=work)
        assert result.returncode == 0, result.stderr
        return result.stdout

    assert commit_and_clone("First version", "main").endswith(" First version\n\n")
    assert commit_and_clone("A fix", "main").endswith(" A fix\n\n")  # the folder is there: fetched again
    git("switch", "--quiet", "--create", "dependabot/pip/peft", cwd=origin)
    assert commit_and_clone("Bump peft", "dependabot/pip/peft").endswith(" Bump peft\n\n")


def test_without_drive_the_run_keeps_the_config_paths(tmp_path: Path):
    """On Kaggle (or when Google Drive is not mounted) the files stay on the machine, as in the config."""
    shown = run_config(tmp_path, drive=False, train_examples=None)
    assert shown["RUN_DIR"] == "None"
    cfg = shown["cfg"]
    assert isinstance(cfg, dict)
    assert cfg["train"]["max_train_samples"] is None
    assert (cfg["data"]["out_dir"], cfg["eval"]["results_dir"]) == ("data/processed", "results")
    assert shown["EXPORTED_GGUF"] == "outputs/qwen3-4b-support.Q4_K_M.gguf"
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "data" / "processed" / "stats.json").write_text("{}", encoding="utf-8")
    stub = STUB_RUN.format(export_code=0, gates_passed=True)
    steps = notebook_run(tmp_path, [cell('if not done(Path(cfg["data"]')], drive=False, stub=stub)
    assert steps.returncode == 0, steps.stderr
    assert "ran src/prepare_data.py" in steps.stdout  # without Drive every step runs, every time


def step_cells() -> list[str]:
    """Steps 1 to 4: data, baseline, training, then the tuned model's evaluation and the comparison."""
    starts = (
        'if not done(Path(cfg["data"]',
        'if not evaluated("base")',
        'if not done(Path(cfg["train"]',
        "from IPython",
    )
    return [cell(start) for start in starts]


def test_a_resumed_run_skips_the_steps_that_finished(tmp_path: Path):
    run_dir = Path(str(run_config(tmp_path)["RUN_DIR"]))
    for name in ("data/stats.json", "results/base_metrics.json", "results/REPORT.md"):
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text("{}", encoding="utf-8")
    stub = STUB_RUN.format(export_code=0, gates_passed=True)

    result = notebook_run(tmp_path, step_cells(), stub=stub)
    assert result.returncode == 0, result.stderr
    assert "ran src/prepare_data.py" not in result.stdout
    assert "--model base" not in result.stdout
    assert result.stdout.count("Done in an earlier session") == 2
    # Training was cut short: it continues from its last checkpoint in Drive.
    assert "ran src/train.py --config configs/run.yaml --resume\n" in result.stdout
    assert "ran src/evaluate.py --config configs/run.yaml --model tuned\n" in result.stdout

    for name in ("outputs/qwen3-4b-support-lora/training_summary.json", "results/tuned_metrics.json"):
        (run_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).write_text("{}", encoding="utf-8")
    result = notebook_run(tmp_path, step_cells(), stub=stub)
    assert result.returncode == 0, result.stderr
    assert "ran src/train.py" not in result.stdout
    assert "--model tuned" not in result.stdout
    assert "ran src/evaluate.py --config configs/run.yaml --compare\n" in result.stdout  # always: it is quick


def test_with_the_judge_on_an_evaluation_is_done_only_with_its_scores(tmp_path: Path):
    """evaluate.py saves the metrics before the LLM judge runs: a session can end in between."""
    metrics = Path(str(run_config(tmp_path)["RUN_DIR"])) / "results" / "base_metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text(json.dumps({"metrics": {}}), encoding="utf-8")
    baseline, stub = [cell('if not evaluated("base")')], STUB_RUN.format(export_code=0, gates_passed=True)
    with_judge = dict(ANTHROPIC_API_KEY="sk-ant-test")

    cut_short = notebook_run(tmp_path, baseline, stub=stub, env=with_judge)
    assert cut_short.returncode == 0, cut_short.stderr
    assert "base_metrics.json has no LLM judge scores yet, so this step runs again." in cut_short.stdout
    assert "ran src/evaluate.py --config configs/run.yaml --model base\n" in cut_short.stdout
    without_judge = notebook_run(tmp_path, baseline, stub=stub)
    assert "Done in an earlier session (base_metrics.json is there)" in without_judge.stdout
    assert "ran src/evaluate.py" not in without_judge.stdout
    metrics.write_text(json.dumps({"metrics": {}, "judge": {"model": "claude-opus-5-5"}}), encoding="utf-8")
    judged = notebook_run(tmp_path, baseline, stub=stub, env=with_judge)
    assert "Done in an earlier session (base_metrics.json is there)" in judged.stdout
    assert "ran src/evaluate.py" not in judged.stdout


def end_of_run(
    tmp_path: Path, gates_passed: bool, export_code: int, **options: object
) -> subprocess.CompletedProcess[str]:
    """The export cell, then the summary cell."""
    stub = STUB_RUN.format(export_code=export_code, gates_passed=gates_passed)
    cells = [cell("EXPORT_OK = None"), cell('assert run("src/run_summary.py"')]
    return notebook_run(tmp_path, cells, stub=stub, **options)


def test_a_failed_export_still_prints_the_summary_then_stops_the_run(tmp_path: Path):
    result = end_of_run(tmp_path, gates_passed=True, export_code=1, drive=False)
    assert "ran src/run_summary.py --config configs/run.yaml\n" in result.stdout
    assert result.returncode == 1
    assert "Step 5 (export) failed" in result.stderr


def test_the_summary_follows_a_good_export_or_failed_gates(tmp_path: Path):
    exported = end_of_run(tmp_path, gates_passed=True, export_code=0)
    assert exported.returncode == 0, exported.stderr
    assert "ran src/export.py --config configs/run.yaml\n" in exported.stdout
    gates_failed = end_of_run(tmp_path, gates_passed=False, export_code=1)
    assert gates_failed.returncode == 0, gates_failed.stderr
    assert "ran src/export.py" not in gates_failed.stdout  # skipped, so its exit code is never read
    assert "ran src/run_summary.py --config configs/run.yaml\n" in gates_failed.stdout


def test_a_quick_test_is_labelled_in_the_summary(tmp_path: Path):
    result = end_of_run(tmp_path, gates_passed=False, export_code=0, quick_test=True, train_examples=None)
    assert result.returncode == 0, result.stderr
    assert "ran src/export.py --config configs/run.yaml\n" in result.stdout  # exported anyway, never uploaded
    assert "ran src/run_summary.py --config configs/run.yaml --quick-test" in result.stdout


def test_a_resumed_run_does_not_export_again(tmp_path: Path):
    """A GGUF file in Drive was exported in an earlier session: it is uploaded, not made again,
    also when the upload is set up only after the export."""
    gguf = Path(str(run_config(tmp_path)["EXPORTED_GGUF"]))  # exported without HUB_MODEL_ID
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(b"GGUF")
    hub = {"hub_model_id": "someone/support-bot"}

    kept = end_of_run(tmp_path, gates_passed=True, export_code=1, **hub)  # no HF_TOKEN: nothing to do
    assert kept.returncode == 0, kept.stderr
    assert "ran src/export.py" not in kept.stdout
    assert "Not uploading: add the HF_TOKEN secret to upload." in kept.stdout
    with_token = dict(HF_TOKEN="hf_test")
    uploaded = end_of_run(tmp_path, gates_passed=True, export_code=0, env=with_token, **hub)
    assert uploaded.returncode == 0, uploaded.stderr
    assert "ran src/export.py --config configs/run.yaml --push-only\n" in uploaded.stdout
    failed = end_of_run(tmp_path, gates_passed=True, export_code=1, env=with_token, **hub)
    assert failed.returncode == 1
    assert "Step 5 (export) failed" in failed.stderr
