"""Tests for run_summary.py: the block the Kaggle notebook prints at the end of a run."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

import evaluate
import run_summary
from common import load_config

GATES = {
    "min_intent_accuracy": 0.85,
    "min_intent_accuracy_gain": 0.05,
    "max_invented_detail_rate": 0.05,
    "min_rouge_l_gain": 0.05,
    "max_oos_invented_detail_increase": 0.05,
    "max_oos_judge_acceptable_drop": 0.10,
}
FINISHED = datetime(2026, 12, 3, 14, 5, tzinfo=UTC)
TRAINING_SUMMARY = {
    "train_examples": 19257,
    "parameters": {"trainable": 33030144, "total": 4055498240, "trainable_pct": 0.8145},
    "train_loss": 0.51234,
    "eval_loss": 0.43219,
    "global_steps": 1204,
    "runtime_minutes": 171.42,
    "environment": {
        "git_commit": "abc1234",
        "packages": {"torch": "2.9.1", "transformers": "5.17.0", "trl": "1.15.0", "peft": "0.21.3", "unsloth": None},
    },
}


def metrics(intent: float, rouge: float) -> dict[str, Any]:
    """A metrics file as evaluate.py writes it, with the fields compare() reads."""
    return {
        "split": "test",
        "sample_fingerprint": "abc123",
        "metrics": {
            "n": 300,
            "intent_accuracy": intent,
            "rouge_l": rouge,
            "invented_detail_rate": 0.01,
            "placeholder_rate": 0.5,
            "avg_words": 80.0,
        },
        "intent_classifier_reference_accuracy": 0.97,
        "out_of_scope": {"n": 24, "invented_detail_rate": 0.0417},
    }


def make_run(tmp_path: Path, steps: tuple[str, ...] = ("data", "train", "export")) -> Path:
    """A config in tmp_path, a real REPORT.md from step 4, and the files of the other steps."""
    cfg = load_config("configs/qwen3_4b_qlora.yaml")
    cfg["data"]["out_dir"] = str(tmp_path / "data")
    cfg["train"]["output_dir"] = str(tmp_path / "outputs" / "qwen3-4b-support-lora")
    cfg["eval"]["results_dir"] = str(tmp_path / "results")
    cfg["export"]["output_dir"] = str(tmp_path / "outputs")
    results = Path(cfg["eval"]["results_dir"])
    results.mkdir()
    (results / "base_metrics.json").write_text(json.dumps(metrics(0.62, 0.21)), encoding="utf-8")
    (results / "tuned_metrics.json").write_text(json.dumps(metrics(0.93, 0.47)), encoding="utf-8")
    assert evaluate.compare({"eval": {"results_dir": str(results), "gates": GATES}}) == 0
    if "data" in steps:
        stats = {"raw": 26872, "after_dedupe": 24072, "train": 19257, "validation": 2407, "test": 2408}
        Path(cfg["data"]["out_dir"]).mkdir()
        (Path(cfg["data"]["out_dir"]) / "stats.json").write_text(json.dumps({**stats, "n_intents": 27}), "utf-8")
    if "train" in steps:
        Path(cfg["train"]["output_dir"]).mkdir(parents=True)
        summary_file = Path(cfg["train"]["output_dir"]) / "training_summary.json"
        summary_file.write_text(json.dumps(TRAINING_SUMMARY), encoding="utf-8")
    if "export" in steps:
        (tmp_path / "outputs" / "qwen3-4b-support.Q4_K_M.gguf").write_bytes(b"GGUF")
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return config


def test_the_summary_of_a_full_run_has_the_table_and_every_step(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = make_run(tmp_path)
    capsys.readouterr()  # drop what step 4 printed
    assert run_summary.main(["--config", str(config)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(run_summary.START_MARK + "\n")
    assert printed.endswith("\n" + run_summary.END_MARK + "\n")
    text = (tmp_path / "results" / run_summary.SUMMARY_FILE).read_text(encoding="utf-8")
    assert printed == f"{run_summary.START_MARK}\n{text}{run_summary.END_MARK}\n"  # the file is the copied block
    assert text.startswith("# Fine-tuning run summary\n\nFull run: these are the numbers for the README.\n")
    assert "Base model: unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit." in text
    assert "# Evaluation report" not in text  # one heading, not two
    assert "| Intent accuracy (higher is better) | 0.620 | 0.930 | +0.310 |" in text
    assert "**Quality gates: PASS: ready to export**" in text
    assert "Data: 26,872 rows, 24,072 after cleaning and deduplication, 27 intents; split 19,257 train" in text
    assert "Training: 1,204 steps on 19,257 examples in 171 minutes; mean training loss 0.512" in text
    assert "validation loss 0.432." in text
    assert "Trainable parameters: 33,030,144 of 4,055,498,240 (0.8145%)." in text
    # A library that was not installed (None) is left out rather than printed as "None".
    assert "Code: commit abc1234; torch 2.9.1, transformers 5.17.0, trl 1.15.0, peft 0.21.3." in text
    assert f"Export: {tmp_path / 'outputs' / 'qwen3-4b-support.Q4_K_M.gguf'} (0.0 GB)." in text
    assert "Warning" not in text


def test_a_quick_test_says_its_numbers_are_not_results(tmp_path: Path):
    cfg = load_config(make_run(tmp_path))
    cfg["train"]["max_steps"], cfg["eval"]["n_samples"] = 60, 50  # what the notebook sets for a quick test
    text = run_summary.build_summary(cfg, quick_test=True, finished=FINISHED)
    assert "QUICK TEST: 60 training steps and 50 test examples" in text
    assert "These numbers do not belong in the README." in text
    assert "Full run" not in text
    assert "Finished 2026-12-03 14:05 UTC." in text
    cfg["train"]["max_steps"] = -1  # no step limit: the note must not say "-1 training steps"
    assert "QUICK TEST: shortened training and 50 test examples" in run_summary.run_note(cfg, quick_test=True)


def test_missing_steps_are_named_instead_of_failing(tmp_path: Path):
    """A run that stopped after step 4 (or skipped the export) still gets its table printed."""
    cfg = load_config(make_run(tmp_path, steps=()))
    text = run_summary.build_summary(cfg, quick_test=False, finished=FINISHED)
    assert "| Intent accuracy (higher is better) | 0.620 | 0.930 | +0.310 |" in text
    assert "Data: n/a rows" in text
    assert "Training: no training_summary.json, so step 3 did not finish." in text
    assert "Export: no GGUF file, so step 5 was skipped or failed." in text


def test_values_a_step_did_not_record_show_as_unknown(tmp_path: Path):
    cfg = load_config(make_run(tmp_path, steps=("data",)))
    summary_file = Path(cfg["train"]["output_dir"]) / "training_summary.json"
    summary_file.parent.mkdir(parents=True)
    summary_file.write_text(json.dumps({"train_loss": 0.5, "eval_loss": None, "environment": {}}), "utf-8")
    text = run_summary.build_summary(cfg, quick_test=False, finished=FINISHED)
    assert "Training: n/a steps on n/a examples in n/a minutes; mean training loss 0.500" in text
    assert "validation loss n/a." in text
    assert "Trainable parameters: n/a of n/a (n/a%)." in text
    assert "Code: commit unknown; library versions unknown." in text


def test_a_resumed_training_says_its_time_covers_the_last_session(tmp_path: Path):
    cfg = load_config(make_run(tmp_path))
    summary_file = Path(cfg["train"]["output_dir"]) / "training_summary.json"
    summary_file.write_text(
        json.dumps({**TRAINING_SUMMARY, "resumed_from_step": 1100, "runtime_minutes": 14.6}), "utf-8"
    )
    text = run_summary.build_summary(cfg, quick_test=False, finished=FINISHED)
    assert (
        "Training: 1,204 steps on 19,257 examples in 15 minutes, resumed from step 1,100 (the time of earlier "
        "sessions is not included); mean training loss 0.512, validation loss 0.432."
    ) in text


def test_a_report_older_than_the_metrics_is_flagged(tmp_path: Path):
    """The model was evaluated again, but the comparison did not run again (or was refused)."""
    config = make_run(tmp_path)
    (tmp_path / "results" / "tuned_metrics.json").write_text(json.dumps(metrics(0.95, 0.5)), encoding="utf-8")
    text = run_summary.build_summary(load_config(config), quick_test=False, finished=FINISHED)
    assert run_summary.STALE_REPORT_NOTE in text


def test_no_summary_before_step_4(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    config = make_run(tmp_path)
    (tmp_path / "results" / "REPORT.md").unlink()
    assert run_summary.main(["--config", str(config)]) == 1
    captured = capsys.readouterr()
    assert "the run stopped before step 4 (evaluate.py --compare)" in captured.err
    assert run_summary.START_MARK not in captured.out
    assert not (tmp_path / "results" / run_summary.SUMMARY_FILE).exists()


def test_number_text():
    assert run_summary.number_text(0.51234) == "0.512"
    assert run_summary.number_text(171.6, 0) == "172"
    assert run_summary.number_text(None) == "n/a"
    assert run_summary.number_text("0.5") == "n/a"
