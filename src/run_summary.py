"""Print one block that sums up a pipeline run, ready to copy into the README.

The notebook (on Colab or Kaggle) runs this last, so the end of a run shows everything
needed to report it: the before/after table and the quality gates from results/REPORT.md
(step 4), the data and training details (steps 1 and 3), and the exported GGUF file
(step 5). The same text is saved as RUN_SUMMARY.md next to REPORT.md, which a full run on
Colab keeps in Google Drive and Kaggle keeps with the notebook version.

Usage:
    python src/run_summary.py --config configs/run.yaml [--quick-test]
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common import load_config
from export import count_text, data_card, exported_gguf, read_json_or_empty, report_is_stale

SUMMARY_FILE = "RUN_SUMMARY.md"
START_MARK = "==================== COPY FROM HERE ===================="
END_MARK = "===================== COPY TO HERE ====================="
LIBRARIES = ("torch", "transformers", "trl", "peft", "unsloth")
FULL_RUN_NOTE = "Full run: these are the numbers for the README."
STALE_REPORT_NOTE = (
    "Warning: a model was evaluated again after REPORT.md was written, so the table above shows "
    "older numbers. Run evaluate.py --compare again, then this script."
)


def number_text(value: Any, digits: int = 3) -> str:
    """A number such as 0.512, or "n/a" when the step did not record it."""
    return f"{value:.{digits}f}" if isinstance(value, int | float) else "n/a"


def run_note(cfg: dict[str, Any], quick_test: bool) -> str:
    """What kind of run the numbers come from, so a quick test is never reported as a result."""
    if not quick_test:
        return FULL_RUN_NOTE
    steps = cfg["train"]["max_steps"]
    training = f"{steps} training steps" if isinstance(steps, int) and steps > 0 else "shortened training"
    return (
        f"QUICK TEST: {training} and {cfg['eval']['n_samples']} {cfg['eval']['split']} examples, only to check "
        "that every step works. These numbers do not belong in the README."
    )


def data_line(cfg: dict[str, Any]) -> str:
    """Row counts from stats.json (step 1)."""
    counts = data_card(cfg)
    return (
        f"Data: {counts['rows_raw']} rows, {counts['rows_after_dedupe']} after cleaning and deduplication, "
        f"{counts['rows_n_intents']} intents; split {counts['rows_train']} train, "
        f"{counts['rows_validation']} validation, {counts['rows_test']} test."
    )


def training_lines(summary: dict[str, Any]) -> list[str]:
    """How the model was trained, from training_summary.json (step 3)."""
    if not summary:
        return ["Training: no training_summary.json, so step 3 did not finish."]
    params = summary.get("parameters", {})
    environment = summary.get("environment", {})
    packages = environment.get("packages", {})
    versions = ", ".join(f"{name} {packages[name]}" for name in LIBRARIES if packages.get(name))
    minutes = f"in {number_text(summary.get('runtime_minutes'), 0)} minutes"
    resumed = summary.get("resumed_from_step")
    if isinstance(resumed, int):  # the time covers the last session only
        minutes = f"{minutes}, resumed from step {resumed:,} (the time of earlier sessions is not included)"
    return [
        f"Training: {count_text(summary.get('global_steps'))} steps on {count_text(summary.get('train_examples'))} "
        f"examples {minutes}; mean training loss "
        f"{number_text(summary.get('train_loss'))}, validation loss {number_text(summary.get('eval_loss'))}.",
        f"Trainable parameters: {count_text(params.get('trainable'))} of {count_text(params.get('total'))} "
        f"({params.get('trainable_pct', 'n/a')}%).",
        f"Code: commit {environment.get('git_commit') or 'unknown'}; {versions or 'library versions unknown'}.",
    ]


def export_line(cfg: dict[str, Any]) -> str:
    """The GGUF file that step 5 wrote, if any."""
    gguf = exported_gguf(cfg)
    if not gguf.is_file():
        return "Export: no GGUF file, so step 5 was skipped or failed."
    return f"Export: {gguf} ({gguf.stat().st_size / 1e9:.1f} GB)."


def build_summary(cfg: dict[str, Any], quick_test: bool, finished: datetime) -> str:
    """The summary text. Raises FileNotFoundError when step 4 has not written its report."""
    results = Path(cfg["eval"]["results_dir"])
    report = results / "REPORT.md"
    if not report.is_file():
        raise FileNotFoundError(f"{report} is missing: the run stopped before step 4 (evaluate.py --compare)")
    evaluation = report.read_text(encoding="utf-8").strip().removeprefix("# Evaluation report").strip()
    summary = read_json_or_empty(Path(cfg["train"]["output_dir"]) / "training_summary.json")
    lines = [
        "# Fine-tuning run summary",
        "",
        run_note(cfg, quick_test),
        f"Base model: {cfg['model']['name']}. Finished {finished:%Y-%m-%d %H:%M} UTC.",
        "",
        evaluation,
        "",
        *([STALE_REPORT_NOTE, ""] if report_is_stale(results) else []),
        data_line(cfg),
        *training_lines(summary),
        export_line(cfg),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick-test", action="store_true", help="label the numbers as a quick test")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        text = build_summary(cfg, args.quick_test, datetime.now(UTC))
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    (Path(cfg["eval"]["results_dir"]) / SUMMARY_FILE).write_text(text + "\n", encoding="utf-8")
    print("\n".join([START_MARK, text, END_MARK]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
