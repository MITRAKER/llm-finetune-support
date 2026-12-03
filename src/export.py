"""Step 5: export the fine-tuned model for deployment.

1. Merge the LoRA adapter into the base model (16-bit) so it is one normal model
   (written to export.merged_dir; about 8 GB for a 4B model, so keep it on scratch disk).
2. Convert it to GGUF and quantize it to 4-bit (q4_k_m) for llama.cpp, so it
   runs on a laptop or a free CPU Space (about 2.5 GB). The file is copied to
   export.output_dir under a stable name, such as qwen3-4b-support.Q4_K_M.gguf.
3. Optionally upload the adapter and the GGUF file to the Hugging Face Hub,
   with a model card that reports the evaluation results. On the Hub the file
   is named after the repo, such as support-bot.Q4_K_M.gguf.

Needs a GPU with Unsloth for steps 1 and 2 (run it in the notebook, on Colab or Kaggle, after training).

Usage:
    python src/export.py --config configs/qwen3_4b_qlora.yaml
    HF_TOKEN=... python src/export.py --config configs/qwen3_4b_qlora.yaml --push
    # if the upload failed: upload the files exported before, without exporting again
    HF_TOKEN=... python src/export.py --config configs/qwen3_4b_qlora.yaml --push-only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from common import REPORT_INFO_FILE, SYSTEM_PROMPT, adapter_digest, adapter_path, file_digest, load_config

MODEL_CARD_TEMPLATE = Path(__file__).resolve().parent.parent / "docs" / "MODEL_CARD.md"


def gguf_search_dirs(save_dir: str | Path) -> list[Path]:
    """Folders where the converter may have written the GGUF files.

    Unsloth 2026.x writes the 16-bit merge into save_dir and the GGUF files into
    a sibling folder named "<save_dir>_gguf". Older versions wrote both into
    save_dir. We look in both, so the script works with either.
    """
    save_dir = Path(save_dir)
    return [save_dir.with_name(save_dir.name + "_gguf"), save_dir]


def select_gguf(files: Sequence[str | Path], quantization: str) -> Path:
    """The file for this quantization among the converter's output files."""
    paths = [Path(f) for f in files if str(f).lower().endswith(".gguf")]
    matches = [p for p in paths if quantization.lower() in p.name.lower()]
    if not matches:
        raise FileNotFoundError(f"No {quantization} GGUF file among {[p.name for p in paths]}")
    return matches[0]


def find_gguf(directories: Sequence[str | Path], quantization: str) -> Path:
    """Search folders for the GGUF file (for converters that do not say where they wrote it)."""
    found: list[Path] = []
    for directory in directories:
        if Path(directory).is_dir():
            found.extend(sorted(Path(directory).rglob("*.gguf")))
    try:
        return select_gguf(found, quantization)
    except FileNotFoundError:
        raise FileNotFoundError(f"No {quantization} GGUF file in {[str(d) for d in directories]}") from None


def run_gguf_name(cfg: dict[str, Any]) -> str:
    """The GGUF file's name on disk, after the training run, e.g. "qwen3-4b-support.Q4_K_M.gguf".

    The converter names the file after the base model, which would make it look like
    the stock model, so we choose a stable name of our own. It does not depend on
    export.hub_model_id: an upload set up after the export must find the file.
    """
    stem = Path(cfg["train"]["output_dir"]).name.removesuffix("-lora")
    return f"{stem}.{cfg['export']['gguf_quantization'].upper()}.gguf"


def hub_gguf_name(cfg: dict[str, Any]) -> str:
    """The GGUF file's name on the Hub, after the repo, e.g. "support-bot.Q4_K_M.gguf".

    The demo app finds the file with the pattern "*Q4_K_M.gguf". Without a Hub repo,
    it is the name on disk (run_gguf_name).
    """
    ecfg = cfg["export"]
    if not ecfg["hub_model_id"]:
        return run_gguf_name(cfg)
    return f"{ecfg['hub_model_id'].split('/')[-1]}.{ecfg['gguf_quantization'].upper()}.gguf"


def adapter_dir(cfg: dict[str, Any]) -> Path:
    """The adapter that step 3 saved: what export() merges and push_to_hub() uploads."""
    return adapter_path(cfg)


def exported_gguf(cfg: dict[str, Any]) -> Path:
    """Where export() puts the final GGUF file."""
    return Path(cfg["export"]["output_dir"]) / run_gguf_name(cfg)


def push_settings(cfg: dict[str, Any]) -> tuple[str, str]:
    """The Hub repo and token for an upload. Checked before any slow work starts."""
    repo = cfg["export"]["hub_model_id"]
    token = os.environ.get("HF_TOKEN")
    if not repo or "/" not in repo:
        raise ValueError("Set export.hub_model_id in the config (like 'your-name/qwen3-4b-support') to upload.")
    if not token:
        raise ValueError("Set the HF_TOKEN environment variable (a token with write access) to upload.")
    return repo, token


def read_json_or_empty(path: Path) -> dict[str, Any]:
    """A JSON file as a dict, or {} when the step that writes it has not run yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def count_text(value: Any) -> str:
    """A row count for the model card, such as "19,257", or "n/a" when it is unknown."""
    return f"{value:,}" if isinstance(value, int) else "n/a"


def data_card(cfg: dict[str, Any]) -> dict[str, str]:
    """Row counts for the model card: what data cleaning removed, and what training used.

    stats.json (step 1) has the count after each cleaning step and each split.
    training_summary.json (step 3) has the number of examples training really used,
    which is smaller than the train split when train.max_train_samples is set.
    """
    stats = read_json_or_empty(Path(cfg["data"]["out_dir"]) / "stats.json")
    summary = read_json_or_empty(Path(cfg["train"]["output_dir"]) / "training_summary.json")
    keys = ["raw", "after_length_filter", "after_dedupe", "train", "validation", "test", "n_intents"]
    values = {f"rows_{key}": count_text(stats.get(key)) for key in keys}
    values["train_examples"] = count_text(summary.get("train_examples", stats.get("train")))
    return values


def results_split(cfg: dict[str, Any], results_dir: str | Path) -> str:
    """The split that REPORT.md, the numbers on the model card, was measured on.

    evaluate.py --compare records it next to the report: the config cannot say, because
    --split overrides it, and the metrics files cannot either, because they can be newer
    than the report. Before any comparison has run, it is the config's split.
    """
    info = read_json_or_empty(Path(results_dir) / REPORT_INFO_FILE)
    return str(info.get("split", cfg["eval"].get("split", "test")))


def report_is_stale(results_dir: str | Path) -> bool:
    """Whether a metrics file changed after REPORT.md was written, so the report shows old numbers.

    This happens when a model is evaluated again (after retraining, or on another split)
    and the comparison is not run again, or is refused.
    """
    results = Path(results_dir)
    info = read_json_or_empty(results / REPORT_INFO_FILE)
    names = ("base_metrics", "tuned_metrics")
    return any((results / f"{n}.json").exists() and info.get(n) != file_digest(results / f"{n}.json") for n in names)


def check_report(cfg: dict[str, Any]) -> None:
    """Refuse to publish an adapter that REPORT.md does not describe.

    Training again (step 3) overwrites the adapter in the same folder. Without a new
    evaluation, the model card would show the previous adapter's numbers and verdict.
    """
    info = read_json_or_empty(Path(cfg["eval"]["results_dir"]) / REPORT_INFO_FILE)
    reported, current = info.get("adapter_digest"), adapter_digest(adapter_dir(cfg))
    if reported and current and reported != current:
        raise ValueError(
            f"The adapter in {adapter_dir(cfg)} changed after REPORT.md was written (it was trained again), "
            "so the model card would show another adapter's numbers. Evaluate it before you publish: "
            "evaluate.py --model tuned, then evaluate.py --compare."
        )


def push_warnings(cfg: dict[str, Any]) -> list[str]:
    """Warnings for --push: reasons why the numbers on the model card may not be the final ones."""
    results = Path(cfg["eval"]["results_dir"])
    if not (results / "REPORT.md").exists():
        return ["Warning: there is no evaluation report yet, so the model card will have no numbers. Run step 4 first."]
    warnings = []
    if report_is_stale(results):
        warnings.append(
            "Warning: a model was evaluated again after REPORT.md was written, and the model card shows "
            "REPORT.md, not the newer results. To publish those, run evaluate.py --compare, then --push-only."
        )
    split = results_split(cfg, results)
    if split != "test":
        warnings.append(
            f"Warning: the evaluation report is on the {split} split, and the model card will say so. "
            "Before you publish final numbers, evaluate both models on the test split and compare again."
        )
    return warnings


def render_model_card(cfg: dict[str, Any], results_dir: str | Path, template: Path = MODEL_CARD_TEMPLATE) -> str:
    """Fill the model card template with the config, the data counts and the evaluation report."""
    report_path = Path(results_dir) / "REPORT.md"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else "_Evaluation not run yet._"
    values = {
        **data_card(cfg),
        "base_model": cfg["model"]["name"],
        "hub_model_id": cfg["export"]["hub_model_id"] or "local",
        "dataset": cfg["data"]["source"],
        "eval_split": results_split(cfg, results_dir),
        "lora_r": str(cfg["lora"]["r"]),
        "lora_alpha": str(cfg["lora"]["alpha"]),
        "learning_rate": str(cfg["train"]["learning_rate"]),
        "epochs": str(cfg["train"]["num_train_epochs"]),
        "quantization": cfg["export"]["gguf_quantization"],
        "gguf_file": hub_gguf_name(cfg),
        "system_prompt": SYSTEM_PROMPT,
        "evaluation_report": report.replace("# Evaluation report", "").strip(),
    }
    text = template.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def export(cfg: dict[str, Any]) -> Path:  # pragma: no cover - needs a CUDA GPU
    """Merge, convert and quantize; return the GGUF file, copied to export.output_dir."""
    import unsloth  # noqa: F401  # import first so it can patch transformers
    from unsloth import FastLanguageModel

    ecfg = cfg["export"]
    # Loading the adapter folder (not the base model) makes Unsloth attach the adapter properly,
    # so save_pretrained_gguf merges it into the base weights before converting.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir(cfg)), max_seq_length=cfg["model"]["max_seq_length"], load_in_4bit=True
    )
    result = model.save_pretrained_gguf(ecfg["merged_dir"], tokenizer, quantization_method=ecfg["gguf_quantization"])
    # Unsloth returns the files it wrote (it may move the output to scratch disk when space is short).
    files = result.get("gguf_files") if isinstance(result, dict) else None
    if files:
        produced = select_gguf(files, ecfg["gguf_quantization"])
    else:
        produced = find_gguf(gguf_search_dirs(ecfg["merged_dir"]), ecfg["gguf_quantization"])
    target = exported_gguf(cfg)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Copy under a temporary name, then rename: a copy cut short (a session that ends, a full
    # Google Drive) never leaves a file that looks like a finished export.
    partial = target.with_name(target.name + ".partial")
    shutil.copyfile(produced, partial)
    partial.replace(target)
    print(f"GGUF model: {target} ({target.stat().st_size / 1e9:.2f} GB)")
    return target


def create_hub_repos(api: Any, repo: str) -> tuple[str, str]:
    """Create the adapter and GGUF repos (if needed) and check that the token may write to them.

    Run it before the slow export, so a read-only token fails in seconds. create_repo
    alone does not catch it: when the repo already exists, create_repo(exist_ok=True)
    succeeds even for a token that cannot write there, so we ask the Hub explicitly.
    """
    adapter_repo, gguf_repo = f"{repo}-lora", f"{repo}-GGUF"
    for target in (adapter_repo, gguf_repo):
        api.create_repo(target, exist_ok=True)
        api.auth_check(target, write=True)  # raises an HTTP error when the token cannot write
    return adapter_repo, gguf_repo


def push_to_hub(cfg: dict[str, Any], gguf: Path) -> dict[str, str]:
    """Upload the adapter folder, the GGUF file and the model card."""
    from huggingface_hub import HfApi

    repo, token = push_settings(cfg)
    check_report(cfg)
    if not gguf.is_file() or not adapter_dir(cfg).is_dir():
        raise FileNotFoundError(f"Nothing to upload: export first (missing {gguf} or {adapter_dir(cfg)}).")
    api = HfApi(token=token)
    adapter_repo, gguf_repo = create_hub_repos(api, repo)
    # The small adapter, for people who use transformers + peft (not the pickled training arguments).
    api.upload_folder(
        repo_id=adapter_repo,
        folder_path=str(adapter_dir(cfg)),
        ignore_patterns=["training_args.bin"],
        commit_message="Upload the LoRA adapter",
    )
    api.upload_file(path_or_fileobj=str(gguf), path_in_repo=hub_gguf_name(cfg), repo_id=gguf_repo)
    card = render_model_card(cfg, cfg["eval"]["results_dir"])
    for target in (gguf_repo, adapter_repo):
        api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=target)
    print(f"Pushed https://huggingface.co/{gguf_repo} and https://huggingface.co/{adapter_repo}")
    return {"gguf_repo": gguf_repo, "adapter_repo": adapter_repo}


def main(argv: list[str] | None = None) -> dict[str, str]:  # pragma: no cover - needs a CUDA GPU
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--push", action="store_true", help="export, then upload to the Hugging Face Hub")
    mode.add_argument("--push-only", action="store_true", help="upload the files a previous export wrote")
    parser.add_argument("--merged-dir", help="override export.merged_dir (put it on scratch disk on Kaggle)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.merged_dir:
        cfg["export"]["merged_dir"] = args.merged_dir
    if args.push or args.push_only:
        from huggingface_hub import HfApi

        repo, token = push_settings(cfg)  # before the slow export: a missing setting fails in seconds
        check_report(cfg)
        create_hub_repos(HfApi(token=token), repo)
        for warning in push_warnings(cfg):
            print(warning)
    gguf = exported_gguf(cfg) if args.push_only else export(cfg)
    outputs = {"adapter": str(adapter_dir(cfg)), "gguf": str(gguf)}
    if args.push or args.push_only:
        outputs.update(push_to_hub(cfg, gguf))
        for warning in push_warnings(cfg):  # again: the export's output has scrolled them away
            print(warning)
    return outputs


if __name__ == "__main__":  # pragma: no cover
    main()
