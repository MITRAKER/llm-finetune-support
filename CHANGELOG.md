# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/): MAJOR for changes that break how the
pipeline is used, MINOR for new features, PATCH for fixes.

## [Unreleased]

### Added

- `src/run_summary.py`, the notebook's last step: it prints one block to copy into the
  README, with the before/after table, the quality gates, the data and training details
  and the exported file, and saves it as `results/RUN_SUMMARY.md`.
- The notebook runs on Google Colab's free T4 (an **Open in Colab** badge in the README).
  On Colab, **Run all** gives the full run, and the run keeps its files in Google Drive,
  in a folder named after the settings that change the results: after a disconnect,
  **Run all** skips the steps that finished and continues training from its last
  checkpoint. The folder records the code version the run started with, and a later
  session with other code that makes the results says so. With the LLM judge on, an
  evaluation counts as finished only once the judge has scored it. The quick test does
  not use Drive, so it runs every step every time. To fit one free session, the full
  run on Colab trains on 6,000 of the 19,257 training examples (`COLAB_TRAIN_EXAMPLES`;
  `None` trains on all of them).
- `train.py --resume` continues from the newest complete checkpoint in
  `train.output_dir`, passing over one that a disconnect cut short. After a resume,
  `training_summary.json` records the step it resumed from, and its mean training loss
  counts the steps trained before the resume (the Trainer's own counts only the last
  session's steps but divides by all of them). A checkpoint saved in fp16 (on a T4) is
  not continued on a GPU that trains in bf16, which the Trainer cannot do: the error
  says to continue on the same type of GPU.

### Changed

- The Kaggle notebook runs without code changes: **Run All** in the editor runs the
  quick test, and **Save Version > Save & Run All** runs the full pipeline
  (`RUN_MODE = "auto"`; set it to `"quick"` or `"full"` to choose). A failed export
  no longer hides the results: the notebook prints the summary, then stops with the
  export's error.
- `export.py` copies the GGUF file under a temporary name and renames it when the copy
  is complete, so a copy cut short never looks like a finished export.
- Running the notebook again gets `REPO_REF` again, so a fix pushed in the meantime, or
  another branch set in `REPO_REF`, is used without starting a new session.
- The exported GGUF file is named after the training run on disk
  (`outputs/qwen3-4b-support.Q4_K_M.gguf`), and after the Hub repo only on the Hub, so
  an upload set up after the export (`--push-only`) finds the file.
- The notebook's GPU check says how to get a GPU when there is none, and the torch check
  runs in a new process, so the notebook never imports torch itself.

### Fixed

- The release workflow, run by hand, now refuses a tag typed as `-h` or `--help`
  instead of printing the helper's usage, passing its check and creating a stray tag.
  When the tag already exists on another commit, its error says how to finish a failed
  release (re-run that run), and CONTRIBUTING.md says the same.

## [0.1.0] - 2026-11-28

### Added

- Step 1, data preparation: cleans, deduplicates and splits the Bitext customer-support
  dataset (stratified by intent) into prompt-completion chat examples.
- Step 2, baseline evaluation: intent accuracy, ROUGE-L, invented-detail rate (phone
  numbers, emails, links, long numbers and amounts the customer did not give) and
  placeholder rate, plus 24 out-of-scope prompts and an optional Claude LLM judge.
- Step 3, QLoRA fine-tuning of Qwen3-4B-Instruct-2507 with Unsloth and TRL, with the
  loss on the answers only.
- Step 4, tuned evaluation with quality gates: `evaluate.py --compare` writes
  `results/REPORT.md` and exits with code 3 when the model must be retrained. Two of
  the gates check that the out-of-scope prompts did not get worse than with the base
  model. The comparison refuses a baseline that was scored on other questions or
  reference answers, with an intent classifier trained on other data, or with another
  reply length (`eval.max_new_tokens`), and it compares the LLM judge's scores only
  when the same judge graded both runs (the report says why when it cannot, or when
  the judge could not grade some replies). `eval.split` (or `--split`) evaluates on
  the validation split while you iterate, so the test set is used once, for the final
  report.
- Step 5, export to GGUF (q4_k_m) under a stable file name, upload to the Hugging Face
  Hub with a model card that includes the data counts, the system prompt, the
  evaluation report and the split it was measured on (`--push`, or `--push-only` to
  retry an upload without exporting again; both check that the token can write to
  the repos before any slow step, refuse to publish an adapter that was trained again
  after the report, and warn when the report is missing, out of date or not on the
  test split), and a Gradio demo for a free CPU Space that trims the chat history to
  the model's context window, counted in tokens.
- Kaggle notebook that runs the whole pipeline on a free GPU, and `make install-train`
  for any other CUDA machine, in a virtual or conda environment (it keeps a torch
  build that matches the NVIDIA driver).
- CI on every pull request: ruff, mypy, the NASA/JPL Power of Ten checker (including
  indirect recursion), the pre-commit hooks, unit tests on Python 3.11 to 3.13, an
  end-to-end CPU smoke test with coverage (Linux only; `make check-fast` runs the rest
  on macOS), and pip-audit of every requirements file and of the Space's Gradio.
- CodeQL scanning, Dependabot (it leaves the GPU stack that Unsloth caps to manual
  upgrades), pre-commit hooks (including secret scanning), issue and pull request
  templates, a release workflow that checks the tag against `pyproject.toml`,
  `CHANGELOG.md` and `CITATION.cff` (on a pushed tag, or by hand on `main`, where it
  creates the tag), and continuous deployment of the demo (after CI on `main`, or by
  hand on `main` only).
- LEARNING.md: a step-by-step lesson for every part of the project.
