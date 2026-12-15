# Customer support assistant: fine-tuning a small open LLM with QLoRA

[![CI](https://github.com/MITRAKER/llm-finetune-support/actions/workflows/ci.yml/badge.svg)](https://github.com/MITRAKER/llm-finetune-support/actions/workflows/ci.yml)
[![CodeQL](https://github.com/MITRAKER/llm-finetune-support/actions/workflows/codeql.yml/badge.svg)](https://github.com/MITRAKER/llm-finetune-support/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml)
[![Coding standard: NASA/JPL Power of Ten](https://img.shields.io/badge/coding%20standard-NASA%2FJPL%20Power%20of%20Ten-0b3d91)](docs/CODING_STANDARD.md)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MITRAKER/llm-finetune-support/blob/main/notebooks/kaggle_pipeline.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/notebooks/welcome?src=https://github.com/MITRAKER/llm-finetune-support/blob/main/notebooks/kaggle_pipeline.ipynb)

An end-to-end, reproducible fine-tuning project: a 4-billion-parameter open model
(Qwen3-4B-Instruct-2507) is trained with QLoRA on one **free** GPU to answer
customer-support questions for an online store, measured against the untuned base
model, gated by quality checks, exported to a 4-bit GGUF file and served by a demo
that runs on a free CPU.

The model is trained not to invent store details. Where a phone number, order
number or URL belongs, it writes a placeholder such as `{{Order Number}}`, and the
application fills it from real data. It can still slip, so how often a reply
contains an invented detail is measured and gated.

New to fine-tuning? [LEARNING.md](LEARNING.md) walks through every step: what was
built, why, and the concepts behind it.

> **Why it's built this way:** [the story behind the build](#the-story-behind-the-build)
> covers the thinking, the tools I chose and the ones I passed on, and what I learned.

## Pipeline

```mermaid
flowchart LR
    A["Bitext dataset<br/>26,872 Q&A pairs"] --> B["1. Prepare data<br/>clean, dedupe, split"]
    B --> C["2. Baseline<br/>base model, same prompt"]
    B --> D["3. Fine-tune<br/>QLoRA, Unsloth + TRL, free T4"]
    D --> E["4. Evaluate<br/>metrics + optional LLM judge"]
    C --> F{"Quality gates"}
    E --> F
    F -- "fail: exit code 3" --> G["Fix data or<br/>hyperparameters"]
    G -- hyperparameters --> D
    G -- "data (then redo 2 as well)" --> B
    F -- pass --> H["5. Export<br/>merge + GGUF q4_k_m"]
    H --> I["Hugging Face Hub<br/>adapter, GGUF, model card"]
    I --> J["Gradio demo<br/>free CPU Space"]
```

| Step | Script | Runs on | Time on a T4 |
|---|---|---|---|
| 1. Prepare data | `src/prepare_data.py` | CPU | 1 minute |
| 2. Baseline evaluation | `src/evaluate.py --model base` | GPU | about 15 minutes |
| 3. QLoRA fine-tuning | `src/train.py` | GPU | about 3 hours |
| 4. Evaluation and quality gates | `src/evaluate.py --model tuned`, then `--compare` | GPU | about 15 minutes |
| 5. Export to GGUF and upload | `src/export.py [--push]` | GPU | about 20 minutes |
| 6. Summary of the run | `src/run_summary.py` | CPU | seconds |
| Demo | `app/app.py` | CPU | |

Times are estimates for the full dataset (19,257 training examples). The full run on
Colab trains on 6,000 of them (about 1 hour), so that it fits in one free session. Run
the notebook's quick test first to measure your own.

## Results

The first full Kaggle run (version 2) trained on all 19,257 training examples
and completed 1,204 steps in one epoch on a Tesla T4. It finished on December 4,
2026 (Eastern time) in 2 hours, 45 minutes, and 35 seconds using revision `6dcfc79`.
Step 4 evaluated the prompted base model and the fine-tuned model on the same
300 sampled test examples and 24 out-of-scope prompts.

| Metric | Base model | Fine-tuned | Quality gate |
|---|---|---|---|
| Intent accuracy | 0.820 | 0.967 | at least 0.85, and at least +0.05 over the base model |
| ROUGE-L against the reference answer | 0.224 | 0.463 | at least +0.05 over the base model |
| Invented-detail rate (lower is better) | 0.060 | 0.000 | at most 0.05 |
| Uses placeholders | 0.763 | 0.450 | |
| Out-of-scope prompts: invented-detail rate | 0.000 | 0.000 | at most +0.05 over the base model |
| LLM judge: acceptable as sent (optional) | Not run | Not run | |
| LLM judge, out-of-scope prompts: acceptable (optional) | Not run | Not run | at most 0.10 below the base model |

All applicable automated quality gates passed. The intent classifier agreed
with the labeled intents on 99.3% of reference answers. The invented-detail rates
come from the automated detector on the evaluated samples. The notebook exported
`outputs/qwen3-4b-support.Q4_K_M.gguf` (2.50 GB) to its Kaggle outputs.

[Watch the 33-second walkthrough of the saved Kaggle results](docs/kaggle-results-walkthrough.mp4).

If any gate fails, `evaluate.py --compare` exits with code 3 and lists the reasons.
In a full run the notebook then skips the export: the fix is better data or
hyperparameters, then retraining. The quick test exports anyway, to check that the
export step works, and never uploads.

## Quick start

### Train on a free GPU

The same notebook runs on Google Colab and on Kaggle, with no code change.

**Google Colab** (a Google account is enough):

1. Click **Open in Colab** above, then **Runtime > Run all**. The notebook asks for a T4
   GPU; if Colab warns that it was not written by Google, click **Run anyway**.
2. Allow access to Google Drive when asked. The run keeps its files there, in
   `MyDrive/llm-finetune-support`, so after a disconnect **Run all** continues where it
   stopped: finished steps are skipped and training resumes from its last checkpoint.
3. Keep the tab open for about 2 hours. To fit in one free session, the full run on
   Colab trains on 6,000 of the 19,257 training examples; set
   `COLAB_TRAIN_EXAMPLES = None` in the settings cell to train on all of them.
4. The last cell prints the before/after table, the quality gates and the training
   details between `COPY FROM HERE` and `COPY TO HERE`, and saves them as
   `RUN_SUMMARY.md` in the run's folder in Drive.

**Kaggle** (a phone-verified account, 30 free GPU hours per week):

1. Click **Open in Kaggle** above, and set **Accelerator: GPU T4 x2** and **Internet: on**.
2. Click **Run All** for a quick test (30 to 40 minutes; keep the tab open). Then use
   **Save Version > Save & Run All (Commit)** for the full run (4 to 5 hours), which
   keeps running after you close the tab. The notebook runs the quick test in the
   editor and the full run in a saved version.
3. When the version has finished, open it. Its last cell prints the same summary, also
   saved as `results/RUN_SUMMARY.md`.

On both, the secrets `HF_TOKEN` (to upload the model), `WANDB_API_KEY` (loss curves) and
`ANTHROPIC_API_KEY` (LLM judge) are optional; the notebook's introduction says where
to add them.

### Work on the code without a GPU

```bash
git clone https://github.com/MITRAKER/llm-finetune-support.git && cd llm-finetune-support
python -m venv .venv && source .venv/bin/activate
make install                            # dev tools + pre-commit hooks
pip install -r requirements/smoke.txt   # CPU training stack for the end-to-end test
make check                              # lint, format, types, Power of Ten rules, tests with coverage
```

`make check` includes a real training and evaluation run of a tiny random model on
the CPU. That run needs Linux (WSL2 or a Linux container work too): TRL's training
loss uses Triton, which has no macOS or Windows wheels. On a Mac, run
`make check-fast`, which does everything else and needs only `make install`; CI runs
the full check on every pull request.

### Run the steps yourself on a CUDA machine

```bash
python3 -m venv .venv && . .venv/bin/activate      # or a conda environment
make install-train                                 # the GPU stack, with torch built for your driver
make data baseline train evaluate compare export   # or run each script with --config
```

`make install-train` installs `requirements/train.txt` with
`uv pip install --torch-backend=auto`, as the notebook does: uv keeps a torch
that already fits and otherwise picks the build that matches your NVIDIA driver. A
plain `pip install -r requirements/train.txt` can replace torch with PyPI's default
build, which uses CUDA 13 and needs driver 580 or newer (`nvidia-smi` shows yours).
It works in a virtual environment, a conda environment or any other Python that pip
can install into. On Debian 12, Ubuntu 23.04 and newer, pip refuses to install into
the system Python (it is "externally managed"), so create a virtual environment
there first, as above.

Every setting lives in [`configs/qwen3_4b_qlora.yaml`](configs/qwen3_4b_qlora.yaml).
One experiment is one config file: copy it to try another model or other hyperparameters.

## How it works

**Data.** The [Bitext customer-support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
has 26,872 question-answer pairs over 27 intents (cancel an order, track a refund,
change an address, ...), with placeholders such as `{{Order Number}}`. Step 1
normalizes the text, drops too-short and too-long rows, removes questions that are
identical after lowercasing and removing punctuation (before splitting, so no exact
repeat is in both train and test), and makes a stratified 80/10/10 split by intent.
Row counts after every step go to `data/processed/stats.json`. Because the dataset was
generated from templates, close paraphrases still end up in both splits: about half
of the evaluated test questions differ from a training question by a single word
(often a typo) or only by the word order.

**Model and method.** Qwen3-4B-Instruct-2507 (Apache 2.0) is loaded in 4-bit NF4 and
frozen; LoRA adapters of rank 16 on every attention and MLP projection are trained:
about 33 million weights, under 1% of the model. The loss is computed on the
assistant's answer only. On a T4 training runs in fp16 (the T4 has no fast bf16).
It fits in 15 GB mainly thanks to the 4-bit base model (about 2.5 GB instead of 8)
and Unsloth's gradient checkpointing; the 8-bit optimizer saves only about 0.2 GB
here, because LoRA trains just 33 million weights. The best checkpoint by validation
loss is kept.

**Evaluation.** The base model gets exactly the same system prompt, placeholder
instruction included, so the comparison measures the training and not a better
prompt. On 300 held-out test questions plus 24 hand-written out-of-scope prompts
(off-topic requests, prompt injection, requests for other customers' data,
hallucination bait, abuse, other languages) it measures:

- **Intent accuracy**: a TF-IDF classifier trained on the training answers checks
  that each reply addresses the right request (its accuracy on the reference
  answers is reported too, as a reference point).
- **ROUGE-L**: overlap with the reference answer; a rough signal only.
- **Invented-detail rate**: replies containing a concrete phone number, email, URL,
  long number, code or amount that the customer did not provide.
- **Placeholder use** and **length**.
- Optionally, an **LLM judge** (Claude, through the Anthropic API with structured
  outputs) scores correctness, helpfulness and tone and decides if a support lead
  would send the reply as-is.

The out-of-scope prompts are gated too: fine-tuning must not make the model invent
more details, or decline worse, than the base model does on them.

**Deployment.** The adapter is merged into the base model and converted to a 4-bit
GGUF file (about 2.5 GB) that llama.cpp runs on a CPU. The Gradio app streams replies
and fills placeholders from the store's own details.

## Engineering quality

| Practice | How |
|---|---|
| Continuous integration | Every pull request runs lint, format, type checks, the Power of Ten checker, unit tests on Python 3.11 to 3.13, an end-to-end smoke test that trains a tiny model on the CPU, and a coverage gate of 85% ([ci.yml](.github/workflows/ci.yml)) |
| Coding standard | NASA/JPL "Power of Ten" rules adapted to Python, each one enforced by a tool or by code review ([docs/CODING_STANDARD.md](docs/CODING_STANDARD.md)) |
| Zero warnings | Any warning fails the tests; ruff and mypy must report nothing |
| Security | CodeQL, pip-audit, ruff's bandit rules, gitleaks in pre-commit, least-privilege workflow permissions, secrets only in secret stores |
| Dependencies | Pinned in `requirements/` and audited with pip-audit; Dependabot pull requests must pass CI, and those that touch the GPU stack also need a quick-test run of the notebook on a GPU |
| Releases | Semantic versioning, [CHANGELOG.md](CHANGELOG.md), and a tag such as `v0.1.0` publishes a GitHub release; without git, the same workflow creates the tag when run by hand ([release.yml](.github/workflows/release.yml)) |
| Continuous deployment | After CI passes on `main`, the demo is published to the Hugging Face Space ([deploy-space.yml](.github/workflows/deploy-space.yml)) |
| Reproducibility | One config per experiment, fixed seeds, pinned versions, and the library versions and git commit saved next to every trained adapter |

## Deploy the demo

1. Set `HUB_MODEL_ID` in the notebook's settings cell, add the `HF_TOKEN` secret
   (write access) and do a full run (**Run all** on Colab, **Save Version > Save & Run
   All** on Kaggle). If the quality gates pass, the GGUF file is uploaded to
   `<HUB_MODEL_ID>-GGUF` on the Hugging Face Hub. The quick test never uploads. On
   Colab, a full run that finished without them can still be uploaded: set them and
   run the notebook again, and it uploads the exported file without training or
   exporting again.
2. In this GitHub repository, under **Settings > Secrets and variables > Actions**, add
   the secret `HF_TOKEN` (write access) and the variables `HF_SPACE_ID` (for example
   `your-name/support-bot`) and `HF_MODEL_REPO` (`<HUB_MODEL_ID>-GGUF`).
3. Run the **Deploy demo** workflow on `main` from the Actions tab (or push to
   `main`). It creates the Space if needed and uploads `app/`.

## Cost

Training and evaluation run on a free GPU: one free Colab session (about 2 hours with
6,000 training examples), or about 5 of Kaggle's 30 free weekly GPU hours with all of
them. The optional LLM judge is the only paid part: about $7 per full run with the
default judge model (`claude-opus-5-5`), or about $0.20 with `claude-haiku-5-5`
(set `eval.judge.model` in the config). Everything else is free.

## Repository layout

```text
configs/        one YAML file per experiment
data/           out_of_scope.jsonl (24 tricky prompts); processed data is generated, not committed
src/            the pipeline: prepare_data, train, evaluate, metrics, judge, export, common
app/            Gradio demo for a Hugging Face Space (app.py, requirements.txt, Space card)
notebooks/      kaggle_pipeline.ipynb: the whole pipeline on a free GPU (Colab or Kaggle)
tests/          unit tests and the CPU smoke test (tiny_model.py builds the tiny model)
tools/          Power of Ten checker, Space deploy and release-notes helpers
docs/           coding standard and the model card template
requirements/   pinned dependencies: base, dev, train (GPU), smoke (CPU CI)
.github/        CI/CD workflows, Dependabot, issue and pull request templates
LEARNING.md     the step-by-step lesson
```

## Limitations

- The training data is synthetic and English-only, so the model is strongest on
  common, single-intent requests in English.
- The test questions come from the same templates as the training questions, and
  many are close paraphrases of one, so the scores measure performance on questions
  like the training ones. Real customers' wording will be harder.
- The automatic metrics are proxies: ROUGE-L rewards wording overlap, and the intent
  classifier only checks the topic. That is why the LLM judge and a manual read of
  `results/*_predictions.jsonl` are part of the evaluation.
- The gates measure the model in its training form (4-bit base plus adapter). The
  GGUF file is the merged model quantized again, which usually costs little quality
  but is not measured separately.
- It is a demo: it has no access to real orders or accounts, and replies about money
  or personal data should always be checked by a person.

## License

The code is MIT licensed ([LICENSE](LICENSE)). The base model is Apache 2.0, and the
fine-tuned weights are released under the same license. The Bitext dataset is
licensed CDLA-Sharing-1.0; this repository does not redistribute it (the pipeline
downloads it from the Hugging Face Hub).

## The story behind the build

### Why I built it

Big general models are impressive, but a store's support bot has one narrow
job and one dangerous habit: inventing an order number, a phone number or a
refund policy that sounds right. I wanted to find out whether a small open
model, trained for free on a single borrowed GPU, could do that one job
better than its untuned self, and whether I could prove it with numbers
instead of a few hand-picked chats.

### How I thought about it

**Measure the base model first.** Before training anything, step 2 runs the
untuned model on the same prompt and the same test questions, so every claim
about the fine-tuned model is a comparison, not an impression.

**Teach the model not to invent.** Where a real detail belongs, it writes a
placeholder such as `{{Order Number}}` and the application fills it from real
data. How often a reply still contains an invented detail is measured and
gated.

**Gates, not vibes.** `evaluate.py --compare` checks intent accuracy, ROUGE-L
and the invented-detail rate against fixed thresholds, and exits with code 3
if any gate fails. A failed gate means better data or hyperparameters, then
training again; the export is skipped. Each step has a lesson in
[LEARNING.md](LEARNING.md).

### The tools I chose, and the ones I didn't

| Need | I chose | I passed on | Why |
|---|---|---|---|
| Model size | A 4-billion-parameter model | A larger general model | Full training of a 4B model needs about 64 GB; a free T4 has 16 GB. For a narrow task, a tuned small model is often better at its one job |
| Base model | Qwen3-4B-Instruct-2507 | Gemma 3 and 4, Qwen3.5, Qwen3-MoE | Apache 2.0, strong for its size, answers without long `<think>` blocks, published pre-quantized by Unsloth, and trains in fp16 on a T4. The others overflow fp16 and are forced to 32-bit on a T4, several times slower |
| Training method | QLoRA: LoRA adapters (rank 16, all seven projections) on a 4-bit NF4 base | Full fine-tuning | About 33 million trainable weights, under 1% of the model, and a 2.5 GB base that leaves room on a T4. The result is an adapter of 70 to 130 MB instead of an 8 GB model |
| Objective | Supervised fine-tuning (SFT), loss on the answer only | RLHF, DPO | SFT is simple and cheap. RLHF needs a reward model and reinforcement learning; DPO is the natural next step once there are preference pairs |
| Training stack | Unsloth with Hugging Face TRL, peft and bitsandbytes | Plain `transformers` training | Faster, leaner QLoRA on small GPUs, and GGUF export built in |
| Compute | Free T4s on Kaggle and Colab, one notebook for both | A paid cloud GPU | Kaggle gives about 30 GPU hours a week and keeps a run going after the browser closes; Colab needs only a Google account, and the notebook survives its disconnects by resuming from checkpoints |
| Judging quality | Automatic metrics, plus an optional LLM judge (Claude) and a manual read | Metrics alone | ROUGE-L rewards wording overlap and the intent classifier only checks the topic. The judge is the only paid part, about $7 a run, or $0.20 with a smaller model |
| Serving | Merge, quantize to GGUF `q4_k_m`, run with llama.cpp in a Gradio app on a free CPU Space | Serving on a GPU | Anyone can try it, and it costs nothing to keep running |

### Trade-offs I accepted

- **The test questions look like the training questions.** They come from
  the same templates, so the scores measure performance on questions like the
  training ones. Real customers' wording will be harder, and the README says
  so.
- **The gates measure the model in its training form.** The GGUF file is the
  merged model quantized again, which usually costs little quality but is not
  measured separately.
- **Colab trains on 6,000 of the 19,257 examples** so it fits in one free
  session. Whether the rest would help is a question for a measurement, not a
  guess.

### What I learned

- **The results:** on 300 test questions, intent accuracy rose from 0.820 to
  0.967, ROUGE-L from 0.224 to 0.463, and the invented-detail rate fell from
  0.060 to 0.000. Every automated gate passed, on a free T4 in 2 hours and 45
  minutes.
- **Read the hardware, not the API.** `torch.cuda.is_bf16_supported()` says
  yes on a T4, because bf16 can be emulated, very slowly. The code checks the
  GPU's compute capability instead.
- **Reproducibility is a design problem.** A free Colab session can end at
  any moment, so every step's files live in Google Drive, finished steps are
  skipped, and each run records the code version it started with.

### Skills this project shows

**Hard skills:** LLM fine-tuning (LoRA, QLoRA, 4-bit quantization, SFT),
Hugging Face `transformers`, peft and TRL, Unsloth, mixed precision on GPUs,
evaluation design (held-out tests, out-of-scope prompts, LLM-as-judge,
quality gates), GGUF and llama.cpp, Gradio and Hugging Face Spaces with
continuous deployment, Python with mypy and ruff, a CPU smoke test of the
whole pipeline in CI, and a model card.

**Soft skills:** working within a hard budget (free GPUs only), deciding what
"better" means before measuring it, being upfront about the limits of my own
results, and writing so someone new to fine-tuning can follow every step.

I built this with Claude Code as a pair programmer. I set the direction, made
the design calls, reviewed every change and held it to the checks above.

## Contributing and citation

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow and
[SECURITY.md](SECURITY.md) for reporting security problems. If you use this project,
please cite it using [CITATION.cff](CITATION.cff).
