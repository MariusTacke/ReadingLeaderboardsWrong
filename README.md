# You're reading LLM leaderboards wrong

Code and item-level results for

> M. Tacke, S. Suri, M. Busch, M. Guru, C. Cyron, R. Aydin.
> *You're reading LLM leaderboards wrong: Disentangling models from pipelines in engineering benchmarks.*
> Frontiers in Artificial Intelligence (under review).

Leaderboard scores are joint outcomes of a model and its evaluation pipeline. This repository evaluates
the same models on MMLU, ScienceQA, SceMQA and MatSciBench while varying one pipeline stage at a time:
prompt wording, visual context, answer scoring, tool access, code-executor semantics and token budget.

## Contents

| Path | |
|---|---|
| `rlw/mc.py` | MMLU, SceMQA and ScienceQA: item samples, prompt variants (original, V1–V4), answer extraction |
| `rlw/matsci.py` | MatSciBench: official prompts and judge, the prompt of our original reproduction, tool-augmented mode with code executor |
| `rlw/client.py`, `rlw/runner.py` | OpenRouter client (provider pinned, no fallbacks) and resumable parallel runner |
| `rlw/stats.py` | Wilson intervals, paired bootstrap, exact McNemar test, Cohen's kappa |
| `scripts/` | data download and experiment scripts |
| `experiments.sh` | every experiment reported in the paper |
| `analysis/` | item-level collection, tables, tolerance sweep, re-scoring of the archived o4-mini outputs |
| `results/items/` | one row per item and condition: extracted answer and correctness |
| `results/tables/` | the numbers reported in the paper, computed from `results/items/` |

## Reproducing the tables

```bash
pip install -r requirements.txt
python scripts/download_data.py          # benchmarks, official MatSciBench evaluator (commit 042be28)
python analysis/tables.py                # prompt variants, CoT by subject, modality, repeats, MatSciBench, judge validation
python analysis/tolerance.py             # MatSciBench tolerance sweep
python analysis/rescore_original.py      # archived o4-mini outputs under the official rule judge
```

`download_data.py` also fetches the archived o4-mini outputs of our original reproduction from the original
study's public repository (ShivamSuri05/LLM-benchmark-evaluation, pinned commit); o4-mini is no longer served.

## Re-running the experiments

```bash
export OPENROUTER_API_KEY=...
bash experiments.sh                      # writes results/raw/
python analysis/collect.py               # results/raw/ -> results/items/
```

All requests were sent through OpenRouter in December 2026 at temperature 0 (reasoning models at their
default settings). Hosted models change over time, so repeated runs will not match exactly.

## Setup details

- MMLU: 10% of the test set per subject, `random.Random(f"123::{subject}")`, 1,400 questions.
- ScienceQA: 600 test questions with an image and 600 without, `random.Random(123)`.
- SceMQA: all 840 multiple-choice questions. MatSciBench: all 1,025 text-only problems.
- MatSciBench scoring follows the official code: rule judge with 5% relative tolerance for numerical
  answers, LLM judge (Gemini-2.5-Flash-Lite) for formula answers.
- The tool-augmented mode runs model-written Python in a separate interpreter with a 30 s timeout and
  disabled file writes, subprocesses and network access (`rlw/sandbox_prelude.py`). This is a basic
  sandbox, not a security boundary.

## License

MIT. The benchmarks are subject to their own licenses and are not redistributed here.
