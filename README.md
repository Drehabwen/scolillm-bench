# ScoliLLM-Bench

Code for **ScoliLLM-Bench: Benchmarking Large Language Models and Agents for Gait-Based Scoliosis Screening**.

ScoliLLM-Bench is a benchmark for evaluating general-purpose LLMs, vision-language models, and tool-using agents on gait-based scoliosis screening. It is built on the **Scoliosis1K** pose and silhouette release and treats each walking sequence as one example.

> **Data are not included in this repository.** Scoliosis1K is governed by its own [Dataset Release Agreement](https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf). The repository contains code, prompt templates, and aggregate result tables. It does not redistribute features, silhouettes, sample-level manifests, predictions, or token mappings.

## Benchmark design

- **Data:** Scoliosis1K; 1,493 sequences (800 negative, 200 neutral, 493 positive).
- **Official split:** 744 training / 749 test sequences.
- **Unit:** sequence-level. The public release provides no participant identifiers.
- **Three-class task:** predict `negative`, `neutral`, or `positive`.
- **Screening task:** predict `low_risk` (negative) versus `suspicious` (neutral or positive).
- **Direct input tracks:**
  - `feature_text`: 102 pose features (17 COCO keypoints × x/y/confidence; 51 temporal means + 51 temporal standard deviations).
  - `vision`: 16 evenly spaced silhouettes arranged in a 4×4 contact sheet.
- **Prompt styles:** `minimal` and `structured`.
- **Direct conditions:** 2 tasks × 2 tracks × 2 prompts = 8 conditions per model.
- **Agentic protocol:** the agent receives labeled training data and unlabeled test files, can write and run Python, and must derive fitting and decisions from the training set only. The main leaderboard is train-only; transductive analyses are reported separately.

## Repository layout

```text
code/       Core benchmark and evaluation scripts
  prompts/  The 8 frozen direct prompt templates (same as top-level prompts/)
prompts/    Prompt templates for browsing
results/    Aggregate result tables only (no sample-level rows)
docs/       Results snapshot and protocol notes
README.md
DATA_ACCESS.md
LICENSE
CITATION.cff
requirements.txt
```

## Results snapshot (29 Dec 2026)

Best three-class macro-F1 per direct model (full 749 test sequences):

| Model | Best macro-F1 | Best condition |
|---|---:|---|
| Claude Opus 5.6 | 0.2349 | pose, minimal prompt |
| DeepSeek Flash | 0.2245 | pose, minimal prompt |
| Qwen4 Max | 0.2046 | pose, structured prompt |
| Logistic regression | 0.7148 | reference baseline |
| RBF-SVM | 0.6991 | reference baseline |

Across the six main train-only agent systems, macro-F1 ranged from **0.6399 to 0.7078**. The best system was Antigravity + Claude Opus 5.5 High (0.7078; 95% CI 0.6714–0.7432). See [`docs/RESULTS.md`](docs/RESULTS.md) and the aggregate CSVs in `results/`.

## Reproducing experiments

The scripts treat their own directory (`code/`) as the project root. After obtaining authorized Scoliosis1K access:

1. Install Python dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Copy `code/config.example.json` to `code/config.json` and set local paths to the pose release, silhouette release, and split files.

3. Build the manifest, pose features, benchmark requests, and baseline predictions, for example:

   ```bash
   python code/build_manifest.py
   python code/features.py --force
   python code/run_baselines.py
   ```

4. For each experiment, keep dataset-derived files under `code/benchmark/` and `code/outputs/` locally. These paths are intentionally ignored by git and are not part of this repository.

Core entry points:

| File | Purpose |
|---|---|
| `code/build_manifest.py`, `code/build_benchmark_manifest.py` | Build sequence manifest and frozen benchmark metadata |
| `code/features.py` | Compute the 102-dimensional pose features |
| `code/build_requests.py` | Build the 8 frozen direct request files |
| `code/export_benchmark_inputs.py` | Export feature and silhouette inputs |
| `code/run_llm.py` | OpenAI-compatible direct request runner with cache and JSON parsing |
| `code/run_baselines.py` | Logistic and RBF-SVM baselines |
| `code/evaluate.py`, `code/score_predictions.py` | Metrics, bootstrap CIs, and scoring |
| `code/validate_benchmark.py` | Consistency checks |
| `code/check_sample_id_leakage.py` | Audit of the original numeric-ID artifact in Scoliosis1K |
| `code/prepare_agentic_pilot_anon.py`, `code/prepare_agentic_test_anon.py` | Build de-identified agent task directories |
| `code/run_claude_code_deepseek.ps1` | Reference PowerShell adapter for Claude Code CLI with a DeepSeek endpoint (replace placeholder key path with your own secret store) |

## Data access and redistribution

To use Scoliosis1K, obtain it from the official project page and complete its release procedure:

- https://zhouzi180.github.io/Scoliosis1K/
- https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf

The agreement restricts redistribution, copying, dissemination, and modification of the dataset without prior written approval from the dataset administrator. Do not use this repository to redistribute dataset content. See [`DATA_ACCESS.md`](DATA_ACCESS.md).

## License and citation

The code in this repository is released under the MIT License (see `LICENSE`). This license does not cover Scoliosis1K data; the dataset terms govern any use of the data. Citation metadata is in `CITATION.cff`; cite the ScoliLLM-Bench paper and the Scoliosis1K papers when using this work.

## Status

Research benchmark code. The paper is in preparation; this repository will be updated with a preprint/DOI when available.
