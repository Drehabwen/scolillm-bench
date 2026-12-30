# ScoliLLM-Bench: Evaluating Large Language Models and Coding Agents for Gait-Based Scoliosis Screening

**ScoliLLM-Bench v11 · 30 December 2026**

ScoliLLM-Bench is a benchmark for evaluating how well zero-shot language models and supervised coding agents recover scoliosis screening labels from walking sequences. It uses the **Scoliosis1K** pose and silhouette release, with 744 training and 749 test sequences.

> **The source dataset and sample-level analysis files are not included.** Scoliosis1K is governed by its own [Dataset Release Agreement](https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf). The repository contains code, prompt templates, aggregate tables, and manuscript materials. Figure 1, which uses individual gait data, is omitted from the public repository and public manuscript PDF. No individual dataset images, pose-feature arrays, sample-level manifests, per-sample predictions, linkage keys, or provider caches are included.

## What is in v11

- Three zero-shot models (DeepSeek Flash, Claude Opus 5.6, Qwen4 Max) × 2 tasks × 2 input formats × 2 prompts = 24 direct conditions.
- Six supervised coding workflows on the pose-summary track.
- A separate repeat execution of four DeepSeek minimal-prompt conditions on the same 749 test sequences (Supplement S10; 2,996 additional valid responses, not part of the 24 primary conditions).
- Main analysis uses sequence-level labels: **N** = negative (low risk), **B** = borderline (the release stores this code as `neutral`), **P** = positive. The secondary review endpoint is **B+P** versus N.
- Paired permutation tests with Holm correction, ROC/PR analyses, predictive values under prevalence scenarios, feature ablations, and a separate sparse-silhouette experiment.
- An exploratory full-rate temporal baseline using all 300 frames of the released pose sequences: seven image-plane movement channels, lag and trunk–pelvis coupling features, a 300-frame 1D-CNN and a cycle-frequency-normalised CNN (Supplement S9).
- The original Figure 1 is not distributed here; authorized users may regenerate it locally using the supplied script (`analysis/make_fig1_reference.py`).
- The paper studies agreement with dataset screening labels. It cannot establish diagnostic accuracy for radiographic scoliosis.

## Repository layout

```text
ScoliLLM-Bench_v11_CAS.tex / .pdf     v11 public main text (Figure 1 omitted; scientific content unchanged)
Supplement.tex / Supplement_v11.pdf    v11 supplementary material
design.tex, references.bib, tables/, figures/
cas-dc.cls, cas-common.sty, cas-model2-names.bst   Elsevier CAS template files (unmodified)
code/        Core benchmark builders and direct/agentic runners
analysis/    v11 audit, verification, table, prompt, figure and full-rate temporal baseline code
results/     v11 aggregate CSVs only (confusion counts, summaries, curves; no sample rows)
prompts/     The eight original direct prompt templates
docs/        Results snapshot
DATA_ACCESS.md
CITATION.cff
requirements.txt
```

## Results snapshot

From the v11 abstract and aggregate tables:

- 17,976 direct responses; **17,948 valid labels** (28 failures in pose-input conditions).
- Three-class macro-F1: **0.0977–0.2349** for zero-shot prompts and **0.6399–0.7078** for supervised agents.
- Logistic regression: **0.7148**; RBF-SVM: **0.6991**.
- Exploratory full-rate temporal-feature logistic regression: **0.7531** (95% CI 0.7182–0.7860), versus **0.7285** for a 300-frame coordinate-only 1D-CNN and **0.6440** for the cycle-frequency-normalised CNN.
- Highest-scoring supervised agent differed from logistic regression by **−0.0071** (paired 95% CI −0.0406 to 0.0270). No agent exceeded LR in observed macro-F1.
- Direct binary screening sensitivity peaked at **0.2183**.

See `ScoliLLM-Bench_v11_CAS.pdf`, `Supplement_v11.pdf`, `docs/RESULTS.md`, and `results/` for the full tables and definitions. The aggregate CSVs include the corrected v11 reanalysis and audit checks.

## Reproduce the aggregate checks

```bash
python -m pip install -r requirements.txt
python analysis/verify.py
python analysis/tables.py
python analysis/prompts.py
python analysis/figures.py
```

`verify.py` is the public self-check: it recalculates performance from 49 confusion matrices, reproduces paired swap tests with Holm correction, verifies ROC/AP from threshold coordinates, and evaluates predictive-value scenarios. Exact sequence-bootstrap replication and model refits require the authorized author archive.

`analysis/figures.py` regenerates Figures 2–5 from the aggregate tables. Figure 1 is generated separately by `analysis/make_fig1_reference.py` from authorized raw silhouette/keypoint pickles plus the aggregate results; the rendered Figure 1 is not distributed and must remain local.

`python analysis/audit.py <author_archive>` is the optional full local verification path for authors who have the authorized archive. Do not upload that archive or its sample-level contents.

With authorized pose pickles and the local v11 manifest, the full-rate temporal analysis is reproduced by:

```bash
python analysis/full_rate_temporal.py \
  --pose-root /path/to/Scoliosis1K-pose-pkl \
  --manifest /path/to/manifest_v2.csv \
  --out results
```

The script writes only aggregate tables (`full_rate_temporal_metrics.csv`, `full_rate_temporal_pairwise.csv`, `temporal_asymmetry_test.csv`) and needs no test labels for model fitting. The CNN portion requires PyTorch; `--no-cnn` runs the logistic-regression comparators only.

## Build the paper

The v11 main text is typeset for submission to **Meta-Radiology** with its Elsevier CAS double-column template (`cas-dc.cls` / `cas-common.sty` from `els-cas-templates` v2.4, copied unmodified). From the repository root, with pdfLaTeX and Biber installed:

```bash
pdflatex ScoliLLM-Bench_v11_CAS.tex
biber ScoliLLM-Bench_v11_CAS
pdflatex ScoliLLM-Bench_v11_CAS.tex
pdflatex ScoliLLM-Bench_v11_CAS.tex
```

The public PDF omits Figure 1 and retains the original figure numbering. The remaining tables and vector figures are included under `tables/` and `figures/`. The supplementary material includes S9 (full-rate temporal analysis) and S10 (DeepSeek repeat execution; aggregate data in `results/deepseek_repeat_aggregate.csv`); compile it with XeLaTeX:

```bash
xelatex Supplement.tex
xelatex Supplement.tex
```

## Data access and licensing

Obtain Scoliosis1K from the official source and complete its release procedure:

- https://zhouzi180.github.io/Scoliosis1K/
- https://zhouzi180.github.io/Scoliosis1K/static/resources/Scoliosis1k_release_agreement.pdf

The agreement restricts redistribution, copying, dissemination, and modification of the dataset without prior written approval. Derived features, sample-level predictions and keyed task files may also be subject to these terms. See `DATA_ACCESS.md`.

The code and documentation authored for ScoliLLM-Bench are released under the **MIT License**. This does not cover any Scoliosis1K data or third-party material.

## Citation and status

`CITATION.cff` contains authors and dataset references. This is the v11 research code/data release; the manuscript is in preparation. The benchmark is sequence-level because the public Scoliosis1K release provides no participant identifiers.
