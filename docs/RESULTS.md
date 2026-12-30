# v11 results snapshot — 30 December 2026

These are aggregate results from the v11 release. No sample-level rows are included.

## Terminology

N = negative (low risk); B = borderline (stored in the Scoliosis1K release as `neutral`); P = positive. The secondary review endpoint is B+P versus N. This grouping is a research convention, not an observed clinical referral.

## Direct zero-shot models

Three models were evaluated under 2 tasks × 2 inputs × 2 prompts = 8 conditions each (24 conditions; 17,976 responses, 17,948 valid labels).

| Model | Three-class macro-F1 range | Best three-class condition | Best direct binary sensitivity |
|---|---:|---|---:|
| DeepSeek Flash | 0.0977–0.2245 | pose, minimal | 0.2092 |
| Claude Opus 5.6 | 0.1715–0.2349 | pose, minimal | 0.2183 |
| Qwen4 Max | 0.1626–0.2046 | pose, structured | 0.0829 |

The best direct three-class macro-F1 was **0.2349** (Claude Opus 5.6, pose / minimal). Direct binary sensitivity ranged from 0.0018 to 0.2183. Qwen4 Max returned 5,964 valid labels; 28 failures occurred in pose requests.

Detailed aggregate tables:

- `results/direct.csv` — direct three-class and binary condition summaries
- `results/responses.csv` — requested/valid counts per condition
- `results/invalid_labels.csv` — invalid/redirected label sensitivity scenarios
- `results/positive_only.csv`, `results/discrimination.csv`, `results/curves.csv` — P-only and ROC/PR analyses

## Supervised workflows and references

| System | Macro-F1 (95% CI) | Balanced accuracy | Positive recall | Screening sensitivity | Screening specificity |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.7148 (0.6790–0.7504) | 0.7425 | 0.7518 | 0.8294 | 0.8725 |
| RBF-SVM | 0.6991 (0.6636–0.7320) | 0.7385 | 0.6778 | 0.7872 | 0.9265 |
| Antigravity + Claude Opus 5.5 High (A1) | 0.7078 (0.6714–0.7432) | 0.7376 | 0.7112 | 0.7743 | 0.9461 |
| Claude Code + DeepSeek Flash (A2) | 0.7048 (0.6672–0.7410) | 0.7273 | 0.7279 | 0.7376 | 0.9461 |
| DeepSeek Harness (A3) | 0.6967 (0.6598–0.7330) | 0.7238 | 0.7064 | 0.7450 | 0.9412 |
| Codex + GPT-6 Astra (A4) | 0.6723 (0.6356–0.7092) | 0.7105 | 0.6158 | 0.6899 | 0.9363 |
| Claude Code + Qwen4 Max (A5) | 0.6528 (0.6143–0.6894) | 0.6833 | 0.5990 | 0.6349 | 0.9510 |
| Codex + GPT-5.6 Luna (A6) | 0.6399 (0.6038–0.6779) | 0.6717 | 0.6611 | 0.7009 | 0.9412 |

No supervised agent exceeded logistic regression in observed macro-F1. The highest-scoring agent (A1) differed from LR by −0.0071 (paired 95% CI −0.0406 to 0.0270). LR flagged 452 of 545 review-labelled sequences and 26 of 204 negatives; its ROC area was 0.9330 and average precision 0.9728.

Other aggregate tables:

- `results/systems.csv` — all supervised systems, references and constants
- `results/paired.csv` — paired macro-F1 differences and Holm-adjusted tests
- `results/joint_counts.csv` — paired count data
- `results/ablation.csv`, `results/sparse.csv`, `results/sparse_comparison.csv`, `results/order_control.csv` — feature and sparse-grid analyses
- `results/prevalence.csv` — predictive-value scenarios at assumed review shares
- `results/without_pilot.csv` — sensitivity to removing the 100 pilot sequences
- `results/v10_check.csv`, `results/archive_checks.csv` — audit against historic summaries

## Full-rate temporal baseline (exploratory; Supplement S9)

Using all 300 frames of the released pose sequences on the same 744/749 split:

- Pooled 102-feature logistic regression: **0.7148** macro-F1 (95% CI 0.6778–0.7501).
- Pooled plus lag, shoulder–pelvis coupling and cycle-frequency features: **0.7531** (0.7182–0.7860); paired difference from pooled **+0.0383** (95% CI 0.0059–0.0690; unadjusted permutation p=0.0175).
- Coordinate-only 300-frame 1D-CNN: **0.7285** (0.6914–0.7625); it exceeded the 68-feature pose-only pooled comparator (difference +0.0728, 95% CI 0.0358–0.1098) but not the full pooled LR (+0.0137, 95% CI −0.0235 to 0.0500).
- Cycle-frequency-normalised 1D-CNN: **0.6440** (0.6086–0.6792), lower than the full-frame CNN.

These temporal analyses are secondary and exploratory; the contrast p-values are unadjusted for multiplicity. The asymmetry and shoulder–pelvis descriptor tables are in Supplement S9. Aggregate outputs: `results/full_rate_temporal_metrics.csv`, `results/full_rate_temporal_pairwise.csv`, and `results/temporal_asymmetry_test.csv`.

## Interpretation notes

- These estimates measure agreement with dataset screening labels; they do not establish diagnostic accuracy for radiographic scoliosis.
- The public Scoliosis1K release provides no participant identifiers; the benchmark is sequence-level.
- The 100-sequence pilot is a subset of the test split. Several workflows reused pilot procedures; see `ScoliLLM-Bench_v11_CAS.pdf` and `Supplement_v11.pdf`.
- Test-distribution adaptation analyses (X1–X3) are reported separately from the main training-only leaderboard. In v11, X3 (Codex + DeepSeek Flash) had macro-F1 0.7139; it is not a train-only score.
- `analysis/verify.py` independently checks the aggregate tables from the packaged data.
