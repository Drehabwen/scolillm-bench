# Results snapshot — 29 December 2026

These are aggregate results on the official 749-sequence Scoliosis1K test split. The repository contains only aggregate tables; no sample-level rows are included here.

## Direct models

Each model was evaluated on 2 tasks × 2 input tracks × 2 prompts = 8 conditions.

| Model | Three-class macro-F1 range | Best three-class condition | Best screening sensitivity | Screening specificity range |
|---|---:|---|---:|---:|
| DeepSeek Flash | 0.0977–0.2245 | pose, minimal | 0.2092 | 0.9412–1.0000 |
| Claude Opus 5.6 | 0.1715–0.2349 | pose, minimal | 0.2183 | 0.8873–0.9902 |
| Qwen4 Max | 0.1626–0.2046 | pose, structured | 0.0829 | 0.8693–0.9559 |

Reference three-class macro-F1:

- Logistic regression: **0.7148**
- RBF-SVM: **0.6991**

Qwen4 Max completed all eight conditions (5,964 valid labels; 28 parse errors in pose-input conditions). Detailed aggregate tables:

- `results/direct_deepseek_flash_summary.csv`
- `results/direct_claude_opus56_summary.csv`
- `results/direct_qwen4max_summary.csv`

## Agentic systems (main leaderboard, train-only)

| System | Macro-F1 | Balanced accuracy | Positive recall | Screening sensitivity | Screening specificity |
|---|---:|---:|---:|---:|---:|
| Antigravity + Claude Opus 5.5 High | 0.7078 | 0.7376 | 0.7112 | 0.7743 | 0.9461 |
| Claude Code + DeepSeek Flash | 0.7048 | 0.7273 | 0.7279 | 0.7376 | 0.9461 |
| DeepSeek Harness + DeepSeek Flash | 0.6967 | 0.7238 | 0.7064 | 0.7450 | 0.9412 |
| Codex + GPT-6 Astra | 0.6723 | 0.7105 | 0.6158 | 0.6899 | 0.9363 |
| Claude Code + Qwen4 Max | 0.6528 | 0.6833 | 0.5990 | 0.6349 | 0.9510 |
| Codex + GPT-5.6 Luna | 0.6399 | 0.6717 | 0.6611 | 0.7009 | 0.9412 |

Full columns, including 95% bootstrap intervals, are in `results/agentic_main_leaderboard_train_only.csv` and `results/agentic_all_systems_summary.csv`.

Three exploratory transductive-label-shift records are kept separately in `results/agentic_appendix_transductive.csv`; they are not part of the main train-only leaderboard. These runs used unlabeled test features for prior/class-distribution adjustment. The Codex + DeepSeek Flash record had a transductive macro-F1 of 0.7139; it should not be reported as a train-only score.

## Notes

- Screening sensitivity/specificity use `low_risk = negative` and `suspicious = neutral or positive`.
- Metrics in different tasks are not interchangeable.
- 95% confidence intervals use 2,000 sequence-level bootstrap resamples.
- The benchmark is sequence-level because public Scoliosis1K files provide no participant identifiers.
