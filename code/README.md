# Code directory notes

These scripts are the original ScoliLLM-Bench experiment/evaluation code. They treat **their own directory** as the project root. For local reproduction:

1. Copy `config.example.json` to `config.json` and point it to your locally licensed Scoliosis1K data files.
2. Put dataset-derived requests, features, manifests, and outputs under this directory (for example `benchmark/` and `outputs/`). Those directories are excluded from the public repository by `.gitignore`.
3. Do not commit `.secrets/`, API keys, token mappings, or sample-level predictions.

`run_llm.py` reads an API key through `OPENAI_API_KEY` by default or through `--api-key-file`. Use your own provider endpoint/model id; examples in the paper name the evaluated providers and model snapshots.

`run_claude_code_deepseek.ps1` is a reference adapter only. It expects `ANTHROPIC`-compatible DeepSeek configuration and a local secret file under `.secrets/`; replace the path with your own secret store and never commit keys.
