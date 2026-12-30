# Figure 1 — real gait data, reference layout

`Fig1_graphical_abstract.{pdf,svg,png}` can be regenerated locally by `../analysis/make_fig1_reference.py`.

## Real inputs used

- Four silhouette frames (indices **0, 75, 149, 224**) from a Scoli1K public test sequence.
- The measured 17-point COCO pose trajectories for the **same four frames** and same sequence, drawn as the skeletons underneath.
- Results panel values computed directly from the v11 aggregate tables:
  - direct LLMs: min–max three-class macro-F1 over the 12 T conditions = **0.097697–0.234928** (shown 0.098–0.235)
  - six supervised agents (A1–A6): **0.639881–0.707754** (shown 0.640–0.708)
  - logistic regression: **0.714816** (shown 0.715)

The silhouette rasters are actual Scoli1K masks; the skeletons are actual keypoints. No synthetic walkers are used.

The raw Scoli1K silhouettes and pose records are not redistributed in this repository. The figure generator therefore takes the authorized local pickles as arguments:

```bash
python analysis/make_fig1_reference.py \
  --sil-pkl /path/to/Scoliosis1K/sil-pkl/<sample>.pkl \
  --pose-pkl /path/to/Scoliosis1K/pkl/<sample>/<clip>.pkl \
  --results-dir results \
  --out-dir figures
```

The rendered Figure 1 is intentionally excluded from the public repository and public manuscript. Keep the regenerated files local. `analysis/figures.py` rebuilds Figures 2–5 without individual gait data.
