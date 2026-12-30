#!/usr/bin/env python
"""Draw ScoliLLM-Bench Figure 1 in the supplied three-column reference layout.

The gait row uses real Scoli1K silhouette frames and real 17-keypoint COCO pose
recordings from test sequence 00004 (frames 0, 75, 149, 224). The ranges in the
Results panel are calculated from the v11 aggregate tables in ``results/``.
No synthetic/generated gait imagery is used.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

# ---- palette -------------------------------------------------------------
INK = "#1C2833"
MUTED = "#34414B"
BLUE = "#2F61AE"
BLUE_PALE = "#E1EAF6"
GREEN = "#008D82"
GREEN_PALE = "#DEEFEB"
GREY_PALE = "#EEF0F2"
GREY_BORDER = "#9FA7AD"
SIL = (57, 67, 76)
TEAL = "#008F86"

W, H = 1672, 941
FRAMES = [0, 75, 149, 224]
CENTERS = [88, 181, 274, 367]


def rbox(ax, x, y, w, h, fc="white", ec="none", lw=1.0, r=14, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z))


def txt(ax, x, y, s, size=18, color=INK, weight="normal", ha="left", va="center", z=10, linespacing=1.15):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va,
            zorder=z, linespacing=linespacing, family="DejaVu Sans")


def arrow(ax, x1, y1, x2, y2, color="#53616C", lw=2.2, style="-|>", z=7, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=16, linewidth=lw, color=color,
                                 zorder=z, connectionstyle=f"arc3,rad={rad}"))


def silhouette_rgba(frame: np.ndarray, target_h: int = 198) -> np.ndarray:
    """Turn one real 64x64 Scoli1K silhouette frame into an RGBA dark cutout."""
    a = np.asarray(frame, dtype=np.uint8)
    ys, xs = np.where(a > 20)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = a[y0:y1, x0:x1]
    tw = max(1, round((x1 - x0) / (y1 - y0) * target_h))
    alpha = np.asarray(Image.fromarray(crop).resize((tw, target_h), Image.Resampling.LANCZOS))
    rgba = np.zeros((target_h, tw, 4), dtype=np.uint8)
    rgba[..., :3] = SIL
    rgba[..., 3] = alpha
    return rgba


def add_rgba(fig, rgba, center_x, top, ax_main):
    h, w = rgba.shape[:2]
    left = (center_x - w / 2) / W
    bottom = 1 - (top + h) / H
    iax = fig.add_axes([left, bottom, w / W, h / H], zorder=5)
    iax.imshow(rgba, interpolation="lanczos", aspect="auto")
    iax.axis("off")


def plot_real_skeleton(ax, pts, center_x, top, target_h=180, pad_x=15):
    """Draw actual COCO keypoints (x, y, confidence) at a common body height."""
    xy = np.asarray(pts[:, :2], dtype=float)
    conf = np.asarray(pts[:, 2], dtype=float)
    x0, x1 = xy[:, 0].min(), xy[:, 0].max()
    y0, y1 = xy[:, 1].min(), xy[:, 1].max()
    h = y1 - y0
    w = (x1 - x0) / h * target_h
    left = center_x - w / 2
    X = left + (xy[:, 0] - x0) / (x1 - x0) * w
    Y = top + (xy[:, 1] - y0) / (y1 - y0) * target_h
    # COCO-17 connections: head, shoulders/arms, torso, legs.
    edges = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
             (5, 7), (6, 8), (7, 9), (8, 10), (5, 11), (6, 12), (11, 12),
             (11, 13), (12, 14), (13, 15), (14, 16)]
    for a, b in edges:
        if conf[a] > 0.1 and conf[b] > 0.1:
            ax.plot([X[a], X[b]], [Y[a], Y[b]], color=TEAL, lw=2.4, zorder=8,
                    solid_capstyle="round")
    ax.scatter(X, Y, s=20, color=TEAL, edgecolors="white", linewidths=0.8, zorder=9)


def build(sil_path: Path, pose_path: Path, results_dir: Path, out_dir: Path, frames: list[int]):
    sil = pickle.load(open(sil_path, "rb"))
    pose = pickle.load(open(pose_path, "rb"))
    direct = pd.read_csv(results_dir / "direct.csv")
    systems = pd.read_csv(results_dir / "systems.csv")
    dvals = direct.loc[direct["id"].str.startswith("T"), "f1"].astype(float)
    aval = systems.loc[systems["id"].isin(["A1", "A2", "A3", "A4", "A5", "A6"]), "f1"].astype(float)
    lr = float(systems.loc[systems["id"] == "LR", "f1"].iloc[0])
    dmin, dmax = float(dvals.min()), float(dvals.max())
    amin, amax = float(aval.min()), float(aval.max())

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # ---------- top title ----------
    txt(ax, 38, 26, "ScoliLLM-Bench", 46, INK, "bold", va="top")
    txt(ax, 39, 91, "Benchmarking AI for gait-based scoliosis screening", 25, MUTED, va="top")

    # ---------- column headers and rules ----------
    for x, label in [(30, "Input"), (496, "Evaluation"), (1110, "Results")]:
        txt(ax, x, 151, label, 29, INK, "bold", va="top")
    for xa, xb in [(30, 447), (497, 1037), (1111, 1651)]:
        ax.plot([xa, xb], [190, 190], color="#1C2833", lw=2.1, zorder=3)
    ax.plot([470, 470], [162, 910], color="#8F989F", lw=1.2, zorder=1)
    ax.plot([1090, 1090], [162, 889], color="#8F989F", lw=1.2, zorder=1)

    # ---------- INPUT: actual silhouette frames and actual keypoints ----------
    for k, f in enumerate(frames):
        rgba = silhouette_rgba(sil[f], 198)
        add_rgba(fig, rgba, CENTERS[k], 238, ax)
        plot_real_skeleton(ax, pose[f], CENTERS[k], 470, 180)
    txt(ax, 238, 701, "Real Scoli1K silhouettes and 2D keypoints", 15.5, MUTED, ha="center")

    # Scoli1K label
    ax.add_patch(Rectangle((37, 735), 10, 142, facecolor=GREEN, edgecolor="none", zorder=4))
    txt(ax, 61, 756, "Scoliosis1K", 28, INK, "bold", va="center")
    txt(ax, 61, 809, "1,493 gait sequences", 20.5, INK)
    txt(ax, 61, 844, "Silhouettes and 2D pose", 18.5, MUTED)

    # class pills
    bx = 26
    for label, bw in [("Negative", 144), ("Neutral", 145), ("Positive", 145)]:
        rbox(ax, bx, 879, bw, 44, fc="white", ec="#B7C0C6", lw=1.6, r=13, z=4)
        txt(ax, bx + bw / 2, 901, label, 16.5, INK, ha="center")
        bx += bw + 8

    # ---------- EVALUATION: direct LLM card ----------
    rbox(ax, 514, 234, 484, 270, fc="white", ec=BLUE, lw=3.0, r=18, z=3)
    rbox(ax, 557, 246, 217, 47, fc=BLUE, ec="none", r=18, z=5)
    txt(ax, 665, 270, "Direct LLMs", 21.5, "white", "bold", ha="center")
    txt(ax, 756, 316, "Zero-shot · no tools", 19, MUTED, ha="center")

    # speech bubble (prompt)
    rbox(ax, 585, 350, 122, 53, fc="white", ec=BLUE, lw=2.8, r=13, z=5)
    ax.add_patch(Polygon([[608, 400], [622, 400], [613, 420]], closed=True,
                         facecolor=BLUE, edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((586, 401), 24, 8, facecolor="white", edgecolor="none", zorder=6))
    for yy, ww in [(364, 79), (374, 69), (384, 55)]:
        ax.plot([617, 617 + ww], [yy, yy], color=BLUE, lw=1.7, zorder=7)
    txt(ax, 648, 432, "Prompt", 17, MUTED, ha="center")

    arrow(ax, 721, 377, 772, 377, color="#1E2A33", lw=2.0)
    rbox(ax, 828, 351, 93, 47, fc="white", ec=BLUE, lw=2.8, r=12, z=5)
    txt(ax, 874.5, 375, "Label", 17.5, INK, ha="center")

    rbox(ax, 555, 450, 430, 42, fc=BLUE_PALE, ec="none", r=6, z=4)
    txt(ax, 770, 472, "Train data: none   |   Tool access: no", 15.5, INK, ha="center")

    # connector from direct card to the central output arrow
    ax.plot([998, 1022], [360, 360], color="#21303A", lw=2.5, zorder=6)
    ax.plot([1022, 1022], [360, 482], color="#21303A", lw=2.5, zorder=6)

    # ---------- EVALUATION: supervised agents card ----------
    rbox(ax, 508, 548, 486, 222, fc="white", ec=GREEN, lw=3.0, r=18, z=3)
    rbox(ax, 551, 547, 196, 47, fc=GREEN, ec="none", r=18, z=5)
    txt(ax, 649, 571, "AI agents", 21.5, "white", "bold", ha="center")
    txt(ax, 756, 608, "744 labeled training sequences", 18.5, INK, ha="center")
    txt(ax, 756, 633, "Code-assisted fitting", 18.5, INK, ha="center")

    # table icon
    rbox(ax, 553, 651, 110, 57, fc=GREY_PALE, ec=GREEN, lw=2.2, r=4, z=5)
    for yy in [651 + 19, 651 + 38]:
        ax.plot([553, 663], [yy, yy], color=GREEN, lw=1.5, zorder=6)
    for xx in [590, 627]:
        ax.plot([xx, xx], [651, 708], color=GREEN, lw=1.5, zorder=6)
    txt(ax, 608, 722, "Tabular data", 14.5, MUTED, ha="center")

    txt(ax, 685, 688, "+", 25, INK, ha="center")
    rbox(ax, 714, 651, 108, 57, fc="white", ec=GREEN, lw=2.4, r=6, z=5)
    txt(ax, 768, 680, "</>", 24, INK, ha="center")
    txt(ax, 768, 722, "Code", 14.5, MUTED, ha="center")

    arrow(ax, 829, 680, 873, 680, color="#1E2A33", lw=2.0)
    rbox(ax, 886, 657, 82, 47, fc="white", ec=GREEN, lw=2.8, r=12, z=5)
    txt(ax, 927, 681, "Label", 17.5, INK, ha="center")

    rbox(ax, 532, 739, 441, 24, fc=GREEN_PALE, ec="none", r=5, z=4)
    txt(ax, 752.5, 751, "Train data: 744 labeled sequences   |   Tool access: yes", 13.5, INK, ha="center")

    # connector from agents card to central output arrow
    ax.plot([994, 1022], [622, 622], color="#21303A", lw=2.5, zorder=6)
    ax.plot([1022, 1022], [622, 482], color="#21303A", lw=2.5, zorder=6)
    arrow(ax, 1022, 482, 1084, 482, color="#21303A", lw=2.4)

    # test set box and arrows
    arrow(ax, 751, 770, 751, 815, color="#21303A", lw=2.3)
    rbox(ax, 535, 822, 439, 92, fc="#F1F1F1", ec="#A6A6A6", lw=2.0, r=14, z=3)
    txt(ax, 754, 853, "749 test sequences", 25, INK, "bold", ha="center")
    txt(ax, 754, 889, "Three-class and binary screening", 19, MUTED, ha="center")

    arrow(ax, 455, 492, 495, 492, color="#21303A", lw=2.5)

    # ---------- RESULTS: real aggregate ranges ----------
    txt(ax, 1111, 249, "Three-class macro-F1", 27, INK, "bold", va="center")
    x0, x1 = 1215.0, 1640.0
    def xp(v):
        return x0 + v * (x1 - x0)
    ybase = 625.0
    ax.plot([1215, 1640], [ybase, ybase], color=INK, lw=2.4, zorder=5)
    ax.plot([1215, 1215], [353, ybase], color=INK, lw=2.4, zorder=5)

    # direct models: actual 12-condition range
    yd = 423.0
    ax.plot([xp(dmin), xp(dmax)], [yd, yd], color="#2F63C4", lw=5.0, solid_capstyle="round", zorder=5)
    ax.scatter([xp(dmin), xp(dmax)], [yd, yd], s=76, color="#2F63C4", zorder=7)
    txt(ax, 1140, yd - 9, "Direct\nLLMs", 20.5, INK, "bold", ha="left", linespacing=1.12)

    # agents: actual six train-only range
    ya = 536.0
    ax.plot([xp(amin), xp(amax)], [ya, ya], color="#008D82", lw=5.0, solid_capstyle="round", zorder=5)
    ax.scatter([xp(amin), xp(amax)], [ya, ya], s=76, color="#008D82", zorder=7)
    txt(ax, 1140, ya - 9, "AI\nagents", 20.5, INK, "bold", ha="left", linespacing=1.12)

    # logistic reference
    ax.plot([xp(lr), xp(lr)], [353, ybase], color="#68757D", lw=2.0, ls=(0, (3, 4)), zorder=4)
    txt(ax, xp(lr), 322, f"Logistic regression: {lr:.3f}", 17.0, INK, ha="center")

    txt(ax, (xp(dmin) + xp(dmax)) / 2, yd + 50, f"{dmin:.3f}–{dmax:.3f}", 16.4, INK, ha="center")
    txt(ax, (xp(amin) + xp(amax)) / 2, ya + 50, f"{amin:.3f}–{amax:.3f}", 16.4, INK, ha="center")

    for val, lab in [(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")]:
        ax.plot([xp(val), xp(val)], [ybase, ybase + 5], color=INK, lw=2.0)
        txt(ax, xp(val), ybase + 27, lab, 16.5, INK, ha="center")
    txt(ax, (x0 + x1) / 2, 686, "Macro-F1", 19.5, INK, ha="center")

    # tagline
    ax.add_patch(Rectangle((1115, 773), 9, 72, facecolor=GREEN, edgecolor="none", zorder=4))
    txt(ax, 1143, 807, "Performance varied across\nevaluation protocols.", 25.3, INK, va="center", linespacing=1.25)

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / "Fig1_graphical_abstract"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.005)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.005)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.005)
    plt.close(fig)
    print("wrote", stem.with_suffix(".pdf"))
    print("direct range", dmin, dmax, "agent range", amin, amax, "LR", lr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sil-pkl", type=Path, required=True, help="e.g. Scoliosis1K sil-pkl/00004_positive.pkl")
    ap.add_argument("--pose-pkl", type=Path, required=True, help="e.g. Scoliosis1K pose pkl for 00004 frame stack")
    ap.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    ap.add_argument("--frames", default="0,75,149,224")
    args = ap.parse_args()
    build(args.sil_pkl, args.pose_pkl, args.results_dir, args.out_dir,
          [int(x) for x in args.frames.split(",")])
