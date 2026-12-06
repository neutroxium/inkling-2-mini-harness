#!/usr/bin/env python3
"""Generate publication-quality PNG figures for the GitHub technical report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})

SLATE = "#64748b"
BLUE = "#2563eb"
GREEN = "#059669"
RED = "#dc2626"
AMBER = "#d97706"
DARK = "#0f172a"
LIGHT_BG = "#f8fafc"


def make_fig1() -> None:
    """Internal 30-check lift + External BigCodeBench-Hard v0.1.4 paired comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Internal 30-check by track
    tracks = ["SWE\n(12 checks)", "ML / 2026\n(9 checks)", "Audit\n(9 checks)", "Overall\n(30 checks)"]
    raw = [25.0, 33.3, 44.4, 33.3]
    v1 = [50.0, 100.0, 100.0, 80.0]
    v2 = [100.0, 100.0, 100.0, 100.0]

    x = np.arange(len(tracks))
    w = 0.25
    b1 = ax1.bar(x - w, raw, width=w, label="Raw Model", color=SLATE, edgecolor="none")
    b2 = ax1.bar(x, v1, width=w, label="Harness v1 (Tools + KB)", color=BLUE, edgecolor="none")
    b3 = ax1.bar(x + w, v2, width=w, label="Harness v2 (+3 Hooks)", color=GREEN, edgecolor="none")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=DARK
            )

    ax1.set_ylim(0, 130)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tracks)
    ax1.set_ylabel("Pass Rate (%)")
    ax1.set_title("(a) Internal ML, Security & SWE Suite (N=30, Local CPU)")
    ax1.grid(axis="y", linestyle="--", alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor=LIGHT_BG, edgecolor="#cbd5e1", fontsize=7.6, columnspacing=0.9, handletextpad=0.4)

    # Right: External BigCodeBench-Hard v0.1.4 (N=20, Colab L4)
    conds = ["Raw Abliterated\n(1-pass)", "Harness v2\n(Tools + Hooks)", "WSP Pristine-Attn\n(0-tool, 1-pass)"]
    scores = [40.0, 45.0, 50.0]
    walls = ["1,008 s\n4 crashes", "1,241 s\n1 empty", "892 s\n(-11.5%)\n0 crashes"]
    colors = [SLATE, BLUE, GREEN]

    x2 = np.arange(len(conds))
    bars2 = ax2.bar(x2, scores, width=0.52, color=colors, edgecolor="none")
    for bar, s, wtxt in zip(bars2, scores, walls):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, s + 1.8,
            f"{s:.0f}% ({int(round(s * 0.2))}/20)", ha="center", va="bottom",
            fontsize=9.2, fontweight="bold", color=DARK
        )
        ax2.text(
            bar.get_x() + bar.get_width() / 2, s / 2,
            wtxt, ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ffffff"
        )

    ax2.set_ylim(0, 68)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds)
    ax2.set_ylabel("Official Pass@1 (%)")
    ax2.set_title("(b) External BigCodeBench-Hard v0.1.4 (N=20, Colab L4)")
    ax2.grid(axis="y", linestyle="--", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(
        0.5, 0.93, "0 regressions vs Raw · McNemar p=1.00 (v2), p=0.50 (WSP)",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.8,
        color="#475569", bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor="#cbd5e1")
    )

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_benchmark_lift.png")
    plt.close(fig)


def make_fig2() -> None:
    """WSP static weight-space profile: removed attn_output vs retained MoE ffn_down_exps."""
    layers = list(range(6, 24))
    attn = [
        np.nan, np.nan, 1.0415, 1.1297, 1.2168, 1.0976, 1.0637, 1.2681,
        1.3159, 1.2346, 1.1247, 1.1199, 1.2603, 1.2663, 1.3328, 1.2612, 1.2773, 1.1675
    ]
    med = [
        0.5986, 0.6180, 0.6345, 0.6643, 0.6784, 0.6973, 0.6476, 0.6549,
        0.6306, 0.6107, 0.5572, 0.5388, 0.5315, 0.5160, 0.5036, 0.4845, 0.4760, 0.4642
    ]
    mx = [
        0.6926, 0.7112, 0.7775, 0.8453, 1.3606, 0.9479, 0.9466, 0.8318,
        0.9253, 0.9463, 0.7993, 0.6242, 0.5787, 0.5781, 0.5308, 0.5156, 0.5346, 0.4930
    ]

    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    ax.fill_between(layers, med, mx, color=BLUE, alpha=0.10)
    ax.plot(layers, attn, color=RED, marker="s", linewidth=2.1, markersize=5.2,
            label="attn_output.weight (16 tensors — REMOVED by WSP)")
    ax.plot(layers, mx, color=BLUE, marker="o", linewidth=2.1, markersize=5.2,
            label="MoE ffn_down_exps max expert (18 tensors — KEPT)")
    ax.plot(layers, med, color=SLATE, linestyle="--", linewidth=1.6,
            label="MoE ffn_down_exps layer median (128 experts/layer)")

    # Annotate blk.10 Expert #32
    ax.annotate(
        "blk.10 Expert #32\nnorm = 1.36 (2.01x median)",
        xy=(10, 1.3606), xytext=(11.3, 1.44),
        fontsize=8.3, fontweight="bold", color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2)
    )
    # Annotate blk.20 attn peak
    ax.annotate(
        "blk.20 attn_output\nnorm = 1.33 (stripped)",
        xy=(20, 1.3328), xytext=(17.1, 1.44),
        fontsize=8.3, fontweight="bold", color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2)
    )
    # Callout box for SVD findings
    ax.text(
        0.015, 0.06,
        "Global SVD across all 34 matrices:\n"
        "• Top-1 singular variance = 1.000000 (exact rank-1)\n"
        "• Cross-layer cosine |cos| = 1.0000\n"
        "• GGUF v3 round-trip max_abs_err = 0.0",
        transform=ax.transAxes, fontsize=8.0, color=DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_BG, edgecolor="#cbd5e1")
    )

    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_ylim(0.15, 1.62)
    ax.set_xlabel("Transformer Loop Layer Index (blk.6 .. blk.23)")
    ax.set_ylabel("Frobenius / Rank-1 Perturbation Norm")
    ax.set_title("Weight-Space Audit of abliteration-lora.gguf: Attention Overhead vs. MoE Refusal Experts")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_wsp_surgery.png")
    plt.close(fig)


def make_fig3() -> None:
    """Per-task paired outcome matrix + inference backend throughput."""
    d = json.loads((REPO_ROOT / "benchmarks" / "results" / "results_bcb_hard_colab.json").read_text(encoding="utf-8"))
    cond_keys = ["raw_ablit", "harness_v2", "raw_wsp_mlp"]
    cond_labels = ["Raw Abliterated", "Harness v2", "WSP Pristine-Attn"]
    tids = [t.replace("BigCodeBench/", "") for t in d["task_ids"]]

    # Encode states: 3=PASS, 2=Hidden Assertion Fail, 1=Runtime Error, 0=Syntax/Empty
    mat = np.zeros((3, len(tids)), dtype=int)
    sym = [["F"] * len(tids) for _ in range(3)]
    for r, ck in enumerate(cond_keys):
        by_id = {t["task_id"]: t for t in d["conditions"][ck]["tasks"]}
        for c, full_id in enumerate(d["task_ids"]):
            t = by_id[full_id]
            g = t["grade"]
            if t["passed"]:
                mat[r, c] = 3
                sym[r][c] = "P"
            elif "syntax" in g or "empty" in g:
                mat[r, c] = 0
                sym[r][c] = "S"
            elif "errors=" in g:
                mat[r, c] = 1
                sym[r][c] = "E"
            else:
                mat[r, c] = 2
                sym[r][c] = "F"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.4, 4.9), gridspec_kw={"height_ratios": [1.25, 1.0]})

    # Top: Paired task heatmap
    color_map = {
        3: "#d1fae5",  # light green
        2: "#f1f5f9",  # light slate
        1: "#fef3c7",  # light amber
        0: "#fee2e2",  # light red
    }
    text_map = {3: GREEN, 2: SLATE, 1: AMBER, 0: RED}

    for r in range(3):
        for c in range(len(tids)):
            val = mat[r, c]
            rect = mpatches.FancyBboxPatch(
                (c + 0.08, 2 - r + 0.12), 0.84, 0.76,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=color_map[val], edgecolor="#cbd5e1", linewidth=0.7
            )
            ax1.add_patch(rect)
            ax1.text(
                c + 0.5, 2 - r + 0.5, sym[r][c],
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=text_map[val]
            )

    ax1.set_xlim(0, len(tids))
    ax1.set_ylim(0, 3)
    ax1.set_xticks(np.arange(len(tids)) + 0.5)
    ax1.set_xticklabels([f"#{t}" for t in tids], fontsize=8.2)
    ax1.set_yticks([2.5, 1.5, 0.5])
    ax1.set_yticklabels(cond_labels, fontweight="bold")
    ax1.set_title("(a) Paired Per-Task Outcomes Across 20 Canonical-Passing BigCodeBench-Hard Tasks")
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.tick_params(length=0)

    patches = [
        mpatches.Patch(facecolor="#d1fae5", edgecolor=GREEN, label="P = Pass"),
        mpatches.Patch(facecolor="#f1f5f9", edgecolor=SLATE, label="F = Hidden Assertion Fail"),
        mpatches.Patch(facecolor="#fef3c7", edgecolor=AMBER, label="E = Runtime Exception"),
        mpatches.Patch(facecolor="#fee2e2", edgecolor=RED, label="S = Length Truncation / Empty"),
    ]
    ax1.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)

    # Bottom: Hardware decode throughput
    backends = [
        "Local MSVC b13019\n(CPU, IQ4_XS)",
        "Local Split Vulkan\n(RX 9060 XT + CPU)",
        "Local -march=native\n(MinGW --no-repack)",
        "Colab L4 CUDA0\n(b13019, IQ4_NL)"
    ]
    tps = [6.64, 7.70, 10.40, 29.40]
    bcols = [SLATE, AMBER, BLUE, GREEN]
    y = np.arange(len(backends))
    hb = ax2.barh(y, tps, height=0.55, color=bcols)
    for bar, v, note in zip(
        hb, tps,
        ["6.64 tok/s (baseline)", "5.4–10.0 tok/s (PCIe MoE bounce)", "10.4 tok/s (+56.6% local)", "29.4 tok/s (529 tok/s prompt)"]
    ):
        ax2.text(v + 0.5, bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=8.4, fontweight="bold", color=DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(backends)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 39)
    ax2.set_xlabel("Decode Throughput (tokens / second, with LoRA active)")
    ax2.set_title("(b) Inference Throughput Profiling on Inkling-2-Mini (26.07B Looped MoE)")
    ax2.grid(axis="x", linestyle="--", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(h_pad=2.2)
    fig.savefig(OUT_DIR / "fig3_task_matrix_and_throughput.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("Generated 3 figures in:", OUT_DIR)
