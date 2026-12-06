#!/usr/bin/env python3
"""Generate publication-quality PNG figures directly from committed JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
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
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.4,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.3,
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


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def make_fig1() -> None:
    """(a) External BigCodeBench-Hard v0.1.4 FIRST; (b) In-sample development suite SECOND."""
    ext = load_json("results_bcb_hard_colab.json")
    dev = load_json("bench_hard_domain_0cu.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), gridspec_kw={"width_ratios": [1.1, 1.05]})

    # Panel (a): External BigCodeBench-Hard v0.1.4 (N=20 paired, Colab L4)
    c_keys = ["raw_ablit", "harness_v2", "raw_wsp_mlp"]
    c_labels = [
        "Raw Abliterated\n(T=1.0, 1-pass)",
        "Harness v2\n(T=0.6, tools)",
        "WSP MLP-Only\n(T=1.0, 0-tool)"
    ]
    c_colors = [SLATE, BLUE, GREEN]
    scores = [ext["conditions"][k]["pass_at_1_pct"] for k in c_keys]
    passed = [ext["conditions"][k]["passed"] for k in c_keys]
    total = ext["n_tasks"]
    walls = [ext["conditions"][k]["wall_s"] for k in c_keys]

    err_counts = []
    for k in c_keys:
        tasks = ext["conditions"][k]["tasks"]
        n_syn = sum(1 for t in tasks if "syntax" in t["grade"] or "empty" in t["grade"])
        n_exc = sum(1 for t in tasks if "errors=" in t["grade"])
        err_counts.append((n_syn, n_exc))

    x1 = np.arange(len(c_keys))
    bars1 = ax1.bar(x1, scores, width=0.52, color=c_colors)
    for idx, (bar, sc, ps, w_s, (ns, ne)) in enumerate(zip(bars1, scores, passed, walls, err_counts)):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, sc + 1.8,
            f"{sc:.0f}% ({ps}/{total})", ha="center", va="bottom",
            fontsize=9.3, fontweight="bold", color=DARK
        )
        sub_lines = [f"{w_s:,.0f} s"]
        if idx == 2:
            pct_fast = 100.0 * (walls[0] - w_s) / walls[0]
            sub_lines.append(f"(-{pct_fast:.1f}% wall)")
        if ns + ne == 0:
            sub_lines.append("0 trunc / 0 exc")
        elif ns and ne:
            sub_lines.append(f"{ns} trunc / {ne} exc")
        elif ns:
            sub_lines.append(f"{ns} empty / 0 exc")
        ax1.text(
            bar.get_x() + bar.get_width() / 2, sc / 2,
            "\n".join(sub_lines), ha="center", va="center",
            fontsize=8.0, fontweight="bold", color="#ffffff"
        )

    st_v2 = ext["stats"]["harness_v2_minus_raw_ablit"]
    st_wsp = ext["stats"]["raw_wsp_mlp_minus_raw_ablit"]
    ax1.set_ylim(0, 68)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(c_labels)
    ax1.set_ylabel("Pass@1 (official tests, custom runner, %)")
    ax1.set_title("(a) External BigCodeBench-Hard v0.1.4 (N=20, Colab L4)")
    ax1.grid(axis="y", linestyle="--", alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        0.5, 0.94,
        f"0 regressions · McNemar p={st_v2['mcnemar_exact_p']:.2f} (v2), p={st_wsp['mcnemar_exact_p']:.2f} (WSP, NS)",
        transform=ax1.transAxes, ha="center", va="top", fontsize=7.8, color="#475569",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=LIGHT_BG, edgecolor="#cbd5e1")
    )

    # Panel (b): In-sample development suite (10 tasks / 30 checks, local CPU)
    t_keys = ["A_swe", "B_domain", "C_audit"]
    tracks = ["SWE\n(12 chk)", "ML/2026\n(9 chk)", "Audit\n(9 chk)", "Total\n(30 chk)"]
    raw_v = [dev["raw"]["tracks"][k]["pct"] for k in t_keys] + [dev["raw"]["pct"]]
    v1_v = [dev["harness_v1"]["tracks"][k]["pct"] for k in t_keys] + [dev["harness_v1"]["pct"]]
    v2_v = [dev["harness_v2"]["tracks"][k]["pct"] for k in t_keys] + [dev["harness_v2"]["pct"]]

    x2 = np.arange(len(tracks)) * 1.15
    w = 0.28
    b1 = ax2.bar(x2 - w - 0.02, raw_v, width=w, label="Raw", color=SLATE)
    b2 = ax2.bar(x2, v1_v, width=w, label="Harness v1", color=BLUE)
    b3 = ax2.bar(x2 + w + 0.02, v2_v, width=w, label="Harness v2*", color=GREEN)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{h:.0f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=DARK
            )

    ax2.set_ylim(0, 132)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(tracks)
    ax2.set_ylabel("Check Pass Rate (%)")
    ax2.set_title("(b) In-Sample Dev Suite (10 tasks / 30 checks, Local)")
    ax2.set_xlabel("*v2 bundles Track-A prompt, T=0.6, 12 steps, 3072 tokens", fontsize=7.5, color="#475569")
    ax2.grid(axis="y", linestyle="--", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor=LIGHT_BG, edgecolor="#cbd5e1", fontsize=7.7)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_benchmark_lift.png")
    plt.close(fig)


def make_fig2() -> None:
    """WSP static weight-space profile loaded directly from wsp_profile_abliteration.json."""
    prof = load_json("wsp_profile_abliteration.json")
    ver = load_json("wsp_verify_abliteration.json")
    by_layer: dict[int, dict[str, float]] = {}
    for row in prof["layers"]:
        l = int(row["layer"])
        by_layer.setdefault(l, {})
        if row["kind"] == "attn_output":
            by_layer[l]["attn"] = float(row["norm"])
        else:
            by_layer[l]["med"] = float(row["median_norm"])
            by_layer[l]["max"] = float(row["max_norm"])
            by_layer[l]["exp"] = int(row["top_expert"])
            by_layer[l]["ratio"] = float(row["max_over_med"])

    layers = sorted(by_layer.keys())
    attn = [by_layer[l].get("attn", np.nan) for l in layers]
    med = [by_layer[l]["med"] for l in layers]
    mx = [by_layer[l]["max"] for l in layers]

    top_moe_l = max(layers, key=lambda l: by_layer[l]["max"])
    top_attn_l = max([l for l in layers if "attn" in by_layer[l]], key=lambda l: by_layer[l]["attn"])

    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    ax.fill_between(layers, med, mx, color=BLUE, alpha=0.10)
    ax.plot(layers, attn, color=RED, marker="s", linewidth=2.1, markersize=5.2,
            label="attn_output.weight LoRA delta (16 tensors — REMOVED)")
    ax.plot(layers, mx, color=BLUE, marker="o", linewidth=2.1, markersize=5.2,
            label="MoE ffn_down_exps max expert delta (18 tensors — KEPT)")
    ax.plot(layers, med, color=SLATE, linestyle="--", linewidth=1.6,
            label="MoE ffn_down_exps layer median (128 experts/layer)")

    ax.annotate(
        f"blk.{top_moe_l} Expert #{by_layer[top_moe_l]['exp']}\nnorm = {by_layer[top_moe_l]['max']:.2f} ({by_layer[top_moe_l]['ratio']:.2f}x median)",
        xy=(top_moe_l, by_layer[top_moe_l]["max"]), xytext=(top_moe_l + 1.3, 1.44),
        fontsize=8.3, fontweight="bold", color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2)
    )
    ax.annotate(
        f"blk.{top_attn_l} attn_output\nnorm = {by_layer[top_attn_l]['attn']:.2f} (removed)",
        xy=(top_attn_l, by_layer[top_attn_l]["attn"]), xytext=(top_attn_l - 2.9, 1.44),
        fontsize=8.3, fontweight="bold", color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2)
    )

    var1 = prof["subspace_top5_var"][0]
    min_cos = ver["min_cross_layer_abs_cos"]
    rt_err = ver["roundtrip_max_abs_err"]
    ax.text(
        0.015, 0.06,
        f"Static SVD across all {prof['n_targets']} target matrices:\n"
        f"• Top-1 singular variance = {var1:.6f} (rank-1 adapter)\n"
        f"• Cross-layer cosine |cos| = {min_cos:.6f} (wsp_studio verify)\n"
        f"• Tensor round-trip max_abs_err = {rt_err:.1f}",
        transform=ax.transAxes, fontsize=8.0, color=DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=LIGHT_BG, edgecolor="#cbd5e1")
    )

    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_ylim(0.15, 1.62)
    ax.set_xlabel("Transformer Loop Layer Index (blk.6 .. blk.23)")
    ax.set_ylabel("Frobenius / Rank-1 LoRA Delta Norm")
    ax.set_title("Weight-Space Profile of abliteration-lora.gguf: Attention vs. MoE FFN Deltas")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_wsp_surgery.png")
    plt.close(fig)


def make_fig3() -> None:
    """Per-task BigCodeBench-Hard outcome matrix + per-condition throughput & wall-time panel."""
    d = load_json("results_bcb_hard_colab.json")
    cond_keys = ["raw_ablit", "harness_v2", "raw_wsp_mlp"]
    cond_labels = ["Raw Abliterated", "Harness v2", "WSP MLP-Only"]
    tids = [t.replace("BigCodeBench/", "") for t in d["task_ids"]]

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

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 5.0), gridspec_kw={"height_ratios": [1.25, 1.0]})

    color_map = {3: "#d1fae5", 2: "#f1f5f9", 1: "#fef3c7", 0: "#fee2e2"}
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
    ax1.set_title("(a) Paired Outcomes Across First 20 Canonical-Passing BigCodeBench-Hard Tasks")
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.tick_params(length=0)

    patches = [
        mpatches.Patch(facecolor="#d1fae5", edgecolor=GREEN, label="P = Pass"),
        mpatches.Patch(facecolor="#f1f5f9", edgecolor=SLATE, label="F = Assertion Failure"),
        mpatches.Patch(facecolor="#fef3c7", edgecolor=AMBER, label="E = Runtime Exception"),
        mpatches.Patch(facecolor="#fee2e2", edgecolor=RED, label="S = Truncated Syntax / Empty"),
    ]
    ax1.legend(handles=patches, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)

    # Panel (b): Per-task median & total wall time across the 3 L4 conditions (100% from JSON)
    l4_walls = [d["conditions"][k]["wall_s"] for k in cond_keys]
    l4_tps = [d["conditions"][k]["mean_gen_tps"] for k in cond_keys]
    l4_ptps = [d["conditions"][k]["mean_prompt_tps"] for k in cond_keys]
    y = np.arange(len(cond_keys))
    hb = ax2.barh(y, l4_walls, height=0.52, color=[SLATE, BLUE, GREEN])
    for bar, w_s, gt, pt in zip(hb, l4_walls, l4_tps, l4_ptps):
        ax2.text(
            w_s + 18, bar.get_y() + bar.get_height() / 2,
            f"{w_s:,.1f} s  ({gt:.1f} tok/s decode · {pt:.0f} tok/s prompt)",
            va="center", fontsize=8.3, fontweight="bold", color=DARK
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels(cond_labels, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1780)
    ax2.set_xlabel("Total Wall-Clock Time Across All 20 Tasks (seconds, Colab L4 CUDA0)")
    ax2.set_title("(b) Total Evaluation Wall Time & Throughput on Colab L4 (from results_bcb_hard_colab.json)")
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
    print("Generated 3 JSON-backed figures in:", OUT_DIR)
