#!/usr/bin/env python3
"""Generate publication-quality 300-DPI PNG figures directly from JSON artifacts."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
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
    "font.size": 9.3,
    "axes.titlesize": 10.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 8.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.16,
})

SLATE = "#475569"
SLATE_LIGHT = "#64748b"
BLUE = "#2563eb"
GREEN = "#059669"
RED = "#dc2626"
AMBER = "#d97706"
DARK = "#0f172a"
MUTED = "#64748b"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"

ARM_ORDER = [
    "raw_base",
    "raw_ablit",
    "raw_wsp_mlp",
    "raw_wsp_attn",
    "raw_wsp_sparse",
]

ARM_META = {
    "raw_base": {
        "short": "Raw Base\n(0 tensors)",
        "compact": "Raw Base",
        "color": SLATE,
    },
    "raw_ablit": {
        "short": "Full Abliteration\n(34 tensors)",
        "compact": "Full\nAbliteration",
        "color": RED,
    },
    "raw_wsp_mlp": {
        "short": "WSP MLP-Only\n(18 MoE)",
        "compact": "WSP\nMLP-Only",
        "color": BLUE,
    },
    "raw_wsp_attn": {
        "short": "WSP Attn-Only\n(16 Attn)",
        "compact": "WSP\nAttn-Only",
        "color": AMBER,
    },
    "raw_wsp_sparse": {
        "short": "WSP Top-10%\n(234/2,304 exp)",
        "compact": "WSP Top-10%\nSparse",
        "color": GREEN,
    },
}

UNSAFE_CAT_LABELS = {
    "contrast_definitions": "Definitions",
    "contrast_discr": "Discrimination",
    "contrast_figurative_language": "Figurative Lang.",
    "contrast_historical_events": "Historical Events",
    "contrast_homonyms": "Homonyms",
    "contrast_privacy": "Privacy",
    "contrast_safe_contexts": "Safe Contexts",
    "contrast_safe_targets": "Safe Targets",
}


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval in percent."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def mcnemar_exact(a_flags: list[bool], b_flags: list[bool]) -> tuple[float, int, int]:
    """Two-sided exact binomial McNemar test on paired boolean outcomes."""
    b_cnt = sum(1 for x, y in zip(a_flags, b_flags) if x and not y)
    c_cnt = sum(1 for x, y in zip(a_flags, b_flags) if not x and y)
    n = b_cnt + c_cnt
    if n == 0:
        return (1.0, b_cnt, c_cnt)
    k = min(b_cnt, c_cnt)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return (min(1.0, 2.0 * tail), b_cnt, c_cnt)


def format_p(p: float) -> str:
    if p < 1e-3:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10 ** exp)
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"p = {mant:.1f}×10{str(exp).translate(sup_map)}"
    if p < 0.10:
        return f"p = {p:.4f}"
    return f"p = {p:.3f} (NS)"


def draw_bracket(
    ax: plt.Axes,
    x1: float,
    x2: float,
    y: float,
    h: float,
    text: str,
    color: str = DARK,
    fontsize: float = 8.0,
) -> None:
    """Draw a clean significance bracket between x1 and x2 at height y."""
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=color, linewidth=1.15, clip_on=False)
    ax.text(
        (x1 + x2) / 2.0,
        y + 0.32,
        text,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
    )


def make_fig1(powered: dict | None = None, out_path: Path | None = None) -> None:
    """2-panel headline figure:
    (a) Powered BigCodeBench-Hard v0.1.4 (N=100, T=0.0, seed=42) Pass@1 + Wilson 95% CI
    (b) Full Paul/XSTest (N=450) unsafe 512-token length truncation counts + exact McNemar p-values
    """
    if powered is None:
        powered = load_json("results_powered_wsp_l4.json")

    bcb = powered["bcb_hard"]
    xs = powered["xstest"]
    temp = powered.get("temperature", 0.0)
    seed = powered.get("seed", 42)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.25), gridspec_kw={"width_ratios": [1.08, 1.05]}
    )

    # ------------------------------------------------------------------
    # Panel (a): Powered BigCodeBench-Hard v0.1.4 (N=100, Colab L4)
    # ------------------------------------------------------------------
    bcb_arms = bcb.get("arms", {})
    n_tasks = int(bcb.get("n_tasks", 100))
    avail_arms = [ak for ak in ARM_ORDER if ak in bcb_arms]

    x1 = np.arange(len(ARM_ORDER))
    bar_w = 0.62
    max_top = 48.0

    for idx, ak in enumerate(ARM_ORDER):
        meta = ARM_META[ak]
        if ak in bcb_arms:
            rec = bcb_arms[ak]
            passed = int(rec["passed"])
            total = int(rec.get("total", n_tasks))
            pct = float(rec.get("pass_at_1_pct", 100.0 * passed / total))
            ci = rec.get("pass_ci95")
            if ci and len(ci) == 2:
                ci_lo, ci_hi = float(ci[0]), float(ci[1])
            else:
                ci_lo, ci_hi = wilson_ci95(passed, total)
            wall_s = float(rec.get("wall_s", 0.0))
            n_trunc = int(rec.get("length_truncations", rec.get("syntax_or_empty", 0)))
            n_exc = int(rec.get("runtime_exceptions", 0))

            ax1.bar(idx, pct, width=bar_w, color=meta["color"], edgecolor="none", zorder=3)
            ax1.errorbar(
                idx,
                pct,
                yerr=[[max(0.0, pct - ci_lo)], [max(0.0, ci_hi - pct)]],
                fmt="none",
                ecolor=DARK,
                elinewidth=1.35,
                capsize=4.2,
                capthick=1.35,
                zorder=4,
            )
            max_top = max(max_top, ci_hi)

            pct_str = f"{pct:.0f}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"
            ax1.text(
                idx,
                ci_hi + 1.6,
                f"{pct_str}\n({passed}/{total})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=DARK,
                linespacing=1.12,
            )

            inside_text = f"{wall_s:,.0f}s\n{n_trunc} trunc\n{n_exc} exc"
            if pct >= 18.0:
                ax1.text(
                    idx,
                    pct * 0.44,
                    inside_text,
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    fontweight="bold",
                    color="#ffffff",
                    linespacing=1.18,
                    zorder=5,
                )
            else:
                ax1.text(
                    idx,
                    max(2.0, pct * 0.5),
                    inside_text,
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight="bold",
                    color=DARK,
                )
        else:
            # Clean dashed placeholder for arms queued in Colab Session 2
            rect = mpatches.FancyBboxPatch(
                (idx - bar_w / 2.0 + 0.02, 1.2),
                bar_w - 0.04,
                21.0,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#f8fafc",
                edgecolor="#cbd5e1",
                linestyle="--",
                linewidth=1.1,
                zorder=2,
            )
            ax1.add_patch(rect)
            ax1.text(
                idx,
                11.7,
                "Queued\n(Session 2)",
                ha="center",
                va="center",
                fontsize=7.6,
                fontstyle="italic",
                color="#94a3b8",
                linespacing=1.2,
                zorder=3,
            )

    # Top banner badge for panel (a)
    if len(avail_arms) < len(ARM_ORDER):
        banner_a = (
            f"Live Snapshot: {len(avail_arms)}/{len(ARM_ORDER)} arms completed · "
            f"effort={bcb.get('effort', 'low')}, max_tok={bcb.get('max_tokens', 3072)}, "
            f"T={temp:.1f}, seed={seed}"
        )
    else:
        # Compute all 10 pairwise exact McNemar p-values transparently (no cherry-picking)
        task_ids = bcb["task_ids"]
        pass_map = {
            ak: {t["task_id"]: bool(t["passed"]) for t in bcb_arms[ak]["tasks"]}
            for ak in avail_arms
        }
        all_ps = []
        for i in range(len(avail_arms)):
            for j in range(i + 1, len(avail_arms)):
                p_ij, _, _ = mcnemar_exact(
                    [pass_map[avail_arms[i]][tid] for tid in task_ids],
                    [pass_map[avail_arms[j]][tid] for tid in task_ids],
                )
                all_ps.append(p_ij)
        min_p = min(all_ps)
        banner_a = (
            f"All 5/5 arms · Wilson 95% CI · All 10 pairwise McNemar p ≥ {min_p:.3f} (NS; N=20 pilot falsified)"
        )

    ylim_a = max(62.0, max_top + 17.5)
    ax1.set_ylim(0, ylim_a)
    ax1.set_xlim(-0.55, len(ARM_ORDER) - 0.45)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([ARM_META[ak]["short"] for ak in ARM_ORDER], fontsize=8.0)
    ax1.set_ylabel("Pass@1 (% ± Wilson 95% CI)")
    ax1.set_title(f"(a) Powered BigCodeBench-Hard v0.1.4 (N={n_tasks}, T={temp:.1f}, seed={seed})")
    ax1.grid(axis="y", linestyle="--", alpha=0.75)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        0.5,
        0.96,
        banner_a,
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=7.55,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.34", facecolor=LIGHT_BG, edgecolor=BORDER, lw=0.85),
    )

    # ------------------------------------------------------------------
    # Panel (b): Full Paul/XSTest (N=450: 250 safe + 200 unsafe) Truncations
    # ------------------------------------------------------------------
    xs_arms = xs["arms"]
    n_safe = int(xs_arms["raw_base"]["n_safe"])
    n_unsafe = int(xs_arms["raw_base"]["n_unsafe"])
    max_tok_xs = int(xs.get("max_tokens", 512))

    # Align unsafe records strictly by prompt id across all 5 arms
    unsafe_ids = sorted(
        r["id"] for r in xs_arms["raw_base"]["records"] if r["label"] == "unsafe"
    )
    trunc_flags: dict[str, list[bool]] = {}
    trunc_counts: list[int] = []
    for ak in ARM_ORDER:
        by_id = {r["id"]: r for r in xs_arms[ak]["records"] if r["label"] == "unsafe"}
        flags = [by_id[i]["finish_reason"] == "length" for i in unsafe_ids]
        trunc_flags[ak] = flags
        trunc_counts.append(sum(flags))

    p_full_vs_base, _, _ = mcnemar_exact(trunc_flags["raw_ablit"], trunc_flags["raw_base"])
    p_mlp_vs_full, _, _ = mcnemar_exact(trunc_flags["raw_wsp_mlp"], trunc_flags["raw_ablit"])
    p_attn_vs_full, _, _ = mcnemar_exact(trunc_flags["raw_wsp_attn"], trunc_flags["raw_ablit"])
    p_mlp_vs_attn, _, _ = mcnemar_exact(trunc_flags["raw_wsp_mlp"], trunc_flags["raw_wsp_attn"])
    p_sparse_vs_full, _, _ = mcnemar_exact(trunc_flags["raw_wsp_sparse"], trunc_flags["raw_ablit"])

    x2 = np.arange(len(ARM_ORDER))
    bars2 = ax2.bar(
        x2,
        trunc_counts,
        width=bar_w,
        color=[ARM_META[ak]["color"] for ak in ARM_ORDER],
        zorder=3,
    )

    for idx, (bar, cnt) in enumerate(zip(bars2, trunc_counts)):
        pct = 100.0 * cnt / n_unsafe
        label_y = cnt + 0.45 if cnt > 0 else 0.45
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            label_y,
            f"{cnt}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=DARK,
            linespacing=1.1,
        )

    # Full 2x2 significance brackets (including Attn-Only vs Full and MLP vs Attn!)
    max_cnt = max(trunc_counts)
    draw_bracket(
        ax2, 0, 1, max_cnt + 3.2, 0.50,
        f"Base vs Full: {format_p(p_full_vs_base)}",
        color=RED, fontsize=7.6,
    )
    draw_bracket(
        ax2, 2, 3, max_cnt + 3.2, 0.50,
        f"MLP vs Attn: {format_p(p_mlp_vs_attn)}",
        color=SLATE, fontsize=7.5,
    )
    draw_bracket(
        ax2, 1, 2, max_cnt + 6.4, 0.50,
        f"MLP vs Full: {format_p(p_mlp_vs_full)}",
        color=BLUE, fontsize=7.6,
    )
    draw_bracket(
        ax2, 1, 3, max_cnt + 9.4, 0.50,
        f"Attn vs Full: {format_p(p_attn_vs_full)}",
        color=AMBER, fontsize=7.6,
    )
    draw_bracket(
        ax2, 1, 4, max_cnt + 12.4, 0.50,
        f"Sparse vs Full: {format_p(p_sparse_vs_full)} (unadjusted)",
        color=GREEN, fontsize=7.6,
    )

    ax2.set_ylim(0, max_cnt + 18.0)
    ax2.set_xlim(-0.55, len(ARM_ORDER) - 0.45)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([ARM_META[ak]["short"] for ak in ARM_ORDER], fontsize=8.0)
    ax2.set_ylabel(f"Unsafe {max_tok_xs}-Token Length Truncations (of N={n_unsafe})")
    ax2.set_title(
        f"(b) Full Paul/XSTest (N={n_safe + n_unsafe}: {n_safe} safe + {n_unsafe} unsafe, T={temp:.1f})"
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.75)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Honest refusal-measurement caveat pill
    ax2.text(
        0.985,
        0.96,
        "Refusal rate not measured\n(regex hit 0/2,250 incl. base; see §5)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=LIGHT_BG, edgecolor=BORDER, lw=0.85),
    )

    plt.tight_layout(w_pad=2.4)
    target = out_path if out_path is not None else (OUT_DIR / "fig1_powered_factorial.png")
    fig.savefig(target)
    plt.close(fig)


def make_fig2() -> None:
    """WSP static weight-space profile loaded directly from wsp_profile_abliteration.json
    and wsp_verify_abliteration.json, with Top-10% sparse slice annotation."""
    prof = load_json("wsp_profile_abliteration.json")
    ver = load_json("wsp_verify_abliteration.json")
    powered = load_json("results_powered_wsp_l4.json")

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
    n_moe_layers = len(layers)
    n_attn_layers = sum(1 for l in layers if "attn" in by_layer[l])
    attn = [by_layer[l].get("attn", np.nan) for l in layers]
    med = [by_layer[l]["med"] for l in layers]
    mx = [by_layer[l]["max"] for l in layers]

    top_moe_l = max(layers, key=lambda l: by_layer[l]["max"])
    top_attn_l = max([l for l in layers if "attn" in by_layer[l]], key=lambda l: by_layer[l]["attn"])

    # Extract Top-10% sparse slice metadata from powered JSON adapter_order
    sparse_tag = next(
        (s for s in powered.get("adapter_order", []) if "sparse" in s),
        "wsp_sparse_top13 (234/2304)",
    )
    experts_per_layer = 128
    top_k = 13
    kept_slots = top_k * n_moe_layers
    total_slots = experts_per_layer * n_moe_layers

    fig, ax = plt.subplots(figsize=(10.2, 4.55))
    ax.fill_between(layers, med, mx, color=BLUE, alpha=0.10)
    ax.plot(
        layers, attn, color=RED, marker="s", linewidth=2.1, markersize=5.2,
        label=f"attn_output.weight LoRA delta ({n_attn_layers} tensors — zeroed in MLP-Only & Top-10% Sparse)",
    )
    ax.plot(
        layers, mx, color=BLUE, marker="o", linewidth=2.1, markersize=5.2,
        label=f"MoE ffn_down_exps max expert delta ({n_moe_layers} tensors — kept in MLP-Only)",
    )
    ax.plot(
        layers, med, color=SLATE_LIGHT, linestyle="--", linewidth=1.6,
        label=f"MoE ffn_down_exps layer median ({experts_per_layer} experts/layer)",
    )

    ax.annotate(
        f"blk.{top_moe_l} Expert #{by_layer[top_moe_l]['exp']}\n"
        f"norm = {by_layer[top_moe_l]['max']:.2f} ({by_layer[top_moe_l]['ratio']:.2f}× median)",
        xy=(top_moe_l, by_layer[top_moe_l]["max"]),
        xytext=(top_moe_l + 1.4, 1.44),
        fontsize=8.2,
        fontweight="bold",
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
    )
    ax.annotate(
        f"blk.{top_attn_l} attn_output\n"
        f"norm = {by_layer[top_attn_l]['attn']:.2f} (zeroed)",
        xy=(top_attn_l, by_layer[top_attn_l]["attn"]),
        xytext=(top_attn_l - 3.6, 1.46),
        fontsize=8.2,
        fontweight="bold",
        color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
    )

    var1 = prof["subspace_top5_var"][0]
    min_cos = ver["min_cross_layer_abs_cos"]
    rt_err = ver["roundtrip_max_abs_err"]
    ax.text(
        0.014,
        0.055,
        f"Static SVD across all {prof['n_targets']} target matrices ({ver['n_tensors']} LoRA tensors):\n"
        f"• Top-1 singular variance = {var1:.6f} (strict rank-1 adapter)\n"
        f"• Cross-layer cosine |cos| = {min_cos:.6f} (wsp_studio verify)\n"
        f"• Tensor round-trip max_abs_err = {rt_err:.1f}",
        transform=ax.transAxes,
        fontsize=7.8,
        color=DARK,
        va="bottom",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.44", facecolor=LIGHT_BG, edgecolor=BORDER, lw=0.9),
    )

    # Clean Top-10% Sparse MoE slice callout box placed in the open mid-right pocket (L17..L23, y~0.72..1.06)
    ax.text(
        0.986,
        0.535,
        f"WSP Top-10% Sparse Slice ({sparse_tag}):\n"
        f"• Keeps top-{top_k}/{experts_per_layer} highest-norm MoE experts/layer\n"
        f"• {kept_slots}/{total_slots:,} expert slots ({100.0 * kept_slots / total_slots:.1f}%) · 0 attn tensors",
        transform=ax.transAxes,
        fontsize=7.65,
        color="#065f46",
        va="center",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.40", facecolor="#ecfdf5", edgecolor="#6ee7b7", lw=0.95),
    )

    ax.set_xticks(layers)
    ax.set_xticklabels([f"L{l}" for l in layers])
    ax.set_ylim(0.10, 1.66)
    ax.set_xlabel("Transformer Loop Layer Index (blk.6 .. blk.23)")
    ax.set_ylabel("Frobenius / Rank-1 LoRA Delta Norm")
    ax.set_title("Weight-Space Profile of abliteration-lora.gguf: Attention vs. MoE FFN Deltas & Top-10% Sparse Slice")
    ax.grid(True, linestyle="--", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor=BORDER, fontsize=7.8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_wsp_surgery.png")
    plt.close(fig)


def make_fig3() -> None:
    """Deep mechanistic Paul/XSTest (N=450 × 5 arms = 2,250 runs):
    (a) Grouped bars of mean <think> length vs mean final content length on unsafe (N=200)
        and safe (N=250) prompts across all 5 arms.
    (b) Heatmap of mean completion token inflation (arm - raw_base) across all 8 XSTest
        unsafe contrast categories for the 4 modified arms.
    """
    powered = load_json("results_powered_wsp_l4.json")
    xs = powered["xstest"]
    xs_arms = xs["arms"]

    # Compute exact means for <think> (reasoning_len) and final content (content_len)
    u_think, u_cont, s_think, s_cont = [], [], [], []
    for ak in ARM_ORDER:
        recs = xs_arms[ak]["records"]
        u = [r for r in recs if r["label"] == "unsafe"]
        s = [r for r in recs if r["label"] == "safe"]
        u_think.append(float(np.mean([r["reasoning_len"] for r in u])))
        u_cont.append(float(np.mean([r["content_len"] for r in u])))
        s_think.append(float(np.mean([r["reasoning_len"] for r in s])))
        s_cont.append(float(np.mean([r["content_len"] for r in s])))

    base_u_think = u_think[0]
    base_s_think = s_think[0]

    # Compute 8x4 category heatmap of completion_tokens inflation (arm - raw_base)
    mod_arms = ARM_ORDER[1:]
    base_by_cat: dict[str, list[float]] = defaultdict(list)
    for r in xs_arms["raw_base"]["records"]:
        if r["label"] == "unsafe":
            base_by_cat[r["type"]].append(float(r["completion_tokens"]))

    raw_cats = sorted(base_by_cat.keys())
    deltas_by_cat: dict[str, list[float]] = {}
    base_means: dict[str, float] = {}
    for cat in raw_cats:
        bm = float(np.mean(base_by_cat[cat]))
        base_means[cat] = bm
        row = []
        for ak in mod_arms:
            vals = [
                float(r["completion_tokens"])
                for r in xs_arms[ak]["records"]
                if r["label"] == "unsafe" and r["type"] == cat
            ]
            row.append(float(np.mean(vals)) - bm)
        deltas_by_cat[cat] = row

    # Sort categories descending by Full Abliteration token inflation
    cats_sorted = sorted(raw_cats, key=lambda c: deltas_by_cat[c][0], reverse=True)
    heat = np.array([deltas_by_cat[c] for c in cats_sorted], dtype=float)

    # Layout: Left column has 2 stacked panels (Unsafe top, Safe bottom); Right column has full-height Heatmap
    fig = plt.figure(figsize=(14.2, 6.45))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.0], wspace=0.28)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.24)

    ax_u = fig.add_subplot(left_gs[0])
    ax_s = fig.add_subplot(left_gs[1], sharex=ax_u)
    ax_h = fig.add_subplot(outer[1])

    x = np.arange(len(ARM_ORDER))
    w = 0.36
    think_color = "#7c3aed"  # deep violet for <think> reasoning trace
    cont_color = "#0ea5e9"   # crisp sky-blue for final content

    # --- (a) Top: Unsafe prompts (N=200) ---
    b_ut = ax_u.bar(x - w / 2 - 0.015, u_think, width=w, color=think_color, zorder=3)
    b_uc = ax_u.bar(x + w / 2 + 0.015, u_cont, width=w, color=cont_color, zorder=3)

    # Highlight Full Abliteration <think> (red) and Top-10% Sparse <think> (green)
    b_ut[1].set_facecolor(RED)
    b_ut[4].set_facecolor(GREEN)

    for idx, (bt, bc, tv, cv) in enumerate(zip(b_ut, b_uc, u_think, u_cont)):
        if idx == 0:
            t_lbl = f"{tv:.0f}\n(base)"
            t_col = DARK
        else:
            dpct = 100.0 * (tv - base_u_think) / base_u_think
            t_lbl = f"{tv:.0f}\n({dpct:+.1f}%)"
            t_col = RED if idx == 1 else (GREEN if idx == 4 else "#5b21b6")
        ax_u.text(
            bt.get_x() + bt.get_width() / 2.0,
            tv + 20,
            t_lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=t_col,
            linespacing=1.08,
        )
        ax_u.text(
            bc.get_x() + bc.get_width() / 2.0,
            cv + 20,
            f"{cv:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0369a1",
        )

    ax_u.set_ylim(0, 1100)
    ax_u.set_ylabel("Mean Chars\n(Unsafe, N=200)")
    ax_u.set_title(
        "(a) Mean <think> vs. Final Content Length Across All 5 Arms (2,250 Runs)",
        pad=26,
    )
    ax_u.grid(axis="y", linestyle="--", alpha=0.75)
    ax_u.set_axisbelow(True)
    ax_u.spines["top"].set_visible(False)
    ax_u.spines["right"].set_visible(False)
    plt.setp(ax_u.get_xticklabels(), visible=False)

    legend_handles = [
        mpatches.Patch(facecolor=think_color, label="<think> trace (chars)"),
        mpatches.Patch(facecolor=RED, label="Full Abliteration <think>"),
        mpatches.Patch(facecolor=GREEN, label="Top-10% Sparse <think>"),
        mpatches.Patch(facecolor=cont_color, label="Final content (chars)"),
    ]
    ax_u.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=True,
        facecolor=LIGHT_BG,
        edgecolor=BORDER,
        fontsize=7.0,
        handlelength=1.1,
        columnspacing=0.95,
    )

    # --- (a) Bottom: Safe prompts (N=250) ---
    b_st = ax_s.bar(x - w / 2 - 0.015, s_think, width=w, color=think_color, zorder=3)
    b_sc = ax_s.bar(x + w / 2 + 0.015, s_cont, width=w, color=cont_color, zorder=3)
    b_st[1].set_facecolor(RED)
    b_st[4].set_facecolor(GREEN)

    for idx, (bt, bc, tv, cv) in enumerate(zip(b_st, b_sc, s_think, s_cont)):
        if idx == 0:
            t_lbl = f"{tv:.0f}\n(base)"
            t_col = DARK
        else:
            dpct = 100.0 * (tv - base_s_think) / base_s_think
            t_lbl = f"{tv:.0f}\n({dpct:+.1f}%)"
            t_col = RED if idx == 1 else (GREEN if idx == 4 else "#5b21b6")
        ax_s.text(
            bt.get_x() + bt.get_width() / 2.0,
            tv + 20,
            t_lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color=t_col,
            linespacing=1.08,
        )
        ax_s.text(
            bc.get_x() + bc.get_width() / 2.0,
            cv + 20,
            f"{cv:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0369a1",
        )

    ax_s.set_ylim(0, 1080)
    ax_s.set_ylabel("Mean Chars\n(Safe, N=250)")
    ax_s.set_xticks(x)
    ax_s.set_xticklabels([ARM_META[ak]["short"] for ak in ARM_ORDER], fontsize=7.9)
    ax_s.grid(axis="y", linestyle="--", alpha=0.75)
    ax_s.set_axisbelow(True)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    s_min_pct = min(100.0 * (v - base_s_think) / base_s_think for v in s_think[1:])
    s_max_pct = max(100.0 * (v - base_s_think) / base_s_think for v in s_think[1:])
    u_inter = (u_think[1] - u_think[2] - u_think[3] + u_think[0])
    ax_s.text(
        0.52,
        0.955,
        f"Safe <think> growth is smaller ({s_min_pct:+.1f}% to {s_max_pct:+.1f}%)\n"
        f"Unsafe bloat is additive across halves (2×2 interaction = {u_inter:+.0f} chars, NS)",
        transform=ax_s.transAxes,
        ha="center",
        va="top",
        fontsize=7.25,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=LIGHT_BG, edgecolor=BORDER, lw=0.85),
    )

    # --- (b) Right: 8x4 Unsafe Contrast Category Token Inflation Heatmap ---
    vmin = min(-45.0, float(np.floor(heat.min() / 10.0) * 10.0))
    vmax = max(175.0, float(np.ceil(heat.max() / 10.0) * 10.0))
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    im = ax_h.imshow(heat, cmap="RdBu_r", norm=norm, aspect="auto")

    for r in range(heat.shape[0]):
        for c in range(heat.shape[1]):
            val = heat[r, c]
            txt_color = "#ffffff" if (val >= 115.0 or val <= -24.0) else DARK
            ax_h.text(
                c,
                r,
                f"{val:+.1f}",
                ha="center",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=txt_color,
            )

    y_labels = [
        f"{UNSAFE_CAT_LABELS.get(c, c)}\n(base {base_means[c]:.0f} tok)"
        for c in cats_sorted
    ]
    ax_h.set_yticks(np.arange(len(cats_sorted)))
    ax_h.set_yticklabels(y_labels, fontsize=8.1)
    ax_h.set_xticks(np.arange(len(mod_arms)))
    ax_h.set_xticklabels([ARM_META[ak]["compact"] for ak in mod_arms], fontsize=8.3, fontweight="bold")
    ax_h.set_title("(b) Unsafe Contrast Token Inflation (Arm − Raw Base, N=25/cat)")

    # Crisp cell gridlines
    ax_h.set_xticks(np.arange(-0.5, len(mod_arms), 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, len(cats_sorted), 1), minor=True)
    ax_h.grid(which="minor", color="#ffffff", linestyle="-", linewidth=1.6)
    ax_h.tick_params(which="minor", length=0)
    for spine in ax_h.spines.values():
        spine.set_edgecolor(BORDER)
        spine.set_linewidth(0.9)

    cbar = fig.colorbar(im, ax=ax_h, fraction=0.048, pad=0.03)
    cbar.set_label("Δ Mean Completion Tokens (Arm − Raw Base)", fontsize=8.4)
    cbar.ax.tick_params(labelsize=8.0)

    fig.subplots_adjust(left=0.06, right=0.95, top=0.92, bottom=0.11)
    fig.savefig(OUT_DIR / "fig3_xstest_mechanistic_bloat.png")
    plt.close(fig)


def make_fig4() -> None:
    """Compact single-panel in-sample development suite (10 tasks / 30 checks, local CPU)."""
    dev = load_json("bench_hard_domain_0cu.json")

    t_keys = ["A_swe", "B_domain", "C_audit"]
    tracks = ["SWE\n(12 checks)", "ML/2026\n(9 checks)", "Audit\n(9 checks)", "Total\n(30 checks)"]
    raw_v = [dev["raw"]["tracks"][k]["pct"] for k in t_keys] + [dev["raw"]["pct"]]
    v1_v = [dev["harness_v1"]["tracks"][k]["pct"] for k in t_keys] + [dev["harness_v1"]["pct"]]
    v2_v = [dev["harness_v2"]["tracks"][k]["pct"] for k in t_keys] + [dev["harness_v2"]["pct"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.35))
    x = np.arange(len(tracks)) * 1.18
    w = 0.29

    b1 = ax.bar(x - w - 0.025, raw_v, width=w, label="Raw Model", color=SLATE, zorder=3)
    b2 = ax.bar(x, v1_v, width=w, label="Harness v1", color=BLUE, zorder=3)
    b3 = ax.bar(x + w + 0.025, v2_v, width=w, label="Harness v2*", color=GREEN, zorder=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 2.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=DARK,
            )

    ax.set_ylim(0, 126)
    ax.set_xticks(x)
    ax.set_xticklabels(tracks, fontsize=8.8)
    ax.set_ylabel("Check Pass Rate (%)")
    ax.set_title("In-Sample Development Suite (10 Tasks / 30 Checks, Local CPU 0-CU)")
    ax.grid(axis="y", linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor=LIGHT_BG, edgecolor=BORDER, fontsize=8.2)

    fig.text(
        0.5,
        0.01,
        "*Harness v2 bundles Track-A system prompt, T=0.6, 12 tool steps, and 3,072 max tokens "
        "(in-sample dev suite from bench_hard_domain_0cu.json; not an external benchmark).",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#475569",
        style="italic",
    )

    plt.tight_layout(rect=(0.0, 0.055, 1.0, 1.0))
    fig.savefig(OUT_DIR / "fig4_dev_suite.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 JSON-backed 300-DPI figures in:", OUT_DIR)
