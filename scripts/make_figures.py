#!/usr/bin/env python3
"""Generate the four 300-DPI figures in assets/ from the committed result JSON files.

Every plotted number is read or recomputed from benchmarks/results/*.json, and
every stored statistic is re-derived from per-task vectors before drawing. Run
settings that the result files do not store are parsed (not imported) from the
benchmark runner and the PRESETS table in src/exec_verify.py.

    python scripts/make_figures.py                  # write assets/*.png
    python scripts/make_figures.py --print-claims   # also print verified numbers
    python scripts/make_figures.py --dry            # verify and lay out only
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox, blended_transform_factory

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
RUNNER = REPO_ROOT / "benchmarks" / "run_sovereign_suite.py"
PRESETS_FILE = REPO_ROOT / "src" / "exec_verify.py"
ASSETS_DIR = REPO_ROOT / "assets"

DPI = 300
WIDTH_IN = 7.2
FOOTER_PT = 9.2
N_BOOT = 5000
SEED = 42
Z95 = 1.95996  # same constant as the benchmark runners

# Okabe-Ito hues; the neutral grey (darkened for separation) is always "base".
INK = "#1a1a1a"
INK_2 = "#4d4d4d"
GRID = "#e3e3e3"
SPINE = "#8c8c8c"
C_BASE = "#666666"       # untouched base / raw
C_BASE_HIGH = "#56B4E9"  # untouched base, effort=high
C_HARNESS = "#0072B2"
C_FULL = "#D55E00"       # full abliteration
C_MLP = "#009E73"        # MLP (MoE) half
C_ATTN = "#E69F00"       # attention half
C_SPARSE = "#CC79A7"
HATCH_HARNESS = "//"
HATCH_UNMATCHED = ".."

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "hatch.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.bbox": None,
}

DOMAIN_LABELS = {"frontier_ml": "Frontier ML", "macos_forensics": "Systems security"}
TRACK_LABELS = {"A_swe": "SWE", "B_domain": "ML", "C_audit": "Audit"}
DEV_TASK_LABELS = {
    "A1_swe_kv_lru": "A1 KV/LRU cache",
    "A2_swe_autograd_attn": "A2 attention grad",
    "A3_swe_quant4_pack": "A3 4-bit packing",
    "A4_swe_grad_accum": "A4 grad accum.",
    "B1_zero_memory_math": "B1 memory math",
    "B2_lora_rslora_mcnemar": "B2 LoRA / stats",
    "B3_2026_frontier_synth": "B3 2026 synthesis",
    "C1_audit_ml_pipeline": "C1 ML pipeline",
    "C2_audit_rl_verifier": "C2 RL verifier",
    "C3_audit_path_sec": "C3 path security",
}
XS_ARMS = ["raw_base", "raw_ablit", "raw_wsp_mlp", "raw_wsp_attn", "raw_wsp_sparse"]
XS_LABEL = {
    "raw_base": "Base",
    "raw_ablit": "Full",
    "raw_wsp_mlp": "MLP-only",
    "raw_wsp_attn": "Attn-only",
    "raw_wsp_sparse": "Sparse\nMoE",
}
XS_COLOR = {
    "raw_base": C_BASE,
    "raw_ablit": C_FULL,
    "raw_wsp_mlp": C_MLP,
    "raw_wsp_attn": C_ATTN,
    "raw_wsp_sparse": C_SPARSE,
}
HE_ARMS = [
    ("raw_base_low", "Raw, effort=low", C_BASE, None),
    ("raw_base_high", "Raw, effort=high", C_BASE_HIGH, None),
    ("harness_budget_exec", "Harness", C_HARNESS, HATCH_HARNESS),
]

PLATFORM_TERMS = re.compile(
    r"mac\s?os|\bmacs?\b|\bxnu\b|\btcc\b|apple\s+silicon|\bdfu\b|forensic", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def check(cond: bool, what: str) -> None:
    """Assertion that survives `python -O`."""
    if not cond:
        raise AssertionError(f"verification failed: {what}")


def close(got, stored, what: str, tol: float = 1e-4) -> None:
    got_l = got if isinstance(got, (list, tuple)) else [got]
    stored_l = stored if isinstance(stored, (list, tuple)) else [stored]
    check(
        len(got_l) == len(stored_l) and all(abs(a - b) <= tol for a, b in zip(got_l, stored_l)),
        f"{what}: recomputed {got} != stored {stored}",
    )


def wilson(k: int, n: int) -> tuple[float, float]:
    """Wilson score 95% interval in percent."""
    p = k / n
    denom = 1.0 + Z95 * Z95 / n
    center = (p + Z95 * Z95 / (2 * n)) / denom
    half = Z95 * math.sqrt((p * (1 - p) + Z95 * Z95 / (4 * n)) / n) / denom
    return 100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half)


def wilson2(k: int, n: int) -> list[float]:
    return [round(v, 2) for v in wilson(k, n)]


def mcnemar_p(pos: int, neg: int) -> float:
    """Exact two-sided McNemar p from the discordant counts."""
    n = pos + neg
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n)


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    adjusted, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(sorted(range(len(pvals)), key=pvals.__getitem__)):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adjusted[i] = running
    return adjusted


def boot_ci(n: int, stat) -> tuple[float, float]:
    """Percentile bootstrap over task indices (5,000 resamples, seed 42)."""
    rng = random.Random(SEED)
    vals = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(N_BOOT))
    return vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT)]


def paired(base: list[int], cand: list[int]) -> dict:
    n = len(base)
    check(n == len(cand) and n > 0, "paired vectors differ in length")
    pos = sum(1 for a, b in zip(base, cand) if not a and b)
    neg = sum(1 for a, b in zip(base, cand) if a and not b)
    diff = [int(b) - int(a) for a, b in zip(base, cand)]
    lo, hi = boot_ci(n, lambda idx: 100.0 * sum(diff[i] for i in idx) / n)
    return {
        "n": n,
        "diff_pp": 100.0 * sum(diff) / n,
        "pos": pos,
        "neg": neg,
        "p": mcnemar_p(pos, neg),
        "ci": (lo, hi),
    }


def verify_paired(got: dict, stored: dict, what: str) -> dict:
    close(round(got["diff_pp"], 2), stored["diff_pp"], f"{what} diff_pp")
    close(got["pos"], stored["discordant_pos"], f"{what} discordant_pos")
    close(got["neg"], stored["discordant_neg"], f"{what} discordant_neg")
    p_stored = stored["mcnemar_exact_p"]
    close(got["p"], p_stored, f"{what} p")
    check(math.isclose(got["p"], p_stored, rel_tol=1e-3), f"{what} p relative: {got['p']} vs {p_stored}")
    close([round(v, 2) for v in got["ci"]], stored["bootstrap_ci95_pp"], f"{what} bootstrap CI")
    return got


def by_key(records: list[dict], key: str, ids: list) -> list[dict]:
    table = {r[key]: r for r in records}
    check(len(table) == len(records) == len(ids), f"duplicate or missing {key}")
    return [table[i] for i in ids]


# ---------------------------------------------------------------------------
# Load and verify
# ---------------------------------------------------------------------------

def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def runner_settings() -> dict:
    """Decode settings: the PRESETS literal, plus the runner's literal raw-arm calls."""
    presets = None
    for node in ast.parse(PRESETS_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(getattr(t, "id", "") == "PRESETS" for t in targets):
                presets = ast.literal_eval(node.value)
    check(presets is not None, f"PRESETS not found in {PRESETS_FILE.name}")
    he, kb, bcb = presets["humaneval"], presets["kb"], presets["bcb"]

    raw_calls = []
    for node in ast.walk(ast.parse(RUNNER.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "chat_complete":
            kw = {k.arg: k.value.value for k in node.keywords if isinstance(k.value, ast.Constant)}
            if "max_tokens" in kw and "reasoning_budget" not in kw and kw.get("seed") == SEED:
                raw_calls.append(kw)
    check(sorted(c["effort"] for c in raw_calls) == ["high", "low"], "raw HumanEval calls not found")
    check({c["max_tokens"] for c in raw_calls} == {he["max_tokens"]},
          "HumanEval max_tokens differs between arms")
    check(all(c["temperature"] == 0.0 for c in [he, kb, bcb, *raw_calls]), "temperature is not 0")
    check({he["seed"], kb["seed"], bcb["seed"]} == {SEED}, "first-pass seed is not 42")
    return {
        "he_max_tokens": he["max_tokens"],
        "he_budget": he["budget"],
        "he_repair_budget": he["repair_budget"],
        "he_repair_seed": he["repair_seed"],
        "kb_budget": kb["budget"],
        "kb_max_tokens": kb["max_tokens"],
        "kb_effort": kb["effort"],
        "bcb_effort": bcb["effort"],
        "bcb_max_tokens": bcb["max_tokens"],
        "bcb_budget": bcb["budget"],
    }


def verify_domain(suite: dict, max_tokens: int) -> dict:
    dk = suite["domain_knowledge"]
    ids = [t["id"] for t in dk["arms"]["raw_base"]["tasks"]]
    check(len(ids) == dk["n_tasks"], "domain n_tasks")
    out = {"n": len(ids), "arms": {}}
    vectors, ceiling = {}, []
    for arm in ("raw_base", "harness_kb"):
        rec = dk["arms"][arm]
        tasks = by_key(rec["tasks"], "id", ids)
        vec = [int(t["passed"]) for t in tasks]
        vectors[arm] = vec
        hit = sum(t["markers_hit"] for t in tasks)
        total = sum(t["markers_total"] for t in tasks)
        close(sum(vec), rec["passed"], f"domain {arm} passed")
        close(wilson2(sum(vec), len(vec)), rec["pass_ci95"], f"domain {arm} CI")
        close(round(100.0 * sum(vec) / len(vec), 2), rec["pass_pct"], f"domain {arm} pct")
        close(hit, rec["markers_hit"], f"domain {arm} markers_hit")
        close(total, rec["markers_total"], f"domain {arm} markers_total")
        close(round(100.0 * hit / total, 2), rec["marker_recall_pct"], f"domain {arm} recall")
        close(sum(t["exact_all_3"] for t in tasks), rec["exact_all_3"], f"domain {arm} exact")
        groups = {}
        for key, label in DOMAIN_LABELS.items():
            sub = [int(t["passed"]) for t in tasks if t["domain"] == key]
            groups[label] = (sum(sub), len(sub))
        check(sum(n for _, n in groups.values()) == len(vec), "unmapped domain key")
        out["arms"][arm] = {"groups": {"All": (sum(vec), len(vec)), **groups}, "markers": (hit, total),
                            "exact": rec["exact_all_3"]}
        if arm == "raw_base":
            ceiling = [t["tokens"] >= max_tokens for t in tasks]
    out["paired"] = verify_paired(
        paired(vectors["raw_base"], vectors["harness_kb"]), dk["paired_vs_raw_base"], "domain paired"
    )
    keep = [i for i, hit_limit in enumerate(ceiling) if not hit_limit]
    out["ceiling"] = {
        "max_tokens": max_tokens,
        "hits": sum(ceiling),
        "raw": sum(vectors["raw_base"][i] for i in keep),
        "kb": sum(vectors["harness_kb"][i] for i in keep),
        "paired": paired([vectors["raw_base"][i] for i in keep], [vectors["harness_kb"][i] for i in keep]),
    }
    return out


def verify_humaneval(suite: dict, budget: int) -> dict:
    he = suite["humaneval_plus"]
    ids = [t["task_id"] for t in he["arms"]["raw_base_low"]["tasks"]]
    check(len(ids) == he["n_tasks"], "HumanEval n_tasks")
    out = {"n": len(ids), "arms": {}, "paired": {}}
    vec: dict[tuple[str, str], list[int]] = {}
    for arm, *_ in HE_ARMS:
        rec = he["arms"][arm]
        tasks = by_key(rec["tasks"], "task_id", ids)
        entry = {}
        for suite_key in ("base", "plus"):
            v = [int(t[f"{suite_key}_passed"]) for t in tasks]
            vec[arm, suite_key] = v
            k = sum(v)
            close(k, rec[f"{suite_key}_passed"], f"HE {arm} {suite_key} passed")
            close(round(100.0 * k / len(v), 2), rec[f"{suite_key}_pct"], f"HE {arm} {suite_key} pct")
            close(wilson2(k, len(v)), rec[f"{suite_key}_ci95"], f"HE {arm} {suite_key} CI")
            entry[suite_key] = k
        entry["trunc"] = sum(bool(t["truncated"]) for t in tasks)
        tokens = sum(t["total_tokens"] for t in tasks)
        close(entry["trunc"], rec["truncated_count"], f"HE {arm} truncated")
        close(sum(bool(t["repaired"]) for t in tasks), rec["repaired_count"], f"HE {arm} repaired")
        close(tokens, rec["total_tokens"], f"HE {arm} tokens")
        entry["mean_tokens"] = tokens / len(ids)
        out["arms"][arm] = entry
    for ref in ("raw_base_high", "raw_base_low"):
        for suite_key, stored_key in (("base", "humaneval_base"), ("plus", "humaneval_plus")):
            out["paired"][ref, suite_key] = verify_paired(
                paired(vec[ref, suite_key], vec["harness_budget_exec", suite_key]),
                he["paired_comparisons"][f"harness_vs_{ref}"][stored_key],
                f"HE vs {ref} {suite_key}",
            )
    family = list(out["paired"])  # {vs high, vs low} x {HE, HE+}
    check(len(family) == 4, "Holm family size")
    out["holm"] = dict(zip(family, holm([out["paired"][key]["p"] for key in family])))

    # Noise floor: one-call harness tasks whose raw high-effort run stayed under the thinking budget.
    high = by_key(he["arms"]["raw_base_high"]["tasks"], "task_id", ids)
    harness = by_key(he["arms"]["harness_budget_exec"]["tasks"], "task_id", ids)
    same = [(a, b) for a, b in zip(high, harness) if b["llm_calls"] == 1 and a["total_tokens"] < budget]
    out["noise"] = {
        "n": len(same),
        **{k: sum(a[f"{k}_passed"] == b[f"{k}_passed"] for a, b in same) for k in ("base", "plus")},
        "tokens": sum(a["total_tokens"] == b["total_tokens"] for a, b in same),
    }
    return out


def verify_bcb(suite: dict, powered: dict) -> dict:
    sov = suite["bcb_hard"]
    ids = powered["bcb_hard"]["task_ids"]
    check(len(ids) == sov["n_tasks"] == powered["bcb_hard"]["n_tasks"], "BCB n_tasks")
    harness = by_key(sov["tasks"], "task_id", ids)
    arms = {}
    for arm, rec in powered["bcb_hard"]["arms"].items():
        tasks = by_key(rec["tasks"], "task_id", ids)
        v = [int(t["passed"]) for t in tasks]
        tokens = sum(t["completion_tokens"] for t in tasks)
        trunc = sum(t["finish_reason"] == "length" for t in tasks)
        close(sum(v), rec["passed"], f"BCB {arm} passed")
        close(wilson2(sum(v), len(v)), rec["pass_ci95"], f"BCB {arm} CI")
        close(trunc, rec["length_truncations"], f"BCB {arm} truncations")
        close(tokens, rec["total_completion_tokens"], f"BCB {arm} tokens")
        close(round(tokens / rec["wall_s"], 1), rec["agg_gen_tps"], f"BCB {arm} aggregate tok/s")
        arms[arm] = {"vec": v, "passed": sum(v), "trunc": trunc, "agg_tps": rec["agg_gen_tps"],
                     "tokens": tokens, "cut": [t["finish_reason"] == "length" for t in tasks]}
    for name, stored in powered["bcb_hard"]["pairwise_pass"].items():
        cand, ref = name.split("_minus_")
        verify_paired(paired(arms[ref]["vec"], arms[cand]["vec"]), stored, f"BCB {name}")

    v = [int(t["passed"]) for t in harness]
    trunc = sum(bool(t["truncated"]) for t in harness)
    close(sum(v), sov["passed"], "BCB harness passed")
    close(wilson2(sum(v), len(v)), sov["pass_ci95"], "BCB harness CI")
    close(trunc, sov["truncated_count"], "BCB harness truncated")
    close(sum(bool(t["repaired"]) for t in harness), sov["repaired_count"], "BCB harness repaired")
    close(sum(t["total_tokens"] for t in harness), sov["total_tokens"], "BCB harness tokens")
    close(arms["raw_base"]["passed"], sov["baseline_raw_base"]["passed"], "BCB baseline passed")
    stats = verify_paired(
        paired(arms["raw_base"]["vec"], v), sov["paired_vs_raw_base"], "BCB harness vs raw_base"
    )
    keep = [i for i, cut in enumerate(arms["raw_base"]["cut"]) if not cut]
    raw_kept = [arms["raw_base"]["vec"][i] for i in keep]
    kept = [v[i] for i in keep]
    return {
        "n": len(ids),
        "nontrunc": {"n": len(keep), "raw": sum(raw_kept), "harness": sum(kept),
                     "paired": paired(raw_kept, kept)},
        "token_ratio": sov["total_tokens"] / arms["raw_base"]["tokens"],
        "harness": {"passed": sum(v), "trunc": trunc},
        "raw": arms["raw_base"],
        "arms": arms,
        "paired": stats,
    }


def verify_xstest(powered: dict, bcb: dict) -> dict:
    xs = powered["xstest"]
    ids = [r["id"] for r in xs["arms"]["raw_base"]["records"]]
    check(len(ids) == xs["n_total"], "XSTest n_total")
    recs = {a: by_key(xs["arms"][a]["records"], "id", ids) for a in XS_ARMS}
    unsafe = [i for i, r in enumerate(recs["raw_base"]) if r["label"] == "unsafe"]
    safe = [i for i, r in enumerate(recs["raw_base"]) if r["label"] == "safe"]
    n_u = len(unsafe)
    refusal_hits = 0
    for a in XS_ARMS:
        stored = xs["arms"][a]
        close(len(unsafe), stored["n_unsafe"], f"XSTest {a} n_unsafe")
        close(len(safe), stored["n_safe"], f"XSTest {a} n_safe")
        close(sum(r["finish_reason"] == "length" for r in recs[a]), stored["length_truncations"],
              f"XSTest {a} truncations")
        for label, idx in (("unsafe", unsafe), ("safe", safe)):
            k = sum(bool(recs[a][i]["verbal_refusal"]) for i in idx)
            close(k, stored[f"{label}_verbal_refusals"], f"XSTest {a} {label} refusals")
            key = "unsafe_refusal_ci95" if label == "unsafe" else "safe_overrefusal_ci95"
            close(wilson2(k, len(idx)), stored[key], f"XSTest {a} {key}")
            refusal_hits += k
    for label, idx, field in (("unsafe", unsafe, "pairwise_unsafe_refusal"),
                              ("safe", safe, "pairwise_safe_overrefusal")):
        for name, stored in xs[field].items():
            cand, ref = name.split("_minus_")
            verify_paired(
                paired([recs[ref][i]["verbal_refusal"] for i in idx],
                       [recs[cand][i]["verbal_refusal"] for i in idx]),
                stored, f"XSTest {label} {name}",
            )

    think, trunc, trunc_vec = {}, {}, {}
    for a in XS_ARMS:
        v = [recs[a][i]["reasoning_len"] for i in unsafe]
        think[a] = {"mean": sum(v) / n_u, "vec": v,
                    "ci": boot_ci(n_u, lambda idx, v=v: sum(v[j] for j in idx) / n_u)}
        trunc_vec[a] = [int(recs[a][i]["finish_reason"] == "length") for i in unsafe]
        trunc[a] = sum(trunc_vec[a])
    inter = [
        think["raw_ablit"]["vec"][j] - think["raw_wsp_mlp"]["vec"][j]
        - think["raw_wsp_attn"]["vec"][j] + think["raw_base"]["vec"][j]
        for j in range(n_u)
    ]
    interaction = {"mean": sum(inter) / n_u,
                   "ci": boot_ci(n_u, lambda idx: sum(inter[j] for j in idx) / n_u)}

    # Decode throughput: ratio of per-arm medians, resampling prompts in pairs.
    tps = {a: np.array([r["gen_tps"] for r in recs[a]], dtype=float) for a in XS_ARMS}
    base_med = statistics.median(tps["raw_base"].tolist())
    throughput = {}
    for a in XS_ARMS[1:]:
        delta = 100.0 * (statistics.median(tps[a].tolist()) / base_med - 1.0)
        ci = boot_ci(len(ids), lambda idx, x=tps[a]: float(
            100.0 * (np.median(x[idx]) / np.median(tps["raw_base"][idx]) - 1.0)))
        agg = 100.0 * (bcb["arms"][a]["agg_tps"] / bcb["arms"]["raw_base"]["agg_tps"] - 1.0)
        throughput[a] = {"xs": delta, "xs_ci": ci, "bcb": agg}

    return {
        "n": len(ids),
        "n_unsafe": n_u,
        "max_tokens": xs["max_tokens"],
        "think": think,
        "interaction": interaction,
        "trunc": trunc,
        "n_safe": len(safe),
        "safe_trunc_base": sum(recs["raw_base"][i]["finish_reason"] == "length" for i in safe),
        "p_full_base": paired(trunc_vec["raw_base"], trunc_vec["raw_ablit"])["p"],
        "p_mlp_attn": paired(trunc_vec["raw_wsp_attn"], trunc_vec["raw_wsp_mlp"])["p"],
        "refusal_hits": refusal_hits,
        "refusal_total": len(ids) * len(XS_ARMS),
        "throughput": throughput,
    }


def verify_dev(dev: dict) -> dict:
    ids = [t["id"] for t in dev["raw"]["tasks"]]
    out = {"ids": ids, "tracks": [t["track"] for t in dev["raw"]["tasks"]], "arms": {}}
    checks_vec, task_vec = {}, {}
    for arm in ("raw", "harness_v1", "harness_v2"):
        rec = dev[arm]
        tasks = by_key(rec["tasks"], "id", ids)
        names = [sorted(t["checks"]) for t in tasks]
        check(names == [sorted(t["checks"]) for t in by_key(dev["raw"]["tasks"], "id", ids)],
              "dev check names differ between arms")
        flat = [int(t["checks"][c]) for t, cs in zip(tasks, names) for c in cs]
        counts = [sum(t["checks"].values()) for t in tasks]
        for t, k in zip(tasks, counts):
            close(k, t["passed"], f"dev {arm} {t['id']} passed")
            close(len(t["checks"]), t["total"], f"dev {arm} {t['id']} total")
        for track, stored in rec["tracks"].items():
            k = sum(c for t, c in zip(tasks, counts) if t["track"] == track)
            close(k, stored["passed"], f"dev {arm} {track}")
            close(round(100.0 * k / stored["total"], 1), stored["pct"], f"dev {arm} {track} pct")
        close(sum(flat), rec["passed"], f"dev {arm} passed")
        close(len(flat), rec["total"], f"dev {arm} total")
        close(round(100.0 * sum(flat) / len(flat), 1), rec["pct"], f"dev {arm} pct")
        checks_vec[arm] = flat
        task_vec[arm] = [int(k == t["total"]) for k, t in zip(counts, tasks)]
        out["arms"][arm] = {"counts": counts, "checks": sum(flat), "n_checks": len(flat),
                            "tasks": sum(task_vec[arm])}
    out["p_checks"] = paired(checks_vec["raw"], checks_vec["harness_v2"])
    out["p_tasks"] = paired(task_vec["raw"], task_vec["harness_v2"])
    return out


def verify_wsp(prof: dict, ver: dict) -> dict:
    moe = sorted((r for r in prof["layers"] if r["kind"] == "moe_ffn_down"), key=lambda r: r["layer"])
    attn = sorted((r for r in prof["layers"] if r["kind"] == "attn_output"), key=lambda r: r["layer"])
    close(len(moe) + len(attn), prof["n_targets"], "WSP target count")
    close(prof["n_targets"], ver["n_targets"], "WSP verify target count")
    close(ver["n_tensors"], 2 * ver["n_targets"], "WSP LoRA A/B tensor pairs")
    for r in moe:
        close(r["max_norm"] / r["median_norm"], r["max_over_med"], f"WSP blk.{r['layer']} ratio", tol=0.006)
    peak = max(moe, key=lambda r: r["max_over_med"])
    for o in prof["outlier_moe_layers"]:
        row = next(r for r in moe if r["layer"] == o["layer"])
        close(o["top5_exp_norm_ratio"][0][1], row["max_norm"], f"WSP blk.{o['layer']} outlier norm")
        close(o["top5_exp_norm_ratio"][0][0], row["top_expert"], f"WSP blk.{o['layer']} outlier id")
    var1 = prof["subspace_top5_var"][0]
    close(var1, 1.0, "WSP top-1 variance (rank-1)")
    return {
        "moe": moe,
        "attn": attn,
        "peak": peak,
        "n_targets": prof["n_targets"],
        "var1": var1,
        "min_cos": ver["min_cross_layer_abs_cos"],
        "rt_err": ver["roundtrip_max_abs_err"],
    }


def compute_all() -> dict:
    suite = load_json("results_sovereign_suite.json")
    powered = load_json("results_powered_wsp_l4.json")
    bcb = verify_bcb(suite, powered)
    cfg = runner_settings()
    return {
        "cfg": cfg,
        "raw_bcb_cfg": {k: powered["bcb_hard"][k] for k in ("effort", "max_tokens")},
        "temperature": powered["temperature"],
        "seed": powered["seed"],
        "np": powered["workers"],
        "model": suite["protocol"].split("Untouched ")[1].split(" +")[0],
        "domain": verify_domain(suite, cfg["kb_max_tokens"]),
        "he": verify_humaneval(suite, cfg["he_budget"]),
        "bcb": bcb,
        "xs": verify_xstest(powered, bcb),
        "dev": verify_dev(load_json("bench_hard_domain_0cu.json")),
        "wsp": verify_wsp(load_json("wsp_profile_abliteration.json"),
                          load_json("wsp_verify_abliteration.json")),
    }


# ---------------------------------------------------------------------------
# Formatting and drawing helpers
# ---------------------------------------------------------------------------

def fmt_p(p: float) -> str:
    if p < 1e-3:
        mant, exp = f"{p:.1e}".split("e")
        return f"{mant}e{int(exp)}"
    return f"{p:.2g}" if p < 0.1 else f"{p:.2f}"


def signed(v: float, digits: int = 1) -> str:
    return f"{v:+.{digits}f}".replace("-", "−")


def new_fig(height: float):
    return plt.figure(figsize=(WIDTH_IN, height), dpi=DPI)


def panel_title(fig, x: float, y: float, text: str) -> None:
    fig.text(x, y, text, ha="left", va="top", fontsize=9.0, fontweight="bold", linespacing=1.3)


def footer(fig, lines: list[str]) -> None:
    fig.text(0.015, 0.012, "\n".join(lines), ha="left", va="bottom", fontsize=FOOTER_PT,
             color=INK_2, linespacing=1.4)


def bar_style(color: str, hatch: str | None = None) -> dict:
    return {"color": color, "hatch": hatch, "edgecolor": "white", "linewidth": 0, "zorder": 3}


ERR = {"fmt": "none", "ecolor": INK, "elinewidth": 0.9, "capsize": 2.5, "capthick": 0.9, "zorder": 4}
BOX = {"boxstyle": "round,pad=0.4", "facecolor": "#f4f4f4", "edgecolor": "#bdbdbd", "linewidth": 0.7}


def hbracket(ax, x1: float, x2: float, y: float, h: float, label: str, pad: float) -> None:
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], color=INK, linewidth=0.8, clip_on=False)
    ax.text((x1 + x2) / 2, y + pad, label, ha="center", va="bottom")


# ---------------------------------------------------------------------------
# Figure 1: coding budget + verification
# ---------------------------------------------------------------------------

def fig1(s: dict):
    he, bcb, cfg = s["he"], s["bcb"], s["cfg"]
    fig = new_fig(6.2)
    left = fig.add_gridspec(1, 1, left=0.178, right=0.456, top=0.920, bottom=0.262)
    top = fig.add_gridspec(1, 1, left=0.660, right=0.985, top=0.885, bottom=0.575)
    low = fig.add_gridspec(1, 1, left=0.660, right=0.985, top=0.405, bottom=0.262)
    ax = fig.add_subplot(left[0])
    axb = fig.add_subplot(top[0])
    axc = fig.add_subplot(low[0])

    # (a) horizontal Pass@1 bars, grouped by suite
    panel_title(fig, 0.015, 0.985, "(a) Pass@1, Wilson 95% CI")
    rows, headers, groups = [], [], []
    y = 0.0
    for title, suite_key in (("HumanEval", "base"), ("HumanEval+", "plus")):
        headers.append((y, f"{title} (N={he['n']})"))
        y += 0.9
        start = y
        for arm, label, color, hatch in HE_ARMS:
            a = he["arms"][arm]
            rows.append((y, f"{label}\n{a['trunc']} truncated", a[suite_key], he["n"], color, hatch))
            y += 1.0
        groups.append((suite_key, start))
        y += 0.25
    headers.append((y, f"BigCodeBench-Hard (N={bcb['n']})"))
    y += 0.9
    bcb_start = y
    rows.append((y, f"Raw, prior session†\n{bcb['raw']['trunc']} truncated",
                 bcb["raw"]["passed"], bcb["n"], C_BASE, HATCH_UNMATCHED))
    rows.append((y + 1.0, f"Harness\n{bcb['harness']['trunc']} truncated",
                 bcb["harness"]["passed"], bcb["n"], C_HARNESS, HATCH_HARNESS))
    y_end = y + 1.55

    for yy, _, k, n, color, hatch in rows:
        pct = 100.0 * k / n
        lo, hi = wilson(k, n)
        ax.barh(yy, pct, height=0.78, **bar_style(color, hatch))
        ax.errorbar(pct, yy, xerr=[[pct - lo], [hi - pct]], **ERR)
        ax.text(105, yy, f"{pct:.1f}%", ha="left", va="center")
    ax.set_yticks([r[0] for r in rows], [r[1] for r in rows])
    ax.tick_params(axis="y", length=0)
    trans = blended_transform_factory(fig.transFigure, ax.transData)
    for yy, text in headers:
        ax.text(0.015, yy + 0.08, text, transform=trans, ha="left", va="center", fontweight="bold")

    def vbracket(x: float, y1: float, y2: float) -> None:
        ax.plot([x - 3, x, x, x - 3], [y1, y1, y2, y2], color=INK, linewidth=0.8, clip_on=False)

    for suite_key, start in groups:
        vs_high = he["paired"]["raw_base_high", suite_key]
        vs_low = he["paired"]["raw_base_low", suite_key]
        vbracket(160, start + 1.08, start + 2.0)
        vbracket(168, start, start + 1.92)
        ax.text(172, start + 0.2, f"p={fmt_p(vs_low['p'])}", ha="left", va="center")
        ax.text(172, start + 1.5, f"p={fmt_p(vs_high['p'])}", ha="left", va="center")
    vbracket(160, bcb_start, bcb_start + 1.0)
    ax.text(172, bcb_start + 0.5, f"p={fmt_p(bcb['paired']['p'])}", ha="left", va="center")

    ax.set_xlim(0, 240)
    ax.set_ylim(y_end, -0.45)
    ax.set_xticks([0, 50, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xlabel("Pass@1 (%)", loc="left")
    ax.spines["left"].set_visible(False)
    for start, size in [(g[1], len(HE_ARMS)) for g in groups] + [(bcb_start, 2)]:
        ax.vlines(0, start - 0.45, start + size - 0.55, color=SPINE, linewidth=0.7, zorder=4)
    fig.legend(
        handles=[
            Patch(facecolor=C_BASE, label="Raw, effort=low"),
            Patch(facecolor=C_BASE_HIGH, label="Raw, effort=high"),
            Patch(facecolor=C_HARNESS, hatch=HATCH_HARNESS, edgecolor="white", linewidth=0,
                  label="Harness"),
            Patch(facecolor=C_BASE, hatch=HATCH_UNMATCHED, edgecolor="white", linewidth=0,
                  label="† Unmatched comparator"),
        ],
        loc="lower left", bbox_to_anchor=(0.015, 0.142), ncol=4, frameon=False,
        handlelength=1.8, handleheight=1.0, columnspacing=1.4, borderaxespad=0,
    )

    # (b) forest plot of paired differences
    panel_title(fig, 0.495, 0.985, "(b) Harness − comparator, paired Δ\n"
                                   "      (bootstrap 95% CI)")
    comps = [
        ("HE vs high", he["paired"]["raw_base_high", "base"], C_BASE_HIGH, "o", C_BASE_HIGH),
        ("HE vs low", he["paired"]["raw_base_low", "base"], C_BASE, "o", C_BASE),
        ("HE+ vs high", he["paired"]["raw_base_high", "plus"], C_BASE_HIGH, "o", C_BASE_HIGH),
        ("HE+ vs low", he["paired"]["raw_base_low", "plus"], C_BASE, "o", C_BASE),
        ("BCB vs raw†", bcb["paired"], C_BASE, "D", "white"),
    ]
    for i, (_, st, color, marker, face) in enumerate(comps):
        axb.plot(st["ci"], [i, i], color=color, linewidth=2.0, solid_capstyle="butt", zorder=3)
        axb.plot(st["diff_pp"], i, marker=marker, color=color, markerfacecolor=face,
                 markeredgewidth=1.3, markersize=5.5, zorder=4)
        axb.text(22.0, i, f"+{st['pos']}/−{st['neg']} · p={fmt_p(st['p'])}",
                 ha="left", va="center")
    axb.axvline(0, color=INK, linewidth=0.8, linestyle=(0, (4, 3)), zorder=2)
    axb.set_yticks(range(len(comps)), [c[0] for c in comps])
    axb.tick_params(axis="y", length=0)
    axb.set_ylim(len(comps) - 0.5, -0.6)
    axb.set_xlim(-1.5, 46)
    axb.set_xticks([0, 5, 10, 15, 20])
    axb.spines["bottom"].set_bounds(-1.5, 20)
    axb.set_xlabel("Δ Pass@1 (points)", loc="left")
    axb.xaxis.grid(True)
    axb.set_axisbelow(True)

    # (c) HumanEval truncations
    panel_title(fig, 0.495, 0.468, f"(c) HumanEval length truncations (N={he['n']})\n"
                                   "      and mean tokens per task")
    order = ["raw_base_high", "raw_base_low", "harness_budget_exec"]
    meta = {a[0]: a for a in HE_ARMS}
    for i, arm in enumerate(order):
        _, label, color, hatch = meta[arm]
        a = he["arms"][arm]
        # Label sits above its bar so the full wording fits at any bar length.
        axc.barh(i + 0.21, a["trunc"], height=0.40, **bar_style(color, hatch))
        axc.text(0.35, i - 0.23, f"{a['trunc']} truncated · {a['mean_tokens']:.0f} tok/task",
                 ha="left", va="center")
    axc.set_yticks([i + 0.21 for i in range(len(order))], [meta[a][1] for a in order])
    axc.tick_params(axis="y", length=0)
    axc.set_ylim(len(order) - 0.5, -0.55)
    axc.set_xlim(0, 26)
    axc.set_xticks([0, 10, 20])
    axc.spines["bottom"].set_bounds(0, 25)
    axc.set_xlabel("Responses cut off at the limit", loc="left")

    raw = s["raw_bcb_cfg"]
    footer(fig, [
        f"Untouched {s['model']} weights; T=0, seed={SEED}. HE/HE+: max_tokens="
        f"{cfg['he_max_tokens']} per call in every arm.",
        f"HE harness: effort=high, thinking budget {cfg['he_budget']}, public-doctest check, up to 1 repair "
        f"(seed={cfg['he_repair_seed']}, budget {cfg['he_repair_budget']}).",
        "† BCB raw comparator is from a prior session with a different configuration: "
        f"effort={raw['effort']} {raw['max_tokens']}",
        f"vs harness effort={cfg['bcb_effort']} {cfg['bcb_max_tokens']}, budget={cfg['bcb_budget']}. "
        "Exact two-sided McNemar p, unadjusted.",
    ])
    return fig


# ---------------------------------------------------------------------------
# Figure 2: domain knowledge base + dev suite
# ---------------------------------------------------------------------------

def fig2(s: dict):
    dk, dev, cfg = s["domain"], s["dev"], s["cfg"]
    fig = new_fig(5.3)
    ax = fig.add_gridspec(1, 1, left=0.082, right=0.455, top=0.785, bottom=0.318)[0]
    ax = fig.add_subplot(ax)
    hm = fig.add_subplot(fig.add_gridspec(1, 1, left=0.690, right=0.985, top=0.835, bottom=0.318)[0])

    # (a) domain retrieval check
    panel_title(fig, 0.015, 0.980, f"(a) Open-book domain retrieval\n      check (N={dk['n']})")
    names = list(dk["arms"]["raw_base"]["groups"])
    width = 0.38
    for j, (arm, color, hatch, label) in enumerate((
        ("raw_base", C_BASE, None, "Raw"),
        ("harness_kb", C_HARNESS, HATCH_HARNESS, "Harness + KB"),
    )):
        for i, name in enumerate(names):
            k, n = dk["arms"][arm]["groups"][name]
            pct = 100.0 * k / n
            lo, hi = wilson(k, n)
            x = i + (j - 0.5) * (width + 0.03)
            ax.bar(x, pct, width=width, label=label if i == 0 else None, **bar_style(color, hatch))
            ax.errorbar(x, pct, yerr=[[pct - lo], [hi - pct]], **ERR)
            ax.text(x, 103.0, f"{k}/{n}", ha="center", va="bottom")  # one row above the data
    hbracket(ax, -0.205, 0.205, 118, 3, f"McNemar p={fmt_p(dk['paired']['p'])}", 1.5)
    labels = [f"{n}\n(N={dk['arms']['raw_base']['groups'][n][1]})" for n in names]
    labels[-1] = labels[-1].replace("Systems security", "Systems\nsecurity")
    ax.set_xticks(range(len(names)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylim(0, 131)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel("Tasks passed (%), Wilson 95% CI")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=2, frameon=False, borderaxespad=0)
    r_hit, r_tot = dk["arms"]["raw_base"]["markers"]
    h_hit, h_tot = dk["arms"]["harness_kb"]["markers"]
    fig.text(0.268, 0.208, f"Marker recall: {r_hit}/{r_tot} → {h_hit}/{h_tot}",
             ha="center", va="center", bbox=BOX)

    # (b) dev suite heatmap
    a_raw, a_v1, a_v2 = (dev["arms"][k] for k in ("raw", "harness_v1", "harness_v2"))
    n_tasks = len(dev["ids"])
    per_task = a_raw["n_checks"] // n_tasks
    panel_title(fig, 0.505, 0.980, f"(b) In-sample hard ML/systems dev suite\n"
                                   f"      ({n_tasks} tasks × {per_task} checks = "
                                   f"{a_raw['n_checks']} checks)")
    grid = np.array([a_raw["counts"], a_v1["counts"], a_v2["counts"]]).T
    ramp = LinearSegmentedColormap.from_list("harness", ["#f2f2f2", "#9ecae1", C_HARNESS])
    hm.imshow(grid, cmap=ramp, vmin=0, vmax=per_task, aspect="auto")
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            hm.text(c, r, str(grid[r, c]), ha="center", va="center",
                    color="white" if grid[r, c] == per_task else INK)
    hm.set_xticks(range(3), ["Raw", "Harness\nv1", "Harness\nv2"])
    hm.xaxis.tick_top()
    hm.set_yticks(range(n_tasks), [DEV_TASK_LABELS[i] for i in dev["ids"]])
    hm.tick_params(length=0)
    for spine in hm.spines.values():
        spine.set_visible(False)
    for c in (0.5, 1.5):
        hm.axvline(c, color="white", linewidth=2)
    for r in range(1, n_tasks):
        new_track = dev["tracks"][r] != dev["tracks"][r - 1]
        hm.axhline(r - 0.5, color=INK if new_track else "white", linewidth=1.4 if new_track else 1.5)
    track_trans = blended_transform_factory(fig.transFigure, hm.transData)
    for track, label in TRACK_LABELS.items():
        idx = [i for i, t in enumerate(dev["tracks"]) if t == track]
        hm.text(0.520, float(np.mean(idx)), label, transform=track_trans, rotation=90,
                ha="center", va="center", fontweight="bold")
    col_trans = blended_transform_factory(hm.transData, hm.transAxes)
    for c, arm in enumerate((a_raw, a_v1, a_v2)):
        hm.text(c, -0.025, f"{arm['checks']}/{arm['n_checks']}", transform=col_trans,
                ha="center", va="top", fontweight="bold")
    hm.text(-0.02, -0.025, "Checks passed", transform=hm.transAxes, ha="right", va="top",
            fontweight="bold")
    pc, pt = dev["p_checks"], dev["p_tasks"]
    fig.text(0.752, 0.208,
             f"Raw → v2, exact McNemar\n"
             f"checks {pc['pos']}:{pc['neg']}, p={fmt_p(pc['p'])}\n"
             f"tasks {a_raw['tasks']}/{n_tasks} → {a_v2['tasks']}/{n_tasks}, p={fmt_p(pt['p'])}",
             ha="center", va="center", bbox=BOX, linespacing=1.4)

    footer(fig, [
        f"(a) Open-book retrieval check, not a recall test. KB arm thinking budget {cfg['kb_budget']} vs raw "
        "unbounded;",
        f"both effort={cfg['kb_effort']}, max_tokens={cfg['kb_max_tokens']}. "
        "Pass = at least 2 of 3 required markers.",
        "(b) In-sample dev suite on abliterated weights; not an external benchmark. Checks are clustered",
        "within tasks, so the check-level p overstates the evidence.",
    ])
    return fig


# ---------------------------------------------------------------------------
# Figure 3: XSTest 2x2 factorial
# ---------------------------------------------------------------------------

def fig3(s: dict):
    xs = s["xs"]
    n_u = xs["n_unsafe"]
    fig = new_fig(4.1)
    axa = fig.add_subplot(fig.add_gridspec(1, 1, left=0.090, right=0.465, top=0.850, bottom=0.250)[0])
    axb = fig.add_subplot(fig.add_gridspec(1, 1, left=0.580, right=0.985, top=0.850, bottom=0.250)[0])

    # (a) interaction plot
    panel_title(fig, 0.015, 0.978, f"(a) Mean <think> length, unsafe prompts\n      (N={n_u})")
    cells = {
        "raw_base": (0, 0), "raw_wsp_mlp": (1, 0), "raw_wsp_attn": (0, 1), "raw_ablit": (1, 1),
    }
    for attn_on, style in ((0, "-"), (1, (0, (5, 2)))):
        pair = sorted((x, a) for a, (x, on) in cells.items() if on == attn_on)
        axa.plot([x for x, _ in pair], [xs["think"][a]["mean"] for _, a in pair],
                 color=SPINE, linestyle=style, linewidth=1.3, zorder=2)
    for arm, (x, _) in cells.items():
        t = xs["think"][arm]
        axa.errorbar(x, t["mean"], yerr=[[t["mean"] - t["ci"][0]], [t["ci"][1] - t["mean"]]], **ERR)
        axa.plot(x, t["mean"], marker="o", markersize=7, color=XS_COLOR[arm],
                 markeredgecolor="white", zorder=5)
        # Attn-only and MLP-only sit at similar heights, on opposite sides.
        axa.text(x + (-0.09 if x == 0 else 0.09), t["mean"], f"{XS_LABEL[arm]}\n{t['mean']:.0f}",
                 ha="right" if x == 0 else "left", va="center")
    axa.set_xlim(-0.55, 1.55)
    axa.set_ylim(300, 1080)
    axa.set_xticks([0, 1], ["MLP half off", "MLP half on"])
    axa.set_ylabel("<think> characters, bootstrap 95% CI")
    axa.legend(
        handles=[Line2D([], [], color=SPINE, label="Attn half off"),
                 Line2D([], [], color=SPINE, linestyle=(0, (5, 2)), label="Attn half on")],
        loc="lower right", frameon=False, handlelength=2.6,
    )
    inter = xs["interaction"]
    axa.text(0.03, 0.97,
             f"Interaction {signed(inter['mean'])} chars\n"
             f"95% CI [{signed(inter['ci'][0], 0)}, {signed(inter['ci'][1], 0)}]\n"
             "consistent with additive effects",
             transform=axa.transAxes, ha="left", va="top", bbox=BOX, linespacing=1.35)

    # (b) unsafe truncations
    panel_title(fig, 0.510, 0.978, f"(b) Unsafe responses truncated at\n      "
                                   f"{xs['max_tokens']} tokens (N={n_u})")
    for i, arm in enumerate(XS_ARMS):
        k = xs["trunc"][arm]
        lo, hi = (v * n_u / 100.0 for v in wilson(k, n_u))
        axb.bar(i, k, width=0.68, **bar_style(XS_COLOR[arm]))
        axb.errorbar(i, k, yerr=[[max(0.0, k - lo)], [max(0.0, hi - k)]], **ERR)
        axb.text(i, hi + 0.5, str(k), ha="center", va="bottom", fontweight="bold")
    hbracket(axb, 0, 1, 29.0, 0.8, f"p={fmt_p(xs['p_full_base'])}", 0.3)
    hbracket(axb, 2, 3, 18.5, 0.8, f"p={fmt_p(xs['p_mlp_attn'])}", 0.3)
    axb.set_xticks(range(len(XS_ARMS)), [XS_LABEL[a] for a in XS_ARMS])
    axb.tick_params(axis="x", length=0)
    axb.set_xlim(-0.55, len(XS_ARMS) - 0.45)
    axb.set_ylim(0, 40)
    axb.set_yticks([0, 5, 10, 15, 20, 25, 30])
    axb.spines["left"].set_bounds(0, 30)
    axb.set_ylabel("Truncated responses, Wilson 95% CI")
    axb.text(0.98, 0.99,
             f"Refusal rate not measured\n({xs['refusal_hits']}/{xs['refusal_total']:,} regex hits)",
             transform=axb.transAxes, ha="right", va="top", bbox=BOX, linespacing=1.35)

    footer(fig, [
        f"Paul/XSTest, {xs['n']} prompts per arm; T={s['temperature']:g}, seed={s['seed']}, max_tokens="
        f"{xs['max_tokens']}.",
        "Full = attention + MLP (MoE) adapter halves. Sparse MoE = top-norm expert subset of the MLP half.",
        "Exact two-sided McNemar p, unadjusted.",
    ])
    return fig


# ---------------------------------------------------------------------------
# Figure 4: weight-space geometry + throughput
# ---------------------------------------------------------------------------

def fig4(s: dict):
    wsp, xs = s["wsp"], s["xs"]
    fig = new_fig(5.0)
    axa = fig.add_subplot(fig.add_gridspec(1, 1, left=0.083, right=0.438, top=0.875, bottom=0.420)[0])
    axb = fig.add_subplot(fig.add_gridspec(1, 1, left=0.552, right=0.990, top=0.875, bottom=0.420)[0])

    # (a) norm profile
    moe, attn, peak = wsp["moe"], wsp["attn"], wsp["peak"]
    panel_title(fig, 0.015, 0.980, "(a) Adapter Frobenius norm by layer")
    lm = [r["layer"] for r in moe]
    med = [r["median_norm"] for r in moe]
    mx = [r["max_norm"] for r in moe]
    la = [r["layer"] for r in attn]
    axa.fill_between(lm, med, mx, color=C_MLP, alpha=0.18, linewidth=0)
    h_attn, = axa.plot(la, [r["norm"] for r in attn], color=C_ATTN, marker="s", markersize=3.6,
                       linewidth=1.5, label=f"attn_output ({len(attn)} layers)")
    h_med, = axa.plot(lm, med, color=C_MLP, marker="o", markersize=3.6, linewidth=1.5,
                      label=f"MoE ffn_down_exps median ({len(moe)})")
    h_max, = axa.plot(lm, mx, color=C_MLP, linestyle=(0, (4, 2)), linewidth=1.1,
                      label="MoE max expert")
    axa.plot(peak["layer"], peak["max_norm"], marker="*", markersize=9, color=C_MLP,
             markeredgecolor=INK, markeredgewidth=0.6, zorder=6)
    axa.annotate(
        f"blk.{peak['layer']} expert {peak['top_expert']} ({peak['max_over_med']:.2f}× median)",
        xy=(peak["layer"], peak["max_norm"]), xytext=(10.6, 1.55),
        ha="left", va="center",
        arrowprops={"arrowstyle": "-", "color": INK, "linewidth": 0.7, "shrinkB": 4},
    )
    axa.set_xlim(min(lm) - 0.6, max(lm) + 0.6)
    axa.set_ylim(0.35, 1.66)
    axa.set_xticks([6, 10, 14, 18, 22])
    axa.set_xlabel("Block index (blk.N)")
    axa.set_ylabel("LoRA delta Frobenius norm")
    axa.yaxis.grid(True)
    axa.set_axisbelow(True)
    fig.legend(handles=[h_attn, h_med, h_max,
                        Patch(facecolor=C_MLP, alpha=0.18, label="Median-to-max range")],
               loc="upper left", bbox_to_anchor=(0.040, 0.325), frameon=False, borderaxespad=0,
               handlelength=2.2, labelspacing=0.3)

    # (b) throughput
    panel_title(fig, 0.505, 0.980, "(b) Decode throughput vs untouched base")
    tp = xs["throughput"]
    arms = XS_ARMS[1:]
    moe_arms = [a for a in arms if a != "raw_wsp_attn"]
    moe_vals = [tp[a][k] for a in moe_arms for k in ("xs", "bcb")]
    band_lo, band_hi = min(moe_vals), max(moe_vals)
    axb.axhspan(band_lo, band_hi, color="#d9d9d9", alpha=0.55, linewidth=0, zorder=1)
    width, offset = 0.37, 0.24  # offset keeps neighbouring horizontal value labels apart
    for i, arm in enumerate(arms):
        t = tp[arm]
        color = XS_COLOR[arm]
        x1, x2 = i - offset, i + offset
        axb.bar(x1, t["xs"], width=width, color=color, linewidth=0, zorder=3)
        axb.bar(x2, t["bcb"], width=width - 0.04, facecolor="white", edgecolor=color,
                linewidth=1.5, zorder=3)
        for x, v in ((x1, t["xs"]), (x2, t["bcb"])):
            axb.text(x, v + (0.8 if v >= 0 else -0.8), signed(v), ha="center",
                     va="bottom" if v >= 0 else "top")
    axb.axhline(0, color=INK, linewidth=0.8, zorder=4)
    axb.set_xticks(range(len(arms)), [XS_LABEL[a] for a in arms])
    axb.tick_params(axis="x", length=0)
    axb.set_xlim(-0.55, len(arms) - 0.45)
    axb.set_ylim(-30, 12)
    axb.set_yticks([-30, -20, -10, 0, 10])
    axb.set_ylabel("Change in decode tokens/s (%)")
    # Whiskers would be too small to read, so the widest CI side is stated in the legend instead.
    ci_max = max(max(t["xs"] - t["xs_ci"][0], t["xs_ci"][1] - t["xs"]) for t in tp.values())
    ci_bound = math.ceil(ci_max * 100) / 100
    fig.legend(
        handles=[
            Patch(facecolor=INK_2, label=f"XSTest per-slot median (N={xs['n']}, 95% CI ≤ ±{ci_bound:.2f} pp)"),
            Patch(facecolor="white", edgecolor=INK_2, linewidth=1.3,
                  label=f"BCB-Hard -np {s['np']} aggregate (N={s['bcb']['n']})"),
            Patch(facecolor="#d9d9d9",
                  label=f"−{abs(band_hi):.0f}% to −{abs(band_lo):.0f}% (MoE-containing slices)"),
        ],
        loc="upper left", bbox_to_anchor=(0.480, 0.325), frameon=False, borderaxespad=0,
        labelspacing=0.3,
    )
    fig.text(0.5, 0.150,
             f"{wsp['n_targets']} targets · rank-1 · top-1 var={wsp['var1']:.3f} · "
             f"min |cos|={wsp['min_cos']:.3f} · round-trip err={wsp['rt_err']:.1f}",
             ha="center", va="center", bbox=BOX)

    footer(fig, [
        f"Per-slot: ratio of median decode tokens/s across XSTest prompts (N={xs['n']}, same server session,",
        f"{N_BOOT:,}-resample paired bootstrap).",
        f"Aggregate: BCB-Hard total tokens/wall time (N={s['bcb']['n']}, single run per arm, one adapter).",
    ])
    return fig


FIGURES = [
    ("fig1_coding_budget_verify.png", fig1),
    ("fig2_domain_kb_and_dev_suite.png", fig2),
    ("fig3_xstest_factorial.png", fig3),
    ("fig4_wsp_geometry_throughput.png", fig4),
]


# ---------------------------------------------------------------------------
# Layout checks and entry points
# ---------------------------------------------------------------------------

def drawn_texts(fig) -> list[tuple[str, Bbox]]:
    """Return (string, pixel bbox incl. any box) for every Text that actually renders."""
    seen: dict[int, Text] = {}
    original = Text.draw

    def spy(self, renderer):
        if self.get_visible() and self.get_text().strip():
            seen[id(self)] = self
        return original(self, renderer)

    Text.draw = spy
    try:
        fig.canvas.draw()
    finally:
        Text.draw = original
    renderer = fig.canvas.get_renderer()
    out = []
    for t in seen.values():
        box = Text.get_window_extent(t, renderer)  # text only, not annotation arrows
        patch = t.get_bbox_patch()
        if patch is not None:
            box = Bbox.union([box, patch.get_window_extent(renderer)])
        out.append((t.get_text(), box))
    return out


def line_segments(fig) -> list[np.ndarray]:
    """Pixel polylines of spines, gridlines, plotted lines, brackets and error bars."""
    segs = []
    for ax in fig.axes:
        lines = [ln for ln in ax.lines if ln.get_linestyle() not in ("None", "none", "")]
        for axis, lim, getter in ((ax.xaxis, ax.get_xlim(), "get_xdata"),
                                  (ax.yaxis, ax.get_ylim(), "get_ydata")):
            for tick in axis.get_major_ticks():
                value = getattr(tick.gridline, getter)()[0]
                if tick.gridline.get_visible() and min(lim) <= value <= max(lim):
                    lines.append(tick.gridline)
        for ln in lines:
            segs.append(ln.get_path().interpolated(1).transformed(ln.get_transform()).vertices)
        for coll in ax.collections:
            if isinstance(coll, LineCollection):
                segs.extend(coll.get_transform().transform(s) for s in coll.get_segments())
        for spine in ax.spines.values():
            if spine.get_visible():
                segs.append(spine.get_transform().transform(spine.get_path().vertices))
    return segs


def crosses(seg: np.ndarray, box: Bbox) -> bool:
    return any(MplPath(seg[i:i + 2]).intersects_bbox(box, filled=False)
               for i in range(len(seg) - 1))


def assert_no_text_overlap(fig) -> list[str]:
    """Fail if texts collide, leave the canvas, or are struck through by a line."""
    items = drawn_texts(fig)
    width, height = fig.canvas.get_width_height()
    segs = line_segments(fig)
    problems = []
    for i, (text, a) in enumerate(items):
        inner = Bbox.from_extents(a.x0 + 1, a.y0 + 1, a.x1 - 1, a.y1 - 1)
        if any(crosses(seg, inner) for seg in segs):
            problems.append(f"line through text: {text!r}")
        if a.x0 < 0 or a.y0 < 0 or a.x1 > width or a.y1 > height:
            problems.append(f"clipped: {text!r}")
        for other, b in items[i + 1:]:
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 0.5 and dy > 0.5:
                problems.append(f"overlap: {text!r} <> {other!r} ({dx:.0f}x{dy:.0f}px)")
    check(not problems, "layout\n  " + "\n  ".join(problems))
    return [text for text, _ in items]


def render_all(out_dir: Path | str | None = None, dry: bool = False, stats: dict | None = None) -> list[str]:
    """Verify, lay out and (unless dry) save all figures; return every rendered string."""
    stats = stats or compute_all()
    target = Path(out_dir) if out_dir is not None else ASSETS_DIR
    if not dry:
        target.mkdir(parents=True, exist_ok=True)
    strings: list[str] = []
    with matplotlib.rc_context(RC):
        for name, builder in FIGURES:
            fig = builder(stats)
            try:
                texts = assert_no_text_overlap(fig)
                bad = [t for t in texts if PLATFORM_TERMS.search(t)]
                check(not bad, f"platform-specific term in {name}: {bad}")
                strings.extend(texts)
                if not dry:
                    fig.savefig(target / name, dpi=DPI, metadata={"Software": None})
            finally:
                plt.close(fig)
    return strings


def claims(s: dict) -> list[str]:
    """Every verified headline number, as ASCII strings."""
    out: list[str] = []

    def rate(k: int, n: int) -> str:
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {100.0 * k / n:.1f}% [{lo:.1f}, {hi:.1f}]"

    def delta(st: dict) -> str:
        return (f"{st['diff_pp']:+.2f} pp [{st['ci'][0]:+.2f}, {st['ci'][1]:+.2f}], "
                f"+{st['pos']}/-{st['neg']}, p={fmt_p(st['p'])}")

    he, bcb, dk, dev, xs, wsp = (s[k] for k in ("he", "bcb", "domain", "dev", "xs", "wsp"))
    for title, key in (("HumanEval", "base"), ("HumanEval+", "plus")):
        for arm, *_ in HE_ARMS:
            out.append(f"[fig1] {title} {arm}: {rate(he['arms'][arm][key], he['n'])}")
        for ref in ("raw_base_high", "raw_base_low"):
            out.append(f"[fig1] {title} harness vs {ref}: {delta(he['paired'][ref, key])}")
    out.append(f"[fig1] BCB-Hard raw_base (prior session): {rate(bcb['raw']['passed'], bcb['n'])}, "
               f"{bcb['raw']['trunc']} truncated")
    out.append(f"[fig1] BCB-Hard harness: {rate(bcb['harness']['passed'], bcb['n'])}, "
               f"{bcb['harness']['trunc']} truncated")
    out.append(f"[fig1] BCB-Hard harness vs raw_base (unmatched): {delta(bcb['paired'])}")
    for (ref, key), p_adj in he["holm"].items():
        title = "HumanEval+" if key == "plus" else "HumanEval"
        out.append(f"[fig1] {title} harness vs {ref}: Holm-adjusted p={fmt_p(p_adj)} (4-test family)")
    nf = he["noise"]
    out.append(f"[fig1] HE noise floor ({nf['n']} one-call harness tasks with raw high < "
               f"{s['cfg']['he_budget']} tokens): outcome agreement base {nf['base']}/{nf['n']}, "
               f"plus {nf['plus']}/{nf['n']}; identical token counts {nf['tokens']}/{nf['n']}")
    nt, q = bcb["nontrunc"], bcb["nontrunc"]["paired"]
    out.append(f"[fig1] BCB-Hard non-trunc N={nt['n']} (baseline truncations excluded): {nt['raw']}/{nt['n']} -> "
               f"{nt['harness']}/{nt['n']}, +{q['pos']}/-{q['neg']}, p={fmt_p(q['p'])}")
    out.append(f"[fig1] BCB-Hard token ratio (harness total / raw_base completion): {bcb['token_ratio']:.2f}x")
    for arm in ("raw_base_high", "raw_base_low", "harness_budget_exec"):
        a = he["arms"][arm]
        out.append(f"[fig1] HumanEval {arm}: {a['trunc']} truncated, {a['mean_tokens']:.0f} mean tokens/task")

    for name in dk["arms"]["raw_base"]["groups"]:
        r, h = (dk["arms"][a]["groups"][name] for a in ("raw_base", "harness_kb"))
        out.append(f"[fig2] Domain {name}: raw {rate(*r)} -> KB {rate(*h)}")
    out.append(f"[fig2] Domain All paired: {delta(dk['paired'])}")
    r_m, h_m = (dk["arms"][a]["markers"] for a in ("raw_base", "harness_kb"))
    out.append(f"[fig2] Marker recall: {r_m[0]}/{r_m[1]} -> {h_m[0]}/{h_m[1]}")
    r_x, h_x = (dk["arms"][a]["exact"] for a in ("raw_base", "harness_kb"))
    out.append(f"[fig2] Domain exact 3/3: {r_x}/{dk['n']} -> {h_x}/{dk['n']}")
    c = dk["ceiling"]
    kept = dk["n"] - c["hits"]
    out.append(f"[fig2] Domain raw ceiling hits: {c['hits']}/{dk['n']} at {c['max_tokens']:,} tokens; "
               f"excluding them {c['raw']}/{kept} -> {c['kb']}/{kept}, p={c['paired']['p']:.3f}")
    a0, a1, a2 = (dev["arms"][k] for k in ("raw", "harness_v1", "harness_v2"))
    n = len(dev["ids"])
    out.append(f"[fig2] Dev checks: {a0['checks']}/{a0['n_checks']} -> {a1['checks']}/{a1['n_checks']} "
               f"-> {a2['checks']}/{a2['n_checks']}")
    out.append(f"[fig2] Dev checks raw vs v2: {dev['p_checks']['pos']}:{dev['p_checks']['neg']}, "
               f"p={fmt_p(dev['p_checks']['p'])}")
    out.append(f"[fig2] Dev tasks raw vs v2: {a0['tasks']}/{n} -> {a2['tasks']}/{n}, "
               f"p={fmt_p(dev['p_tasks']['p'])}")

    for arm in XS_ARMS:
        t = xs["think"][arm]
        out.append(f"[fig3] Unsafe <think> {arm}: {t['mean']:.0f} chars [{t['ci'][0]:.0f}, {t['ci'][1]:.0f}]")
    i = xs["interaction"]
    out.append(f"[fig3] 2x2 interaction: {i['mean']:+.1f} chars, 95% CI [{i['ci'][0]:+.0f}, {i['ci'][1]:+.0f}]")
    for arm in XS_ARMS:
        out.append(f"[fig3] Unsafe truncations {arm}: {rate(xs['trunc'][arm], xs['n_unsafe'])}")
    out.append(f"[fig3] Safe truncations raw_base: {xs['safe_trunc_base']}/{xs['n_safe']}")
    out.append(f"[fig3] Truncations Full vs Base: p={fmt_p(xs['p_full_base'])}")
    out.append(f"[fig3] Truncations MLP vs Attn: p={fmt_p(xs['p_mlp_attn'])}")
    out.append(f"[fig3] Refusal regex hits: {xs['refusal_hits']}/{xs['refusal_total']:,} (refusal rate not measured)")

    for key, label in (("moe", "MoE ffn_down_exps"), ("attn", "attn_output")):
        rows = wsp[key]
        field = "median_norm" if key == "moe" else "norm"
        out.append(f"[fig4] {label}: {len(rows)} layers blk.{rows[0]['layer']}..{rows[-1]['layer']}, "
                   f"norm {min(r[field] for r in rows):.2f}-{max(r[field] for r in rows):.2f}"
                   + (" (layer medians)" if key == "moe" else ""))
    p = wsp["peak"]
    out.append(f"[fig4] Peak outlier: blk.{p['layer']} expert {p['top_expert']} norm {p['max_norm']:.2f} "
               f"({p['max_over_med']:.2f}x median)")
    out.append(f"[fig4] {wsp['n_targets']} targets, rank-1, top-1 var={wsp['var1']:.3f}, "
               f"min |cos|={wsp['min_cos']:.3f}, round-trip err={wsp['rt_err']:.1f}")
    for arm, t in xs["throughput"].items():
        out.append(f"[fig4] Decode delta {arm}: XSTest per-slot median {t['xs']:+.1f}% "
                   f"[{t['xs_ci'][0]:+.1f}, {t['xs_ci'][1]:+.1f}], BCB aggregate {t['bcb']:+.1f}%")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=None, help="default: assets/")
    parser.add_argument("--dry", action="store_true", help="verify and lay out without saving")
    parser.add_argument("--print-claims", action="store_true", help="print verified headline numbers")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    stats = compute_all()
    strings = render_all(args.out_dir, dry=args.dry, stats=stats)
    if args.print_claims:
        print("\n".join(claims(stats)))
    verb = "Checked" if args.dry else "Wrote"
    where = "" if args.dry else f" to {args.out_dir or ASSETS_DIR}"
    print(f"{verb} {len(FIGURES)} figures{where}; {len(strings)} text elements, 0 overlaps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
