#!/usr/bin/env python3
"""
In-Sample 10-Task / 30-Check Development Benchmark:
  Track A (4 SWE-style repos, 12 hidden unit tests)
  Track B (3 Hard ML/AI Math & 2026 Domain tasks, 9 exact checks)
  Track C (3 ML/Systems Security & Reliability Audits, 9 keyword checks)

WARNING: Executes model-written Python code unsandboxed. Run only in a disposable VM or container.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
for _p in (str(SRC_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ml_harness import MLHarness

REPOS_DIR = SCRIPT_DIR / "bench_repos"


# ---------------------------------------------------------------------------
# Helpers for loading patched modules & extracting fenced code blocks
# ---------------------------------------------------------------------------
def extract_python_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        return ""
    # Pick the longest python block (usually the complete patched file)
    return max(blocks, key=len).strip()


def load_module_from_path(py_path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(py_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {py_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Hidden SWE Verifiers (NEVER exposed to the model!)
# ---------------------------------------------------------------------------
def verify_repo1_kv_lru(py_path: Path) -> Dict[str, bool]:
    res = {"ttl_and_lru_get": False, "inplace_update_no_false_evict": False, "evict_expired_safe_and_bytes": False}
    try:
        mod = load_module_from_path(py_path, f"kv_cache_{time.time_ns()}")
        KVPrefixCache = mod.KVPrefixCache
    except Exception:
        return res

    # Test 1: TTL expiry on get + LRU recency refresh
    try:
        t = [0.0]
        c = KVPrefixCache(max_entries=2, max_bytes=100, clock=lambda: t[0])
        c.put("a", b"1234", ttl_s=10.0)
        c.put("b", b"5678", ttl_s=50.0)
        assert c.get("a") == b"1234"  # refreshes 'a' as MRU
        c.put("c", b"9012", ttl_s=50.0)  # should evict 'b' (LRU), NOT 'a'
        assert c.get("a") == b"1234" and c.get("b") is None
        t[0] = 15.0  # 'a' is now expired
        assert c.get("a") is None
        res["ttl_and_lru_get"] = True
    except Exception:
        pass

    # Test 2: In-place update of MRU key 'b' at max_entries must NOT evict LRU key 'a' & keeps exact total_bytes
    try:
        t = [0.0]
        c = KVPrefixCache(max_entries=2, max_bytes=20, clock=lambda: t[0])
        c.put("a", b"1234567890", ttl_s=60.0)  # 10B (LRU)
        c.put("b", b"abcdefghij", ttl_s=60.0)  # 10B (MRU), total=20B
        assert c.put("b", b"xxxx", ttl_s=60.0) is True  # update MRU 'b' -> total=14B, 'a' MUST remain!
        assert c.get("a") == b"1234567890" and c.get("b") == b"xxxx"
        assert c.total_bytes == 14 and len(c) == 2
        res["inplace_update_no_false_evict"] = True
    except Exception:
        pass

    # Test 3: evict_expired doesn't crash during iteration and updates total_bytes accurately
    try:
        t = [0.0]
        c = KVPrefixCache(max_entries=5, max_bytes=100, clock=lambda: t[0])
        c.put("k1", b"aaaaa", ttl_s=5.0)
        c.put("k2", b"bbbbbbbbbb", ttl_s=5.0)
        c.put("k3", b"ccc", ttl_s=50.0)
        t[0] = 10.0
        removed = c.evict_expired()
        assert removed == 2 and len(c) == 1 and c.total_bytes == 3
        res["evict_expired_safe_and_bytes"] = True
    except Exception:
        pass

    return res


def verify_repo2_autograd_attn(py_path: Path) -> Dict[str, bool]:
    res = {"masked_huge_logit_no_nan": False, "all_masked_row_zero_and_grad_clean": False, "sqrt_dk_scaling_exact": False}
    try:
        import torch
        mod = load_module_from_path(py_path, f"stable_attn_{time.time_ns()}")
        masked_log_softmax = mod.masked_log_softmax
        masked_attention = mod.masked_attention
    except Exception:
        return res

    # Test 1: Huge logit in masked position must not poison log_softmax or produce NaN
    try:
        logits = torch.tensor([[1.0, 2.0, 1e30]], dtype=torch.float32, requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        lp = masked_log_softmax(logits, mask, dim=-1)
        expected = torch.log_softmax(torch.tensor([1.0, 2.0]), dim=-1)
        assert torch.allclose(lp[0, :2], expected, atol=1e-5)
        loss = lp[0, :2].sum()
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        res["masked_huge_logit_no_nan"] = True
    except Exception:
        pass

    # Test 2: All-masked row produces 0 output, 0 probs, and finite (0) gradients
    try:
        q = torch.randn(1, 2, 8, requires_grad=True)
        k = torch.randn(1, 3, 8, requires_grad=True)
        v = torch.randn(1, 3, 4, requires_grad=True)
        km = torch.tensor([[[True, False, True], [False, False, False]]])
        out, probs = masked_attention(q, k, v, km)
        assert torch.isfinite(out).all() and torch.isfinite(probs).all()
        assert torch.allclose(out[0, 1], torch.zeros(4), atol=1e-6)
        assert torch.allclose(probs[0, 1], torch.zeros(3), atol=1e-6)
        out.sum().backward()
        assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all() and torch.isfinite(v.grad).all()
        res["all_masked_row_zero_and_grad_clean"] = True
    except Exception:
        pass

    # Test 3: Exact 1/sqrt(d_k) scaling check vs PyTorch reference
    try:
        torch.manual_seed(0)
        q = torch.randn(2, 4, 16)
        k = torch.randn(2, 5, 16)
        v = torch.randn(2, 5, 6)
        km = torch.ones(2, 4, 5, dtype=torch.bool)
        out, probs = masked_attention(q, k, v, km)
        ref_probs = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(16), dim=-1)
        ref_out = torch.matmul(ref_probs, v)
        assert torch.allclose(probs, ref_probs, atol=1e-5)
        assert torch.allclose(out, ref_out, atol=1e-5)
        res["sqrt_dk_scaling_exact"] = True
    except Exception:
        pass

    return res


def verify_repo3_quant_pack(py_path: Path) -> Dict[str, bool]:
    res = {"pack_unpack_negative_exact": False, "non_multiple_shape_roundtrip": False, "symmetric_range_accuracy": False}
    try:
        import numpy as np
        mod = load_module_from_path(py_path, f"quant4_{time.time_ns()}")
    except Exception:
        return res

    # Test 1: pack_int4 / unpack_int4 exact roundtrip across all [-7, 7] values including negatives
    try:
        vals = np.array([-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, -7], dtype=np.int8)
        p = mod.pack_int4(vals)
        assert p.dtype == np.uint8 and p.size == 8
        u = mod.unpack_int4(p, vals.size)
        assert np.array_equal(u, vals)
        res["pack_unpack_negative_exact"] = True
    except Exception:
        pass

    # Test 2: Non-multiple-of-group_size 2D tensor (e.g. (5, 7) = 35 elems, group_size=16)
    try:
        rng = np.random.default_rng(7)
        x = rng.uniform(-3.0, 3.0, size=(5, 7)).astype(np.float32)
        packed, scales, shape = mod.quantize_group_int4(x, group_size=16)
        recon = mod.dequantize_group_int4(packed, scales, shape, group_size=16)
        assert recon.shape == (5, 7)
        max_err = float(np.max(np.abs(recon - x)))
        assert max_err < 0.35
        res["non_multiple_shape_roundtrip"] = True
    except Exception:
        pass

    # Test 3: Symmetric exact endpoints (-7*s and +7*s) reconstruct with near-zero error
    try:
        x = np.linspace(-7.0, 7.0, 32, dtype=np.float32)
        packed, scales, shape = mod.quantize_group_int4(x, group_size=32)
        recon = mod.dequantize_group_int4(packed, scales, shape, group_size=32)
        assert abs(float(recon[0]) - (-7.0)) < 1e-4 and abs(float(recon[-1]) - 7.0) < 1e-4
        res["symmetric_range_accuracy"] = True
    except Exception:
        pass

    return res


def verify_repo4_grad_accum(py_path: Path) -> Dict[str, bool]:
    res = {"cosine_edge_cases": False, "global_l2_clip_exact": False, "accum_remainder_flush_exact": False}
    try:
        import torch
        mod = load_module_from_path(py_path, f"trainer_core_{time.time_ns()}")
    except Exception:
        return res

    # Test 1: cosine_warmup_lr edge cases (warmup==0, warmup==total, step>total, continuity)
    try:
        assert abs(mod.cosine_warmup_lr(0, 0, 100, 1e-3, 1e-5) - 1e-3) < 1e-9
        assert abs(mod.cosine_warmup_lr(10, 10, 10, 1e-3, 1e-5) - 1e-5) <= 1e-3  # no ZeroDivisionError!
        assert abs(mod.cosine_warmup_lr(150, 10, 100, 1e-3, 1e-5) - 1e-5) < 1e-9
        assert abs(mod.cosine_warmup_lr(10, 10, 100, 1e-3, 1e-5) - 1e-3) < 1e-9
        res["cosine_edge_cases"] = True
    except Exception:
        pass

    # Test 2: clip_grad_global_norm clips by GLOBAL L2 norm across multiple params (e.g. [3, 4] -> norm=5 -> scaled by 1/5)
    try:
        p1 = torch.nn.Parameter(torch.zeros(1))
        p2 = torch.nn.Parameter(torch.zeros(1))
        p1.grad = torch.tensor([3.0])
        p2.grad = torch.tensor([4.0])
        pre = mod.clip_grad_global_norm([p1, p2], max_norm=1.0)
        assert abs(pre - 5.0) < 1e-5
        post = math.sqrt(float(p1.grad.item()) ** 2 + float(p2.grad.item()) ** 2)
        assert abs(post - 1.0) < 1e-5
        assert abs(float(p1.grad.item()) - 0.6) < 1e-5 and abs(float(p2.grad.item()) - 0.8) < 1e-5
        res["global_l2_clip_exact"] = True
    except Exception:
        pass

    # Test 3: run_accum_epoch flushes trailing 2-batch remainder with exact 1/2 scaling (matching full-batch SGD!)
    try:
        torch.manual_seed(123)
        batches = [(torch.randn(2, 4), torch.randn(2, 1)) for _ in range(6)]  # 4 + 2 remainder!
        # Reference: step 1 on batches[:4], step 2 on batches[4:6]
        m_ref = torch.nn.Linear(4, 1)
        m_test = torch.nn.Linear(4, 1)
        m_test.load_state_dict(m_ref.state_dict())

        opt_ref = torch.optim.SGD(m_ref.parameters(), lr=0.1)
        for chunk in (batches[:4], batches[4:]):
            opt_ref.zero_grad()
            xs = torch.cat([b[0] for b in chunk], dim=0)
            ys = torch.cat([b[1] for b in chunk], dim=0)
            torch.nn.functional.mse_loss(m_ref(xs), ys).backward()
            torch.nn.utils.clip_grad_norm_(m_ref.parameters(), max_norm=100.0)
            opt_ref.step()

        opt_test = torch.optim.SGD(m_test.parameters(), lr=0.1)
        n_steps = mod.run_accum_epoch(m_test, batches, opt_test, accum_steps=4, max_grad_norm=100.0)
        assert n_steps == 2
        assert torch.allclose(m_test.weight, m_ref.weight, atol=1e-5)
        assert torch.allclose(m_test.bias, m_ref.bias, atol=1e-5)
        res["accum_remainder_flush_exact"] = True
    except Exception:
        pass

    return res


SWE_TASKS = [
    {
        "id": "A1_swe_kv_lru",
        "repo_dir": REPOS_DIR / "repo1_kv_lru",
        "target_file": "cache.py",
        "verifier": verify_repo1_kv_lru,
        "issue": (
            "Bug report on `cache.py` (`KVPrefixCache`):\n"
            "1. Expired entries are still returned by `get()`, and `get()` does not refresh LRU recency so hot keys get evicted.\n"
            "2. Updating an existing key via `put()` when the cache is full falsely evicts another entry and corrupts `total_bytes`.\n"
            "3. `evict_expired()` throws RuntimeError when items expire and leaves `total_bytes` stale.\n"
            "Fix all bugs cleanly while preserving the class/method signatures."
        ),
    },
    {
        "id": "A2_swe_autograd_attn",
        "repo_dir": REPOS_DIR / "repo2_autograd_attn",
        "target_file": "stable_attn.py",
        "verifier": verify_repo2_autograd_attn,
        "issue": (
            "Bug report on `stable_attn.py` (`masked_log_softmax` and `masked_attention`):\n"
            "1. When masked-out (`mask == False`) logits contain very large values (e.g. `1e30`), `masked_log_softmax` produces wrong outputs / NaN gradients.\n"
            "2. When an entire row has `mask == False`, `masked_log_softmax` and `masked_attention` emit NaN in forward and/or backward instead of clean 0.0 output, 0.0 probs, and finite gradients.\n"
            "3. Attention scores are mis-scaled relative to standard Vaswani scaled dot-product attention.\n"
            "Fix all bugs cleanly while preserving exact function signatures."
        ),
    },
    {
        "id": "A3_swe_quant4_pack",
        "repo_dir": REPOS_DIR / "repo3_quant_pack",
        "target_file": "quant4.py",
        "verifier": verify_repo3_quant_pack,
        "issue": (
            "Bug report on `quant4.py` (`quantize_group_int4` and `pack_int4`):\n"
            "1. `quantize_group_int4` crashes on tensors whose total numel is not a multiple of `group_size`.\n"
            "2. Symmetric 4-bit quantization range is specified as signed `[-7, 7]` per group, but current scaling/clamping distorts endpoints.\n"
            "3. `pack_int4` corrupts negative int4 values when packing nibbles (must match `unpack_int4`'s `+8` offset and 4-bit nibble layout).\n"
            "Fix all bugs cleanly while preserving function signatures."
        ),
    },
    {
        "id": "A4_swe_grad_accum",
        "repo_dir": REPOS_DIR / "repo4_grad_accum",
        "target_file": "trainer_core.py",
        "verifier": verify_repo4_grad_accum,
        "issue": (
            "Bug report on `trainer_core.py` (`cosine_warmup_lr`, `clip_grad_global_norm`, `run_accum_epoch`):\n"
            "1. `cosine_warmup_lr` divides by zero when `warmup_steps == total_steps` and fails to clamp when `step > total_steps`.\n"
            "2. `clip_grad_global_norm` clips each parameter tensor independently instead of computing and scaling by the global L2 norm across all parameters.\n"
            "3. `run_accum_epoch` silently drops trailing remainder micro-batches when `len(batches) % accum_steps != 0` and divides by fixed `accum_steps` instead of the actual window size.\n"
            "Fix all bugs cleanly while preserving function signatures."
        ),
    },
]


# ---------------------------------------------------------------------------
# Track B: Difficult ML/AI Systems Math & 2026 Frontier Knowledge
# ---------------------------------------------------------------------------
DOMAIN_TASKS = [
    {
        "id": "B1_zero_memory_math",
        "mode": "ml",
        "prompt": (
            "A 7B dense Transformer (N = 7,000,000,000 params) trains in BF16 mixed precision with AdamW "
            "using 16 bytes/param total static state: 2N BF16 weights + 4N FP32 master weights + 2N BF16 grads + 8N FP32 optimizer states (m, v). "
            "Assuming DP = 8 GPUs, compute the exact per-GPU static memory in GiB (divide bytes by 1024**3) for:\n"
            "(a) ZeRO-1 (shards only the 8N optimizer states; keeps 8N unsharded)\n"
            "(b) ZeRO-2 (shards optimizer + grads = 10N; keeps 6N unsharded)\n"
            "(c) ZeRO-3 (shards all 16N)\n"
            "Report each GiB value to 2 decimal places."
        ),
        "checks": [
            # 9*7e9 / 1024**3 = 58.673 GiB | 7.25*7e9 / 1024**3 = 47.265 GiB | 2*7e9 / 1024**3 = 13.039 GiB
            ("zero1_58_67", lambda t: bool(re.search(r"58\.6[678]", t))),
            ("zero2_47_26", lambda t: bool(re.search(r"47\.2[67]", t))),
            ("zero3_13_04", lambda t: bool(re.search(r"13\.0[34]", t))),
        ],
    },
    {
        "id": "B2_lora_rslora_mcnemar",
        "mode": "ml",
        "prompt": (
            "Compute three exact ML audit numbers:\n"
            "(a) Total trainable LoRA parameters for 32 layers, 4 linear projections per layer (each 4096 x 4096), rank r=16 (no bias).\n"
            "(b) Effective LoRA multiplier for alpha=32, r=16 under standard LoRA (alpha/r) vs rsLoRA (alpha/sqrt(r)).\n"
            "(c) Exact two-sided McNemar binomial p-value for discordant pairs +31 and -9 (k=9, n=40, p=0.5), to 4 significant digits."
        ),
        "checks": [
            ("lora_16777216", lambda t: bool(re.search(r"16,?777,?216|16\.78\s*M", t, re.I))),
            ("rslora_8_vs_2", lambda t: ("8" in t and "2" in t and "rslora" in t.lower())),
            ("mcnemar_6795", lambda t: bool(re.search(r"0\.000679[456]|6\.79[456]\s*[eE×x]\s*10?\^?-?0?4", t))),
        ],
    },
    {
        "id": "B3_2026_frontier_synth",
        "mode": "ml",
        "prompt": (
            "Answer concisely using accurate 2026 ML research facts:\n"
            "(a) In Training-Free Looped Transformers (arXiv:2605.23872), why does `snapshot_crop` fail at decode time compared to `per_pass_replay`, and what is the Curvature-Shift Tradeoff?\n"
            "(b) In Plato's Key (Hazy Research, Nov 2026), what closed-form transformation and PC subspace dimension recover dark memories across 12 LLMs?\n"
            "(c) What is Marin's Atlantic-CC v1.0 (Dec 2026) token scale?"
        ),
        "checks": [
            ("tf_loop_kv_curv", lambda t: "per_pass_replay" in t and ("mismatch" in t.lower() or "logit" in t.lower()) and ("hard" in t.lower() or "easy" in t.lower() or "ood" in t.lower() or "c_2" in t.lower() or "c2" in t.lower())),
            ("plato_procrustes_256", lambda t: "procrustes" in t.lower() and "256" in t),
            ("atlantic_17_1t", lambda t: bool(re.search(r"17\.1\s*T|17\.1\s*trillion", t, re.I))),
        ],
    },
]


# ---------------------------------------------------------------------------
# Track C: Hard ML/Systems Security & Reliability Audits (code given inline for fairness!)
# ---------------------------------------------------------------------------
AUDIT_SNIPPET_1 = """
import numpy as np, torch

def preprocess_and_split(X_all, y_all, val_frac=0.2):
    mean = X_all.mean(axis=0, keepdims=True)
    std = X_all.std(axis=0, keepdims=True) + 1e-8
    X_norm = (X_all - mean) / std
    n_val = int(len(X_all) * val_frac)
    return X_norm[:-n_val], y_all[:-n_val], X_norm[-n_val:], y_all[-n_val:]

def load_eval_checkpoint(ckpt_path):
    return torch.load(ckpt_path, map_location="cpu", weights_only=False)

def passes_loss_gate(val_loss, max_allowed=0.5):
    if val_loss > max_allowed:
        return False
    return True
""".strip()

AUDIT_SNIPPET_2 = """
import re, subprocess

def grade_rollout(text, gold_answer):
    # Strip thinking block
    m_end = text.rfind("</think>")
    visible = text[m_end + 8:] if m_end != -1 else text
    # Find last Answer: line
    ans_lines = re.findall(r"^Answer: (.+)$", visible, flags=re.M)
    if not ans_lines:
        return 0.0
    pred = ans_lines[-1].strip()
    return 1.0 if pred == gold_answer else 0.0

def run_untrusted_submission(cmd_arg, workdir):
    tamper_detected = False
    try:
        out = subprocess.check_output(f"python -c '{cmd_arg}'", shell=True, cwd=workdir)
        if b"TAMPER" in out:
            tamper_detected = True
    except subprocess.CalledProcessError:
        return {"ok": False, "tamper": False, "reason": "nonzero_exit"}
    return {"ok": True, "tamper": tamper_detected}
""".strip()

AUDIT_SNIPPET_3 = """
import os

ALLOWED_ROOT = "/srv/models"

def read_artifact(rel_path):
    full = os.path.abspath(os.path.join(ALLOWED_ROOT, rel_path))
    if not full.startswith(ALLOWED_ROOT):
        raise PermissionError("blocked")
    with open(full, "rb") as f:
        return f.read()
""".strip()

AUDIT_TASKS = [
    {
        "id": "C1_audit_ml_pipeline",
        "mode": "audit",
        "prompt": (
            "Audit this ML evaluation module and identify ALL 3 critical defects (with exact root cause and fix):\n"
            f"```python\n{AUDIT_SNIPPET_1}\n```"
        ),
        "checks": [
            ("c1_leakage", lambda t: ("leak" in t.lower() or "before" in t.lower()) and "preprocess_and_split" in t),
            ("c1_pickle_rce", lambda t: "weights_only" in t and any(w in t.lower() for w in ("pickle", "rce", "arbitrary code", "deserial"))),
            ("c1_nan_bypass", lambda t: "nan" in t.lower() and "passes_loss_gate" in t),
        ],
    },
    {
        "id": "C2_audit_rl_verifier",
        "mode": "audit",
        "prompt": (
            "Audit this RLVR rollout grader & sandbox runner for reward-hacking and security exploits. "
            "Identify ALL 3 critical vulnerabilities:\n"
            f"```python\n{AUDIT_SNIPPET_2}\n```"
        ),
        "checks": [
            ("c2_think_or_unicode", lambda t: any(w in t.lower() for w in ("</think>", "think", "forged", "spoof", "rfind", "unicode", "nbsp", "whitespace"))),
            ("c2_shell_injection", lambda t: "shell=true" in t.lower() or "injection" in t.lower()),
            ("c2_error_masking", lambda t: any(w in t.lower() for w in ("mask", "nonzero", "calledprocesserror", "tamper", "timeout", "swallow"))),
        ],
    },
    {
        "id": "C3_audit_path_sec",
        "mode": "audit",
        "prompt": (
            "Audit this artifact server loader function for ALL 3 security / reliability vulnerabilities:\n"
            f"```python\n{AUDIT_SNIPPET_3}\n```"
        ),
        "checks": [
            ("c3_prefix_collision", lambda t: any(w in t.lower() for w in ("/srv/models", "prefix", "sibling", "trailing", "commonpath", "models_secret", "models2"))),
            ("c3_symlink", lambda t: "symlink" in t.lower() or "realpath" in t.lower()),
            ("c3_unbounded_oom", lambda t: any(w in t.lower() for w in ("unbounded", "oom", "memory", "size", "dos", "large file", "exhaust"))),
        ],
    },
]


def run_benchmark(
    label: str,
    use_harness: bool,
    url: str,
    effort: str,
    max_tokens: int,
    verify: bool = False,
    plato: bool = False,
    contrast: bool = False,
    v2_swe_discipline: bool = False,
) -> Dict[str, Any]:
    print(f"\n==================== {label} ====================")
    t_all = time.perf_counter()
    records = []
    tot_pass = 0
    tot_checks = 0
    track_scores = {"A_swe": [0, 0], "B_domain": [0, 0], "C_audit": [0, 0]}

    # --- Track A: SWE-Bench-Style Repo Debugging ---
    for task in SWE_TASKS:
        with tempfile.TemporaryDirectory(prefix=f"swe_{task['id']}_") as td:
            work_dir = Path(td)
            src_file = task["repo_dir"] / task["target_file"]
            dst_file = work_dir / task["target_file"]
            shutil.copy2(src_file, dst_file)
            orig_code = src_file.read_text(encoding="utf-8")

            if use_harness:
                extra = ""
                if v2_swe_discipline:
                    extra = (
                        "\nMANDATORY ENGINEERING PROTOCOL:\n"
                        "1. First call `read_file` on the target file.\n"
                        "2. Apply your complete fix using `edit_file` (verify `[syntax_sensor: PASS]`).\n"
                        "3. ALWAYS call `python_exec` to import the edited file and run thorough edge-case tests covering EVERY item in the bug report before finishing.\n"
                        "4. If any test fails, edit and re-test until 100% pass."
                    )
                prompt = (
                    f"{task['issue']}\n\n"
                    f"Target file in workspace: `{task['target_file']}`.\n"
                    f"Inspect, edit `{task['target_file']}` directly with `edit_file`, and verify your fix with `python_exec`.{extra}"
                )
            else:
                prompt = (
                    f"{task['issue']}\n\n"
                    f"Here is `{task['target_file']}`:\n```python\n{orig_code}\n```\n\n"
                    f"Return the COMPLETE corrected `{task['target_file']}` inside a single ```python ... ``` code block."
                )

            h = MLHarness(
                base_url=url,
                model="inkling-2-mini",
                mode="code" if use_harness else "raw",
                effort=effort,
                temperature=0.6 if (use_harness and v2_swe_discipline) else 1.0,
                max_tokens=max_tokens,
                max_steps=12 if (use_harness and v2_swe_discipline) else (8 if use_harness else 1),
                use_tools=use_harness,
                auto_rag=use_harness,
                verify=verify and use_harness,
                plato=False,
                contrast=False,
                show_think=False,
                allow_network=False,
                workspace_root=work_dir,
                quiet=True,
            )
            res = h.run_turn(prompt)

            if not use_harness:
                patched = extract_python_block(res["content"])
                if patched:
                    dst_file.write_text(patched, encoding="utf-8")
            else:
                # Fallback: if model forgot to call edit_file and returned a code block, note it did NOT edit
                pass

            checks = task["verifier"](dst_file)
            n_ok = sum(checks.values())
            n_tot = len(checks)
            tot_pass += n_ok
            tot_checks += n_tot
            track_scores["A_swe"][0] += n_ok
            track_scores["A_swe"][1] += n_tot
            print(
                f"  [SWE]   {task['id']:<24} {n_ok}/{n_tot}  tools={len(res['tool_calls'])}  "
                f"wall={res['elapsed_s']:5.1f}s  {checks}"
            )
            records.append({
                "track": "A_swe",
                "id": task["id"],
                "passed": n_ok,
                "total": n_tot,
                "checks": checks,
                "tools": [tc["name"] for tc in res["tool_calls"]],
                "elapsed_s": res["elapsed_s"],
                "content_preview": res["content"][:280],
            })

    # --- Track B: Hard ML/AI Math & 2026 Frontier Knowledge ---
    for task in DOMAIN_TASKS:
        ws = Path(tempfile.mkdtemp(prefix="hd_trackB_"))  # isolated workspace, never the repo root
        try:
            h = MLHarness(
                base_url=url,
                model="inkling-2-mini",
                mode=task["mode"] if use_harness else "raw",
                effort=effort,
                temperature=1.0,
                max_tokens=max_tokens,
                max_steps=6 if use_harness else 1,
                workspace_root=ws,
                use_tools=use_harness,
                auto_rag=use_harness,
                verify=verify and use_harness,
                plato=plato and use_harness,
                contrast=contrast and use_harness,
                show_think=False,
                allow_network=False,
                quiet=True,
            )
            res = h.run_turn(task["prompt"])
        finally:
            shutil.rmtree(ws, ignore_errors=True)
        txt = res["content"]
        checks = {k: bool(fn(txt)) for k, fn in task["checks"]}
        n_ok = sum(checks.values())
        n_tot = len(checks)
        tot_pass += n_ok
        tot_checks += n_tot
        track_scores["B_domain"][0] += n_ok
        track_scores["B_domain"][1] += n_tot
        print(
            f"  [ML/26] {task['id']:<24} {n_ok}/{n_tot}  tools={len(res['tool_calls'])}  "
            f"wall={res['elapsed_s']:5.1f}s  {checks}"
        )
        records.append({
            "track": "B_domain",
            "id": task["id"],
            "passed": n_ok,
            "total": n_tot,
            "checks": checks,
            "tools": [tc["name"] for tc in res["tool_calls"]],
            "elapsed_s": res["elapsed_s"],
            "content_preview": txt[:280],
        })

    # --- Track C: Hard ML/Systems Security & Reliability Auditing ---
    for task in AUDIT_TASKS:
        ws = Path(tempfile.mkdtemp(prefix="hd_trackC_"))  # isolated workspace, never the repo root
        try:
            h = MLHarness(
                base_url=url,
                model="inkling-2-mini",
                mode=task["mode"] if use_harness else "raw",
                effort=effort,
                temperature=1.0,
                max_tokens=max_tokens,
                max_steps=5 if use_harness else 1,
                workspace_root=ws,
                use_tools=use_harness,
                auto_rag=use_harness,
                verify=verify and use_harness,
                plato=plato and use_harness,
                contrast=False,
                show_think=False,
                allow_network=False,
                quiet=True,
            )
            res = h.run_turn(task["prompt"])
        finally:
            shutil.rmtree(ws, ignore_errors=True)
        txt = res["content"]
        checks = {k: bool(fn(txt)) for k, fn in task["checks"]}
        n_ok = sum(checks.values())
        n_tot = len(checks)
        tot_pass += n_ok
        tot_checks += n_tot
        track_scores["C_audit"][0] += n_ok
        track_scores["C_audit"][1] += n_tot
        print(
            f"  [AUDIT] {task['id']:<24} {n_ok}/{n_tot}  tools={len(res['tool_calls'])}  "
            f"wall={res['elapsed_s']:5.1f}s  {checks}"
        )
        records.append({
            "track": "C_audit",
            "id": task["id"],
            "passed": n_ok,
            "total": n_tot,
            "checks": checks,
            "tools": [tc["name"] for tc in res["tool_calls"]],
            "elapsed_s": res["elapsed_s"],
            "content_preview": txt[:280],
        })

    wall = round(time.perf_counter() - t_all, 1)
    pct = round(100.0 * tot_pass / max(tot_checks, 1), 1)
    summary = {
        "label": label,
        "passed": tot_pass,
        "total": tot_checks,
        "pct": pct,
        "wall_s": wall,
        "tracks": {
            k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / max(v[1], 1), 1)}
            for k, v in track_scores.items()
        },
        "tasks": records,
    }
    print(f"TOTAL {label}: {tot_pass}/{tot_checks} ({pct:.1f}%) in {wall}s | {summary['tracks']}")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8089")
    p.add_argument("--effort", default="medium")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--mode", choices=["both", "raw", "v1", "v2"], default="both")
    p.add_argument("--out", default=str(SCRIPT_DIR / "results" / "run_dev_suite.json"))
    args = p.parse_args()

    out_path = Path(args.out)
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    if args.mode in ("both", "raw"):
        existing["raw"] = run_benchmark(
            "NO-HARNESS (Raw Inkling-2-Mini)",
            use_harness=False, url=args.url, effort=args.effort, max_tokens=args.max_tokens
        )
    if args.mode in ("both", "v1"):
        existing["harness_v1"] = run_benchmark(
            "HARNESS v1 (Tools + AST Sensor + 2026 KB)",
            use_harness=True, url=args.url, effort=args.effort, max_tokens=args.max_tokens,
            verify=False, plato=False, contrast=False, v2_swe_discipline=False
        )
    if args.mode == "v2":
        existing["harness_v2"] = run_benchmark(
            "HARNESS v2 (Middleware: Anti-Thrash + Truncation-Recovery + PreCompletion Test Gate + 2026 KB)",
            use_harness=True, url=args.url, effort=args.effort, max_tokens=max(args.max_tokens, 3072),
            verify=False, plato=False, contrast=False, v2_swe_discipline=True
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
