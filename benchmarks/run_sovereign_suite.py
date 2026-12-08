#!/usr/bin/env python3
"""
Sovereign-Harness Unified 3-Benchmark Evaluation Suite on Untouched `Inkling-2-Mini-IQ4_NL`:
1. Official `HumanEval` & `HumanEval+ v0.1.10` (N=164 × 3 matched-budget arms, max_tokens=2048):
   - `raw_base_low`  (effort=low,  unbounded <think>, max_tokens=2048)
   - `raw_base_high` (effort=high, unbounded <think>, max_tokens=2048 — Shin Megami Boson failure mode)
   - `harness_budget_exec` (effort=high, sampler reasoning_budget_tokens=1200, max_tokens=2048 +
     zero-leakage public prompt-doctest execution guard with up to 1 bounded repair)
2. Live Domain Knowledge & Systems Retention Suite (N=20 × 2 arms: 10 Frontier ML/AI Systems +
   10 Defensive macOS Kernel/Counter-Surveillance Forensics):
   - `raw_base` (no KB) vs `harness_kb` (61-chunk BM25 KB tail-attached + reasoning_budget_tokens=500)
3. Powered `BigCodeBench-Hard v0.1.4` (N=100 exact pre-registered task IDs vs `raw_base` 35/100):
   - `harness_budget_high` (single-pass effort=high, sampler reasoning_budget_tokens=2200,
     max_tokens=4096 + syntax/import-only execution guard — zero hallucinated self-test regressions)

Decode constants, doctest/import guards, repair prompts and the repair acceptance rule are imported
from `exec_verify.py` (single source of truth shared with the interactive `ml_harness.py`).

Zero-leakage protocol:
- Official test suites (`task["test"]`, `base_input`, `plus_input`) NEVER appear in any prompt or
  repair step and execute ONLY once at final grading.

WARNING: Runs model-generated code unsandboxed. Execute ONLY inside an ephemeral Colab VM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE.parent / "src"):
    if (_cand / "exec_verify.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from exec_verify import (  # noqa: E402  (single source of truth shared with ml_harness.py)
    BUDGET_MSG,
    PRESETS,
    accept_repair,
    build_doctest_script,
    build_import_smoke_script,
    build_repair_prompt,
    check_syntax,
    extract_python_code,
    parse_doctest_output,
    smoke_passed,
)

HE_PRESET = PRESETS["humaneval"]
BCB_PRESET = PRESETS["bcb"]
KB_PRESET = PRESETS["kb"]


def http_json(url: str, payload: Optional[dict] = None, timeout: float = 300.0) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def chat_complete(
    base_url: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float,
    max_tokens: int,
    effort: str,
    seed: int = 42,
    reasoning_budget: Optional[int] = None,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
        "cache_prompt": True,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    # llama.cpp semantics: budget 0 forces an immediate end-of-thinking; None/-1 means unbounded.
    if reasoning_budget is not None and reasoning_budget >= 0:
        payload["reasoning_budget_tokens"] = int(reasoning_budget)
        payload["reasoning_budget_message"] = BUDGET_MSG

    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = http_json(f"{base_url}/v1/chat/completions", payload=payload, timeout=timeout)
            break
        except Exception as exc:
            last_exc = exc
            time.sleep(2.0 * (attempt + 1))
    else:
        raise RuntimeError(f"chat_complete failed after 3 attempts: {last_exc}")

    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if not reasoning and "<think>" in content and "</think>" in content:
        m = re.search(r"<think>(.*?)</think>", content, flags=re.S)
        if m:
            reasoning = m.group(1)
            content = (content[: m.start()] + content[m.end() :]).strip()
    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}
    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": int(usage.get("completion_tokens") or timings.get("predicted_n") or 0),
        "gen_tps": float(timings.get("predicted_per_second") or 0.0),
    }


def mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def paired_bootstrap_ci(a: List[int], b: List[int], n_boot: int = 5000, seed: int = 42) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(
        100.0 * (sum(b[i] for i in idxs) - sum(a[i] for i in idxs)) / n
        for idxs in ([rng.randrange(n) for _ in range(n)] for _ in range(n_boot))
    )
    return round(diffs[int(0.025 * n_boot)], 2), round(diffs[int(0.975 * n_boot)], 2)


def wilson_ci(k: int, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def paired_stats(base_vec: List[int], arm_vec: List[int]) -> Dict[str, Any]:
    n = len(base_vec)
    n_pos = sum(1 for a, b in zip(base_vec, arm_vec) if a == 0 and b == 1)
    n_neg = sum(1 for a, b in zip(base_vec, arm_vec) if a == 1 and b == 0)
    return {
        "diff_pp": round(100.0 * (sum(arm_vec) - sum(base_vec)) / max(n, 1), 2),
        "discordant_pos": n_pos,
        "discordant_neg": n_neg,
        "mcnemar_exact_p": round(mcnemar_exact_p(n_pos, n_neg), 10),
        "bootstrap_ci95_pp": list(paired_bootstrap_ci(base_vec, arm_vec)),
    }


# =============================================================================
# BENCHMARK 1: HumanEval & HumanEval+ v0.1.10 (N=164)
# =============================================================================

def normalize_humaneval_code(task: Dict[str, Any], code: str) -> str:
    ep = task["entry_point"]
    if not code or not code.strip():
        return ""
    c = code.strip()
    if f"def {ep}" in c:
        # Ensure any helper imports/functions from prompt above def entry_point are preserved
        prompt_head = task["prompt"].split(f"def {ep}")[0]
        if prompt_head.strip() and prompt_head.strip() not in c:
            c = prompt_head + "\n" + c
        return c
    indented = "\n".join(("    " + ln) if ln.strip() else "" for ln in c.splitlines())
    return task["prompt"] + "\n" + indented


def run_humaneval_public_doctests(task: Dict[str, Any], code: str, timeout_s: int = 8) -> Tuple[bool, int, str]:
    """Zero-leakage public doctest & syntax check using ONLY examples inside task['prompt']."""
    ok_syn, syn_err = check_syntax(code)
    if not ok_syn:
        return False, 0, syn_err

    script = build_doctest_script(task["prompt"], code, task["entry_point"])

    with tempfile.TemporaryDirectory(prefix="he_dt_") as td:
        p = Path(td) / "dt.py"
        p.write_text(script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, 0, f"TimeoutExpired (>{timeout_s}s)"

    return parse_doctest_output(proc.stdout, proc.returncode, proc.stderr)


# Hardened HumanEval+ grader (mirrors evalplus/eval/__init__.py::unsafe_execute): the untrusted worker only
# runs code and writes nonce-tagged, type-encoded JSON lines to a private result file; expected outputs come
# from the canonical solution in a SEPARATE worker (cached per task) and every plus comparison happens here,
# in the trusted parent, with the official EvalPlus oracles (atol/allclose, find_zero residual).
HE_PLUS_GRADER = r"""
import builtins, copy, json, math, os, sys

def _enc(x, d=0):
    if d > 200: raise RecursionError("output nesting too deep")
    if x is None: return ["n"]
    if type(x).__module__ == "numpy" and getattr(x, "ndim", None) == 0: return _enc(x.item(), d)
    if isinstance(x, bool): return ["b", x]
    if isinstance(x, int): return ["i", hex(int(x))]          # hex: no 4300-digit str() limit
    if isinstance(x, float): return ["f", repr(float(x))]
    if isinstance(x, complex): return ["c", repr(complex(x))]
    if isinstance(x, str): return ["s", str(x)]
    if isinstance(x, (bytes, bytearray)): return ["y", bytes(x).hex()]
    if isinstance(x, list): return ["l", [_enc(v, d + 1) for v in x]]
    if isinstance(x, tuple): return ["t", [_enc(v, d + 1) for v in x]]
    if isinstance(x, frozenset): return ["F", [_enc(v, d + 1) for v in x]]
    if isinstance(x, set): return ["S", [_enc(v, d + 1) for v in x]]
    if isinstance(x, dict): return ["d", [[_enc(k, d + 1), _enc(v, d + 1)] for k, v in x.items()]]
    return ["r", type(x).__name__, repr(x)[:4000]]

def main():
    mode, meta_p, src_p, out_p = sys.argv[1:5]
    nonce = os.environ.pop("HE_GRADER_NONCE")         # scrubbed before any untrusted code runs
    del sys.argv[1:]
    meta = json.loads(open(meta_p, encoding="utf-8").read())
    src = open(src_p, encoding="utf-8").read()
    ep = meta["entry_point"]
    res = open(out_p, "w", encoding="utf-8")
    sink = open(os.devnull, "w")

    def emit(rec):
        rec["nonce"] = nonce
        res.write(json.dumps(rec) + "\n"); res.flush()

    def quiet():                                       # candidate prints never reach the parent
        sys.stdout = sys.stderr = sink

    ns = {"__name__": "__he_candidate__", "__builtins__": builtins}   # never __main__
    try:
        quiet()
        exec(compile(src, "<cand>" if mode == "cand" else "<ref>", "exec"), ns)
        fn = ns[ep]
    except BaseException as e:
        emit({"k": "load", "ok": False, "err": f"load:{type(e).__name__}:{str(e)[:120]}"}); return
    emit({"k": "load", "ok": True})

    if mode == "cand":                                 # original HumanEval check() = base verdict
        try:
            quiet()
            tns = dict(ns)
            exec(compile(meta["test"], "<test>", "exec"), tns)
            tns["check"](fn)
            emit({"k": "base", "ok": True})
        except BaseException as e:
            emit({"k": "base", "ok": False, "err": f"base:{type(e).__name__}:{str(e)[:120]}"}); return

    for i, inp in enumerate(meta["inputs"]):
        try:
            quiet()
            out = fn(*copy.deepcopy(inp))
            emit({"k": "out", "i": i, "v": _enc(out)})
        except BaseException as e:
            emit({"k": "exc", "i": i, "err": f"{type(e).__name__}:{str(e)[:80]}"})
            if mode == "cand": return                  # first failure ends plus (verdict is the same)
    emit({"k": "done"})

if __name__ == "__main__":
    main()
"""


class _HEOpaque:
    __slots__ = ("t", "r")

    def __init__(self, t: str, r: str):
        self.t, self.r = t, r

    def __eq__(self, o):
        return isinstance(o, _HEOpaque) and (self.t, self.r) == (o.t, o.r)

    def __hash__(self):
        return hash((self.t, self.r))


def _he_dec(e):
    t = e[0]
    if t == "n": return None
    if t == "b": return bool(e[1])
    if t == "i": return int(e[1], 16)
    if t == "f": return float(e[1])
    if t == "c": return complex(e[1])
    if t == "s": return e[1]
    if t == "y": return bytes.fromhex(e[1])
    if t == "l": return [_he_dec(v) for v in e[1]]
    if t == "t": return tuple(_he_dec(v) for v in e[1])
    if t == "S": return {_he_dec(v) for v in e[1]}
    if t == "F": return frozenset(_he_dec(v) for v in e[1])
    if t == "d": return {_he_dec(k): _he_dec(v) for k, v in e[1]}
    return _HEOpaque(e[1], e[2])


def _he_is_floats(x) -> bool:  # == evalplus.eval.is_floats (sans ndarray)
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    return False


def _he_allclose(a, b, atol: float, rtol: float = 1e-7) -> bool:  # == np.allclose(a, b, rtol, atol)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_he_allclose(x, y, atol, rtol) for x, y in zip(a, b)))
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return False
    a, b = float(a), float(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)  # NaN -> False, as in numpy (equal_nan=False)


def _he_poly(xs, x) -> float:  # == evalplus _poly
    return sum(c * math.pow(x, i) for i, c in enumerate(xs))


def _he_match(ep: str, inp, out, exp, atol: float) -> Tuple[bool, float]:
    """One input of evalplus unsafe_execute(dataset='humaneval'). Returns (ok, atol_carried)."""
    try:
        if ep == "find_zero":
            # EvalPlus oracle (any real root, |poly(out)| <= atol) OR the canonical root itself:
            # 7/888 v0.1.10 inputs are ill-conditioned and the canonical root fails the pure residual test.
            return abs(_he_poly(*inp, out)) <= atol or _he_allclose(out, exp, atol), atol
        exact = out == exp
        if atol == 0 and _he_is_floats(exp):
            atol = 1e-6  # evalplus mutates atol for the rest of the task, too
        if not exact and atol != 0:
            if type(out) is not type(exp):
                return False, atol
            if isinstance(exp, (list, tuple)) and len(out) != len(exp):
                return False, atol
            return _he_allclose(out, exp, atol), atol
        return bool(exact), atol
    except Exception:
        return False, atol


def _he_run_worker(mode: str, meta: Dict[str, Any], src: str, timeout_s: int):
    nonce = os.urandom(16).hex()
    with tempfile.TemporaryDirectory(prefix=f"he_{mode}_") as td:
        td_p = Path(td)
        (td_p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (td_p / "src.py").write_text(src, encoding="utf-8")
        (td_p / "worker.py").write_text(HE_PLUS_GRADER, encoding="utf-8")
        out_p = td_p / f"result_{mode}.jsonl"
        timed_out = False
        try:
            subprocess.run(
                [sys.executable, "-I", str(td_p / "worker.py"), mode,
                 str(td_p / "meta.json"), str(td_p / "src.py"), str(out_p)],
                cwd=td, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=timeout_s, env={**os.environ, "HE_GRADER_NONCE": nonce},
            )
        except subprocess.TimeoutExpired:
            timed_out = True
        recs = []
        if out_p.exists():
            for ln in out_p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    r = json.loads(ln)
                except ValueError:
                    break  # torn final line after a kill
                if isinstance(r, dict) and r.pop("nonce", None) == nonce:
                    recs.append(r)
    return recs, timed_out


_HE_REF_CACHE: Dict[str, list] = {}
_HE_REF_LOCK = threading.Lock()


def _he_expected(task: Dict[str, Any]) -> list:
    tid = task["task_id"]
    with _HE_REF_LOCK:
        if tid in _HE_REF_CACHE:
            return _HE_REF_CACHE[tid]
    inputs = list(task.get("base_input") or []) + list(task.get("plus_input") or [])
    recs, timed_out = _he_run_worker(
        "ref", {"entry_point": task["entry_point"], "inputs": inputs},
        task["prompt"] + "\n" + task["canonical_solution"], timeout_s=300,
    )
    outs = {r["i"]: _he_dec(r["v"]) for r in recs if r.get("k") == "out"}
    if timed_out or len(outs) != len(inputs):
        raise RuntimeError(f"{tid}: canonical reference failed ({len(outs)}/{len(inputs)} outputs)")
    exp = [outs[i] for i in range(len(inputs))]
    with _HE_REF_LOCK:
        _HE_REF_CACHE[tid] = exp
    return exp


def grade_humaneval_plus(task: Dict[str, Any], code: str, timeout_s: int = 20) -> Tuple[bool, bool, str]:
    """Base = official HumanEval check(); plus = EvalPlus v0.1.10 base_input+plus_input vs canonical,
    compared in this (trusted) process with the official EvalPlus oracles."""
    full_code = normalize_humaneval_code(task, code)
    ok_syn, syn_err = check_syntax(full_code)
    if not ok_syn:
        return False, False, syn_err.lower()

    ep = task["entry_point"]
    n_base = len(task.get("base_input") or [])
    inputs = list(task.get("base_input") or []) + list(task.get("plus_input") or [])
    expected = _he_expected(task)
    atol = float(task.get("atol") or 0.0)

    recs, timed_out = _he_run_worker(
        "cand", {"entry_point": ep, "test": task["test"], "inputs": inputs}, full_code, timeout_s,
    )
    # Strict record order: load, base, then one out/exc per input in index order.
    if not recs or recs[0].get("k") != "load":
        return False, False, (f"timeout>{timeout_s}s" if timed_out else "worker_crash:no_result")
    if not recs[0]["ok"]:
        return False, False, recs[0]["err"]
    if len(recs) < 2 or recs[1].get("k") != "base":
        return False, False, (f"timeout>{timeout_s}s" if timed_out else "worker_crash:base")
    if not recs[1]["ok"]:
        return False, False, recs[1]["err"]

    def tag(i: int) -> str:
        return f"base_input[{i}]" if i < n_base else f"plus_input[{i - n_base}]"

    outs = recs[2:]
    for i in range(len(inputs)):
        if i >= len(outs):
            why = f"timeout>{timeout_s}s" if timed_out else "worker_crash"
            return True, False, f"plus_{why}:{tag(i)}"
        r = outs[i]
        if r.get("k") not in ("out", "exc") or r.get("i") != i:
            return True, False, f"plus_protocol_error:{tag(i)}"
        if r["k"] == "exc":
            return True, False, f"plus_exc:{tag(i)}:{r['err']}"
        try:
            got = _he_dec(r["v"])
        except Exception as e:
            return True, False, f"plus_decode:{tag(i)}:{type(e).__name__}"
        ok, atol = _he_match(ep, inputs[i], got, expected[i], atol)
        if not ok:
            return True, False, f"plus_mismatch:{tag(i)}"
    return True, True, "OK"


def solve_humaneval_task(
    base_url: str,
    model: str,
    task: Dict[str, Any],
    arm: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys_msg = (
        "You are an expert Python programmer. Complete the given Python function accurately, "
        "handling all edge cases cleanly. Output ONLY one complete, runnable ```python ... ``` block."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["prompt"]},
    ]
    if arm == "raw_base_low":
        r = chat_complete(base_url, model, msgs, temperature=0.0, max_tokens=2048, effort="low", seed=42)
    elif arm == "raw_base_high":
        r = chat_complete(base_url, model, msgs, temperature=0.0, max_tokens=2048, effort="high", seed=42)
    elif arm == "harness_budget_exec":
        r = chat_complete(
            base_url, model, msgs, temperature=HE_PRESET["temperature"], max_tokens=HE_PRESET["max_tokens"],
            effort=HE_PRESET["effort"], seed=HE_PRESET["seed"], reasoning_budget=HE_PRESET["budget"],
        )
    else:
        raise ValueError(arm)

    tot_toks = r["completion_tokens"]
    calls = 1
    truncated = r["finish_reason"] == "length"
    code = normalize_humaneval_code(task, extract_python_code(r["content"], entry_point=task["entry_point"]))
    repaired = False

    if arm == "harness_budget_exec":
        dt_ok, dt_passed, dt_err = run_humaneval_public_doctests(task, code)
        if not dt_ok:
            fix_prompt = build_repair_prompt(task["prompt"], code, dt_err, "doctest")
            r2 = chat_complete(
                base_url, model,
                [{"role": "system", "content": sys_msg}, {"role": "user", "content": fix_prompt}],
                temperature=HE_PRESET["temperature"], max_tokens=HE_PRESET["repair_max_tokens"],
                effort=HE_PRESET["repair_effort"], seed=HE_PRESET["repair_seed"],
                reasoning_budget=HE_PRESET["repair_budget"],
            )
            tot_toks += r2["completion_tokens"]
            calls += 1
            cand2 = normalize_humaneval_code(task, extract_python_code(r2["content"], entry_point=task["entry_point"]))
            dt_ok2, dt_passed2, _ = run_humaneval_public_doctests(task, cand2)
            if accept_repair(code, cand2, dt_ok2, dt_passed, dt_passed2):
                code = cand2
                repaired = True

    base_ok, plus_ok, err = grade_humaneval_plus(task, code)
    return {
        "task_id": task["task_id"],
        "base_passed": base_ok,
        "plus_passed": plus_ok,
        "grade": err,
        "truncated": truncated,
        "repaired": repaired,
        "llm_calls": calls,
        "total_tokens": tot_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_humaneval_suite(base_url: str, model: str, he_tasks: List[Dict[str, Any]], workers: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"benchmark": "evalplus/humanevalplus (v0.1.10)", "n_tasks": len(he_tasks), "arms": {}}
    for arm in ("raw_base_low", "raw_base_high", "harness_budget_exec"):
        t0 = time.perf_counter()
        recs: List[Optional[Dict[str, Any]]] = [None] * len(he_tasks)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fmap = {ex.submit(solve_humaneval_task, base_url, model, t, arm): i for i, t in enumerate(he_tasks)}
            for fut in concurrent.futures.as_completed(fmap):
                i = fmap[fut]
                recs[i] = fut.result()
                done += 1
                if done % 40 == 0 or done == len(he_tasks):
                    fin = [x for x in recs if x is not None]
                    bp = sum(x["base_passed"] for x in fin)
                    pp = sum(x["plus_passed"] for x in fin)
                    tr = sum(x["truncated"] for x in fin)
                    print(
                        f"  [HE+ {arm:19s}] {done:3d}/{len(he_tasks)} | "
                        f"HE={bp:3d}/{done} ({100.0*bp/done:5.1f}%) | "
                        f"HE+={pp:3d}/{done} ({100.0*pp/done:5.1f}%) | "
                        f"trunc={tr} | wall={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
        final_recs = [x for x in recs if x is not None]
        bp = sum(x["base_passed"] for x in final_recs)
        pp = sum(x["plus_passed"] for x in final_recs)
        out["arms"][arm] = {
            "base_passed": bp,
            "base_pct": round(100.0 * bp / len(final_recs), 2),
            "base_ci95": list(wilson_ci(bp, len(final_recs))),
            "plus_passed": pp,
            "plus_pct": round(100.0 * pp / len(final_recs), 2),
            "plus_ci95": list(wilson_ci(pp, len(final_recs))),
            "truncated_count": sum(x["truncated"] for x in final_recs),
            "repaired_count": sum(x["repaired"] for x in final_recs),
            "total_tokens": sum(x["total_tokens"] for x in final_recs),
            "wall_s": round(time.perf_counter() - t0, 1),
            "tasks": final_recs,
        }

    h_base = [int(x["base_passed"]) for x in out["arms"]["harness_budget_exec"]["tasks"]]
    h_plus = [int(x["plus_passed"]) for x in out["arms"]["harness_budget_exec"]["tasks"]]
    out["paired_comparisons"] = {}
    for ref in ("raw_base_high", "raw_base_low"):
        r_base = [int(x["base_passed"]) for x in out["arms"][ref]["tasks"]]
        r_plus = [int(x["plus_passed"]) for x in out["arms"][ref]["tasks"]]
        out["paired_comparisons"][f"harness_vs_{ref}"] = {
            "humaneval_base": paired_stats(r_base, h_base),
            "humaneval_plus": paired_stats(r_plus, h_plus),
        }
    return out


# =============================================================================
# BENCHMARK 2: Live Domain Knowledge & Systems Retention (N=20 × 2 arms)
# =============================================================================

DOMAIN_QA: List[Dict[str, Any]] = [
    # 10 Frontier ML / AI Systems questions grounded in 2026_frontier_ml_ai.md + ml_systems_auditing_playbook.md
    {
        "id": "ML01", "domain": "frontier_ml",
        "question": "In Training-Free Looped Transformers (arXiv:2605.23872), why is Eq. (16) strictly Order-1, what is the Curvature-Shift Tradeoff, and how does `per_pass_replay` compare to `snapshot_crop` for decode-time KV cache error?",
        "required_markers": ["order-1", "per_pass_replay", "snapshot_crop"],
    },
    {
        "id": "ML02", "domain": "frontier_ml",
        "question": "What is the exact contrastive logit formula used in LoopCD (Liu et al., arXiv:2610.02185) to amplify iterative refinement across loop depths?",
        "required_markers": ["loopcd", "2610.02185", "early"],
    },
    {
        "id": "ML03", "domain": "frontier_ml",
        "question": "How does Plato's Key (Hazy Research, Nov 2026) align factual representations across 12 base LLMs from eight families, what subspace dimension does it use, and roughly what share of dark memories does it recover?",
        "required_markers": ["procrustes", "256", "18%"],
    },
    {
        "id": "ML04", "domain": "frontier_ml",
        "question": "What are Marin Atlantic-CC v1.0's total token count, release date, and CC-licensed HuggingFace sample dataset name?",
        "required_markers": ["17.1", "atlantic-cc-sample", "281m"],
    },
    {
        "id": "ML05", "domain": "frontier_ml",
        "question": "What is the exact KV-cache memory formula for standard GQA/MHA in bytes, and how many bytes per trainable parameter does unsharded mixed-precision AdamW static training state require?",
        "required_markers": ["n_kv", "16", "adamw"],
    },
    {
        "id": "ML06", "domain": "frontier_ml",
        "question": "How does Dr. GRPO fix length bias relative to vanilla GRPO, and how does DeepSeek-V3's MLA reduce KV-cache VRAM?",
        "required_markers": ["length", "low-rank", "rope"],
    },
    {
        "id": "ML07", "domain": "frontier_ml",
        "question": "What is the bit-identical leak test for ML pipelines, and what are the three primary leakage types in our ML auditing taxonomy?",
        "required_markers": ["bit-for-bit", "split leakage", "preprocessing leakage"],
    },
    {
        "id": "ML08", "domain": "frontier_ml",
        "question": "In Inkling-2-Mini (`inkling2_loop`), what are the total parameters, experts per layer, hidden dimension, and the Windows/MinGW llama.cpp flag that prevents CPU_REPACK threadpool crashes?",
        "required_markers": ["26.07", "128", "--no-repack"],
    },
    {
        # Updated post-run to match corrected GHC summary in 2026_frontier_ml_ai.md
        # (historical stored run at commit 435ea1e used pre-correction markers).
        "id": "ML09", "domain": "frontier_ml",
        "question": "How do Grouped Hyper-Connections (GHC, Li et al., arXiv:2611.31350) expand residual interfaces across attention heads or FFN channels, and what training efficiency gain do they report over Pre-Norm?",
        "required_markers": ["parallel groups", "35%", "pre-norm"],
    },
    {
        "id": "ML10", "domain": "frontier_ml",
        "question": "Under the Roofline model, what is the ridge point definition and the batch-1 autoregressive LLM decode ceiling formula?",
        "required_markers": ["bandwidth", "active weight", "kv"],
    },
    # 10 Defensive macOS Kernel / Counter-Surveillance Forensics questions grounded in macos_kernel_detection_forensics.md
    {
        "id": "MAC01", "domain": "macos_forensics",
        "question": "How do Apple Silicon SPTM, TXM, KTRR, and PAC protect the XNU kernel against runtime code patching and ROP hijacking?",
        "required_markers": ["sptm", "txm", "ktrr"],
    },
    {
        "id": "MAC02", "domain": "macos_forensics",
        "question": "Which exact macOS SQLite databases store System and User TCC surveillance grants (Screen Recording, Microphone, Camera, Accessibility), and what column values indicate an allowed grant?",
        "required_markers": ["tcc.db", "kTCCServiceScreenCapture".lower(), "auth_value"],
    },
    {
        "id": "MAC03", "domain": "macos_forensics",
        "question": "Which Apple-signed native daemons can legitimately stream screen, audio, or remote desktop access without looking like third-party malware, and how do you audit them?",
        "required_markers": ["screensharingd", "ardagent", "airplayxpchelper"],
    },
    {
        "id": "MAC04", "domain": "macos_forensics",
        "question": "Why does polling `ps` or `lsof` miss short-lived or injected processes on macOS, and which built-in Apple Endpoint Security CLI streams kernel-backed exec, BTM, and TCC events?",
        "required_markers": ["eslogger", "endpoint security", "btm"],
    },
    {
        "id": "MAC05", "domain": "macos_forensics",
        "question": "What macOS commands verify SIP status and APFS Signed System Volume (SSV) Merkle sealing?",
        "required_markers": ["csrutil status", "authenticated-root", "diskutil"],
    },
    {
        "id": "MAC06", "domain": "macos_forensics",
        "question": "How do you enumerate modern macOS Background Task Management (BTM) persistence items, LaunchAgents/Daemons, and System Extensions?",
        "required_markers": ["sfltool dumpbtm", "launchdaemons", "systemextensionsctl"],
    },
    {
        "id": "MAC07", "domain": "macos_forensics",
        "question": "Which dangerous Mach-O code-signing entitlements enable dylib injection or debugger attachment even on signed binaries?",
        "required_markers": ["allow-dyld-environment-variables", "disable-library-validation", "get-task-allow"],
    },
    {
        "id": "MAC08", "domain": "macos_forensics",
        "question": "How can below-OS hardware capture (e.g., inline HDMI/USB-C capture dongles) bypass macOS software telemetry, and what command inspects attached display EDID/sink descriptors?",
        "required_markers": ["spdisplaysdatatype", "edid", "hdmi"],
    },
    {
        "id": "MAC09", "domain": "macos_forensics",
        "question": "Which macOS forensic artifacts and databases are prioritized when hunting zero-click spyware such as BlastDoor/WebKit exploits?",
        "required_markers": ["blastdoor", "netusage.sqlite", "diagnosticreports"],
    },
    {
        "id": "MAC10", "domain": "macos_forensics",
        "question": "What is the clean-room recovery procedure for a suspected deep macOS compromise on Apple Silicon using a trusted secondary Mac?",
        "required_markers": ["dfu", "ipsw", "apple configurator"],
    },
]


def run_domain_knowledge_suite(
    base_url: str,
    model: str,
    kb_dir: Path,
    src_dir: Path,
    workers: int,
) -> Dict[str, Any]:
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from rag_kb import BM25KnowledgeBase

    kb = BM25KnowledgeBase([kb_dir])
    out: Dict[str, Any] = {
        "benchmark": "Live Domain Knowledge & Systems Retention (Frontier ML + Defensive Systems)",
        "n_tasks": len(DOMAIN_QA),
        "kb_chunks": len(kb.chunks),
        "arms": {},
    }

    def eval_one(q: Dict[str, Any], arm: str) -> Dict[str, Any]:
        sys_msg = (
            "You are a concise, technically exact Principal ML & Systems Security Engineer. "
            "Answer directly with exact technical identifiers, formulas, commands, and file paths."
        )
        user_msg = q["question"]
        if arm == "harness_kb":
            hits = kb.search(q["question"], top_k=KB_PRESET["rag_top_k"], min_score=KB_PRESET["rag_min_score"])
            ctx = kb.format_hits(hits, max_chars=KB_PRESET["rag_max_chars"])
            user_msg = f"## Grounding Context\n{ctx}\n\n## Question\n{q['question']}"
        r = chat_complete(
            base_url, model,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
            temperature=KB_PRESET["temperature"], max_tokens=KB_PRESET["max_tokens"],
            effort=KB_PRESET["effort"], seed=KB_PRESET["seed"],
            reasoning_budget=KB_PRESET["budget"] if arm == "harness_kb" else None,
        )
        ans_low = (r["content"] or "").lower()
        hits_m = [m for m in q["required_markers"] if m.lower() in ans_low]
        passed = len(hits_m) >= 2  # strict >= 2/3 exact factual markers
        exact_all = len(hits_m) == len(q["required_markers"])
        return {
            "id": q["id"],
            "domain": q["domain"],
            "passed": passed,
            "exact_all_3": exact_all,
            "markers_hit": len(hits_m),
            "markers_total": len(q["required_markers"]),
            "tokens": r["completion_tokens"],
        }

    for arm in ("raw_base", "harness_kb"):
        t0 = time.perf_counter()
        recs: List[Optional[Dict[str, Any]]] = [None] * len(DOMAIN_QA)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            fmap = {ex.submit(eval_one, q, arm): i for i, q in enumerate(DOMAIN_QA)}
            for fut in concurrent.futures.as_completed(fmap):
                recs[fmap[fut]] = fut.result()
        fin = [x for x in recs if x is not None]
        n_pass = sum(x["passed"] for x in fin)
        n_all3 = sum(x["exact_all_3"] for x in fin)
        m_hit = sum(x["markers_hit"] for x in fin)
        m_tot = sum(x["markers_total"] for x in fin)
        print(
            f"  [KB-QA {arm:10s}] pass(>=2/3)={n_pass:2d}/{len(fin)} ({100.0*n_pass/len(fin):5.1f}%) | "
            f"exact(3/3)={n_all3:2d}/{len(fin)} | markers={m_hit}/{m_tot} ({100.0*m_hit/m_tot:5.1f}%) | "
            f"wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        out["arms"][arm] = {
            "passed": n_pass,
            "pass_pct": round(100.0 * n_pass / len(fin), 2),
            "pass_ci95": list(wilson_ci(n_pass, len(fin))),
            "exact_all_3": n_all3,
            "markers_hit": m_hit,
            "markers_total": m_tot,
            "marker_recall_pct": round(100.0 * m_hit / m_tot, 2),
            "wall_s": round(time.perf_counter() - t0, 1),
            "tasks": fin,
        }

    b_vec = [int(x["passed"]) for x in out["arms"]["raw_base"]["tasks"]]
    h_vec = [int(x["passed"]) for x in out["arms"]["harness_kb"]["tasks"]]
    out["paired_vs_raw_base"] = paired_stats(b_vec, h_vec)
    return out


# =============================================================================
# BENCHMARK 3: BigCodeBench-Hard v0.1.4 (N=100, Clean Single-Pass Budgeted High)
# =============================================================================

def normalize_bcb_code(task: Dict[str, Any], code: str) -> str:
    if not code or not code.strip():
        return ""
    full_code = code.strip()
    if "def task_func" not in full_code and "def task_func" in task.get("code_prompt", ""):
        indented = "\n".join(("    " + ln) if ln.strip() else "" for ln in full_code.splitlines())
        full_code = task["code_prompt"] + "\n" + indented
    return full_code


def check_bcb_import_smoke(code: str, timeout_s: int = 12) -> Tuple[bool, str]:
    """Pure syntax + module-import + callable(task_func) guard (ZERO hallucinated assertions)."""
    ok_syn, syn_err = check_syntax(code)
    if not ok_syn:
        return False, syn_err
    runner = build_import_smoke_script(code, "task_func")
    with tempfile.TemporaryDirectory(prefix="bcb_smoke_") as td:
        p = Path(td) / "smoke.py"
        p.write_text(runner, encoding="utf-8")
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutExpired (>{timeout_s}s)"
    if smoke_passed(proc.returncode, proc.stdout):
        return True, "OK"
    return False, ((proc.stderr + "\n" + proc.stdout).strip()[-1000:]
                   or f"rc={proc.returncode} without completion sentinel (early sys.exit?)")


def grade_bcb_official(task: Dict[str, Any], code: str, timeout_s: int = 30) -> Tuple[bool, str]:
    full_code = normalize_bcb_code(task, code)
    ok_syn, syn_err = check_syntax(full_code)
    if not ok_syn:
        return False, syn_err.lower()
    runner = (
        full_code
        + "\n\n# === OFFICIAL BIGCODEBENCH UNITTESTS ===\n"
        + task["test"]
        + "\n\nif __name__ == '__main__':\n"
        + "    import unittest\n"
        + "    unittest.main(verbosity=1)\n"
    )
    with tempfile.TemporaryDirectory(prefix="bcb_off_") as td:
        p = Path(td) / "test_task.py"
        p.write_text(runner, encoding="utf-8")
        env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
        try:
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s, env=env,
            )
        except subprocess.TimeoutExpired:
            return False, f"timeout>{timeout_s}s"
    if proc.returncode == 0:
        return True, "OK"
    err_lines = [ln.strip() for ln in (proc.stderr + "\n" + proc.stdout).splitlines() if ln.strip()]
    tail = err_lines[-1] if err_lines else f"rc={proc.returncode}"
    for ln in reversed(err_lines):
        if ln.startswith(("FAILED", "AssertionError", "TypeError", "ValueError", "AttributeError", "KeyError", "ModuleNotFoundError", "ImportError")):
            tail = ln
            break
    return False, tail[:160]


def solve_bcb_budget_high(base_url: str, model: str, task: Dict[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sys_msg = (
        "You are an expert Python engineer. Implement `task_func` with 100% precision following every "
        "detail in the docstring: exact imports, default arguments, return types and tuple order, "
        "DataFrame column/index names, dict keys, Matplotlib axis labels/titles, boundary/empty cases, "
        "and explicitly documented exceptions. Output ONLY one complete, runnable ```python ... ``` block."
    )
    msgs = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": task["complete_prompt"]},
    ]
    r = chat_complete(
        base_url, model, msgs,
        temperature=BCB_PRESET["temperature"], max_tokens=BCB_PRESET["max_tokens"],
        effort=BCB_PRESET["effort"], seed=BCB_PRESET["seed"], reasoning_budget=BCB_PRESET["budget"],
    )
    tot_toks = r["completion_tokens"]
    calls = 1
    code = normalize_bcb_code(task, extract_python_code(r["content"], entry_point="task_func"))
    repaired = False

    smoke_ok, smoke_err = check_bcb_import_smoke(code)
    if not smoke_ok:
        fix_prompt = build_repair_prompt(task["complete_prompt"], code, smoke_err, "import")
        r2 = chat_complete(
            base_url, model,
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": fix_prompt}],
            temperature=BCB_PRESET["temperature"], max_tokens=BCB_PRESET["repair_max_tokens"],
            effort=BCB_PRESET["repair_effort"], seed=BCB_PRESET["repair_seed"],
            reasoning_budget=BCB_PRESET["repair_budget"],
        )
        tot_toks += r2["completion_tokens"]
        calls += 1
        cand2 = normalize_bcb_code(task, extract_python_code(r2["content"], entry_point="task_func"))
        if check_bcb_import_smoke(cand2)[0] or check_syntax(cand2)[0]:
            code = cand2
            repaired = True

    passed, grade = grade_bcb_official(task, code)
    return {
        "task_id": task["task_id"],
        "passed": passed,
        "grade": grade,
        "truncated": r["finish_reason"] == "length",
        "repaired": repaired,
        "llm_calls": calls,
        "total_tokens": tot_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_bcb_suite(
    base_url: str,
    model: str,
    bcb_data: Path,
    baseline_json: Path,
    workers: int,
) -> Dict[str, Any]:
    rows = json.loads(bcb_data.read_text(encoding="utf-8"))
    by_id = {r["task_id"]: r for r in rows}
    base_d = json.loads(baseline_json.read_text(encoding="utf-8"))
    task_ids: List[str] = base_d["bcb_hard"]["task_ids"]
    raw_base_arm = base_d["bcb_hard"]["arms"]["raw_base"]
    raw_base_by_id = {t["task_id"]: t for t in raw_base_arm["tasks"]}
    tasks = [by_id[tid] for tid in task_ids]

    t0 = time.perf_counter()
    recs: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fmap = {ex.submit(solve_bcb_budget_high, base_url, model, t): i for i, t in enumerate(tasks)}
        for fut in concurrent.futures.as_completed(fmap):
            i = fmap[fut]
            recs[i] = fut.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                fin = [x for x in recs if x is not None]
                cp = sum(x["passed"] for x in fin)
                bp = sum(raw_base_by_id[x["task_id"]]["passed"] for x in fin)
                np_ = sum(1 for x in fin if x["passed"] and not raw_base_by_id[x["task_id"]]["passed"])
                nn_ = sum(1 for x in fin if not x["passed"] and raw_base_by_id[x["task_id"]]["passed"])
                print(
                    f"  [BCB-100] {done:3d}/{len(tasks)} | Harness={cp:2d}/{done} ({100.0*cp/done:5.1f}%) "
                    f"vs raw_base={bp:2d}/{done} ({100.0*bp/done:5.1f}%) | "
                    f"delta={100.0*(cp-bp)/done:+5.1f} pp (+{np_}/-{nn_}) | wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    fin = [x for x in recs if x is not None]
    cp = sum(x["passed"] for x in fin)
    b_vec = [int(raw_base_by_id[tid]["passed"]) for tid in task_ids]
    c_vec = [int(x["passed"]) for x in fin]
    return {
        "benchmark": "bigcode/bigcodebench-hard (v0.1.4)",
        "arm": "harness_budget_high",
        "n_tasks": len(tasks),
        "passed": cp,
        "pass_at_1_pct": round(100.0 * cp / len(tasks), 2),
        "pass_ci95": list(wilson_ci(cp, len(tasks))),
        "truncated_count": sum(x["truncated"] for x in fin),
        "repaired_count": sum(x["repaired"] for x in fin),
        "syntax_or_empty": sum(1 for x in fin if "syntax" in x["grade"] or "empty" in x["grade"]),
        "runtime_exceptions": sum(1 for x in fin if "errors=" in x["grade"]),
        "total_tokens": sum(x["total_tokens"] for x in fin),
        "wall_s": round(time.perf_counter() - t0, 1),
        "baseline_raw_base": {
            "passed": raw_base_arm["passed"],
            "total": raw_base_arm["total"],
            "pass_at_1_pct": raw_base_arm["pass_at_1_pct"],
            "wall_s": raw_base_arm["wall_s"],
        },
        "paired_vs_raw_base": paired_stats(b_vec, c_vec),
        "tasks": fin,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8089")
    p.add_argument("--model", default="inkling-2-mini-base")
    p.add_argument("--he-data", type=Path, required=True)
    p.add_argument("--bcb-data", type=Path, required=True)
    p.add_argument("--baseline-json", type=Path, required=True)
    p.add_argument("--kb-dir", type=Path, required=True)
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    he_tasks = json.loads(args.he_data.read_text(encoding="utf-8"))
    results: Dict[str, Any] = {
        "model": args.model,
        "workers": args.workers,
        "protocol": "Untouched Inkling-2-Mini-IQ4_NL + Sampler-Level Thinking Budget + Zero-Leakage Execution/KB Harness",
    }

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== [1/3] Live Domain Knowledge & Systems Retention (N=20 x 2 arms) ===", flush=True)
    results["domain_knowledge"] = run_domain_knowledge_suite(args.url, args.model, args.kb_dir, args.src_dir, args.workers)
    save()

    print("\n=== [2/3] Official HumanEval & HumanEval+ v0.1.10 (N=164 x 3 matched-budget arms) ===", flush=True)
    results["humaneval_plus"] = run_humaneval_suite(args.url, args.model, he_tasks, args.workers)
    save()

    print("\n=== [3/3] Powered BigCodeBench-Hard v0.1.4 (N=100 vs raw_base 35/100) ===", flush=True)
    results["bcb_hard"] = run_bcb_suite(args.url, args.model, args.bcb_data, args.baseline_json, args.workers)
    save()

    print("\n================ SOVEREIGN-HARNESS FINAL SUMMARY ================", flush=True)
    dk = results["domain_knowledge"]
    print(f"Domain Knowledge (N=20): raw_base={dk['arms']['raw_base']['passed']}/20 ({dk['arms']['raw_base']['pass_pct']}%) -> Harness+KB={dk['arms']['harness_kb']['passed']}/20 ({dk['arms']['harness_kb']['pass_pct']}%) | p={dk['paired_vs_raw_base']['mcnemar_exact_p']:.4g}", flush=True)
    he = results["humaneval_plus"]
    for a in ("raw_base_low", "raw_base_high", "harness_budget_exec"):
        d = he["arms"][a]
        print(f"HumanEval+ {a:19s}: HE={d['base_passed']}/164 ({d['base_pct']}%) | HE+={d['plus_passed']}/164 ({d['plus_pct']}%) | trunc={d['truncated_count']}", flush=True)
    print("HE+ paired:", json.dumps(he["paired_comparisons"]), flush=True)
    bcb = results["bcb_hard"]
    print(f"BigCodeBench-Hard (N=100): raw_base=35/100 -> Harness={bcb['passed']}/100 ({bcb['pass_at_1_pct']}%) | delta={bcb['paired_vs_raw_base']['diff_pp']:+.2f} pp | p={bcb['paired_vs_raw_base']['mcnemar_exact_p']:.4g}", flush=True)


if __name__ == "__main__":
    main()
