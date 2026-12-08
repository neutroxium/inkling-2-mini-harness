"""Execution-backed verification primitives shared by the harness and the benchmark suite.

Single source of truth (stdlib only) for:
- the sampler-level thinking-budget message and the per-benchmark decode presets,
- code extraction / syntax checking,
- zero-leakage public-doctest and import-smoke script builders + output parsers,
- bounded repair prompts and the repair acceptance rule,
- workspace test execution (pytest, falling back to unittest when pytest is absent).

`gh_release/benchmarks/run_sovereign_suite.py` and `gh_release/src/ml_harness.py` both import
from here so the interactive harness and the published benchmark arms cannot silently drift.
"""

from __future__ import annotations

import ast
import doctest
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BUDGET_MSG = "\nI have finalized my plan. Now I will output the complete, bug-free answer."

# Exact decode constants of the published benchmark arms (run_sovereign_suite.py).
PRESETS: Dict[str, Dict[str, Any]] = {
    "humaneval": {
        "effort": "high",
        "temperature": 0.0,
        "seed": 42,
        "budget": 1200,
        "max_tokens": 2048,
        "repair_budget": 600,
        "repair_max_tokens": 2048,
        "repair_effort": "medium",
        "repair_seed": 43,
        "verify": "doctest",
        "system": (
            "You are an expert Python programmer. Complete the given Python function accurately, "
            "handling all edge cases cleanly. Output ONLY one complete, runnable ```python ... ``` block."
        ),
    },
    "bcb": {
        "effort": "high",
        "temperature": 0.0,
        "seed": 42,
        "budget": 2200,
        "max_tokens": 4096,
        "repair_budget": 800,
        "repair_max_tokens": 3072,
        "repair_effort": "low",
        "repair_seed": 43,
        "verify": "import",
        "system": (
            "You are an expert Python engineer. Implement `task_func` with 100% precision following every "
            "detail in the docstring: exact imports, default arguments, return types and tuple order, "
            "DataFrame column/index names, dict keys, Matplotlib axis labels/titles, boundary/empty cases, "
            "and explicitly documented exceptions. Output ONLY one complete, runnable ```python ... ``` block."
        ),
    },
    "kb": {
        "effort": "low",
        "temperature": 0.0,
        "seed": 42,
        "budget": 500,
        "max_tokens": 1024,
        "rag_top_k": 2,
        "rag_min_score": 0.5,
        "rag_max_chars": 2600,
        "verify": None,
        "system": (
            "You are a concise, technically exact Principal ML & Systems Security Engineer. "
            "Answer directly with exact technical identifiers, formulas, commands, and file paths."
        ),
    },
}


# ---------------------------------------------------------------------------
# Code extraction & syntax
# ---------------------------------------------------------------------------
_FENCE_OPEN_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+#.\-]*)[^\n`]*\n")
_PY_FENCE_LANGS = frozenset({"", "python", "py", "python3", "py3"})
# ast.parse can raise more than SyntaxError on adversarial text: NUL bytes (ValueError on <3.12),
# deep nesting (RecursionError/MemoryError), lone surrogates (UnicodeEncodeError).
_PARSE_ERRORS = (SyntaxError, ValueError, RecursionError, MemoryError, UnicodeEncodeError)


def _fenced_blocks(text: str) -> List[Tuple[str, str, bool, int, int]]:
    """Sequential fence scan -> [(lang, body, closed, start, end)].

    A closing fence is consumed together with its block, so it can never be re-read as the opener of a
    phantom block (the old `findall` treated the "```\n" closing a ```bash block as an unlabeled Python fence).
    """
    out: List[Tuple[str, str, bool, int, int]] = []
    pos = 0
    text = text or ""
    while True:
        m = _FENCE_OPEN_RE.search(text, pos)
        if not m:
            return out
        end = text.find("```", m.end())
        if end == -1:
            out.append((m.group(1).lower(), text[m.end():], False, m.start(), len(text)))
            return out
        out.append((m.group(1).lower(), text[m.end():end], True, m.start(), end + 3))
        pos = end + 3


def extract_python_code(text: str, entry_point: Optional[str] = None) -> str:
    text = text or ""
    fences = _fenced_blocks(text)
    py = [f for f in fences if f[0] in _PY_FENCE_LANGS]
    blocks = [f[1] for f in py if f[2]]
    if blocks:
        if entry_point:
            ep_blocks = [b for b in blocks if f"def {entry_point}" in b]
            if ep_blocks:
                return ep_blocks[-1].strip()
        return max(blocks, key=len).strip()
    if py:  # unterminated ```python block (truncated answer)
        return py[-1][1].strip()
    # No Python fence: drop non-Python fenced blocks (```bash, ```json, ...) before the bare-code fallback.
    for _, _, _, a, b in reversed(fences):
        text = text[:a] + "\n" + text[b:]
    m = re.search(r"(?:^|\n)((?:import |from |def ).*)", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def check_syntax(code: str) -> Tuple[bool, str]:
    if not code or not code.strip():
        return False, "empty_solution"
    try:
        ast.parse(code)
        return True, "OK"
    except SyntaxError as exc:
        return False, f"SyntaxError: line {exc.lineno}: {exc.msg}"
    except _PARSE_ERRORS as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:200]}"


def infer_entry_point(text: str) -> Optional[str]:
    """Return the LAST top-level `def name(` in `text` (HumanEval-style helpers come first)."""
    if not text:
        return None
    try:
        tree = ast.parse(text)
        names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if names:
            return names[-1]
    except _PARSE_ERRORS:
        pass
    names = re.findall(r"^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", text, flags=re.M)
    return names[-1] if names else None


def looks_like_code_answer(text: str) -> bool:
    """True when an answer carries Python code worth executing (fenced block or top-level def)."""
    if not text:
        return False
    if any(f[0] in _PY_FENCE_LANGS for f in _fenced_blocks(text)):
        return True
    return bool(re.search(r"^(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(", text, flags=re.M))


# ---------------------------------------------------------------------------
# Public doctest guard (zero-leakage: examples come ONLY from the user-visible spec)
# ---------------------------------------------------------------------------
_DOCSTRING_CLOSE_RE = re.compile(r"(?:^|\n)[ \t]*(?:\"\"\"|''')[ \t]*$")


def _doctest_examples(spec: str) -> list:
    parser = doctest.DocTestParser()
    try:
        return parser.get_examples(spec or "")
    except ValueError:
        # Chat specs wrap code in ``` fences whose less-indented closing fence makes the parser
        # reject the whole text; retry on the extracted code. (Benchmark prompts never hit this.)
        try:
            return parser.get_examples(extract_python_code(spec or ""))
        except ValueError:
            return []


def public_examples(spec: str, limit: int = 8, trim_quotes: bool = False) -> List[Tuple[str, str]]:
    """(source, want) pairs from the spec's doctests that are pure eval-parsable expressions.

    Default mirrors the benchmark arm exactly: the first `limit` non-empty examples are taken, then
    those whose source or want is not a Python expression are skipped. NOTE: DocTestParser folds a
    docstring's closing triple-quote line into the LAST example's `want`, so in benchmark-parity mode
    that example is silently skipped. `trim_quotes=True` (used by the interactive harness) strips
    that closing-quote line so the last example is checked too.
    """
    examples = [ex for ex in _doctest_examples(spec) if ex.source.strip() and ex.want.strip()]
    out: List[Tuple[str, str]] = []
    for ex in examples[:limit]:
        src = ex.source.strip()
        want = ex.want.strip()
        if trim_quotes:
            want = _DOCSTRING_CLOSE_RE.sub("", want).strip()
            if not want:
                continue
        try:
            node = ast.parse(src, mode="eval").body
            ast.parse(want, mode="eval")
        except _PARSE_ERRORS:
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            continue  # `>>> print(x)` evaluates to None; its `want` is captured stdout, not a value
        out.append((src, want))
    return out


def build_doctest_script(spec: str, code: str, entry_point: str, limit: int = 8, trim_quotes: bool = False) -> str:
    """Self-contained script: load candidate, run public examples, print one `__DT__{json}` line.

    Candidate stdout (module-level prints and prints inside the entry point) is swallowed with
    `contextlib.redirect_stdout(io.StringIO())` so it can never clip or forge the `__DT__` record.
    """
    lines = [
        "import contextlib as _dt_ctx, io as _dt_io, json as _dt_json, os as _dt_os",
        "_passed = 0",
        "_errors = []",
        "with _dt_ctx.redirect_stdout(_dt_io.StringIO()):",
        f"    exec(compile({code!r}, '<candidate>', 'exec'), globals())",
        f"assert callable({entry_point}), 'entry_point not callable'",
    ]
    for src, want in public_examples(spec, limit=limit, trim_quotes=trim_quotes):
        label = repr(f"Example {src} -> expected {want}")
        lines.append(
            "try:\n"
            "    with _dt_ctx.redirect_stdout(_dt_io.StringIO()):\n"
            f"        _got = {src}\n"
            f"    _exp = {want}\n"
            "    if isinstance(_exp, float) and isinstance(_got, (int, float)):\n"
            "        assert abs(_got - _exp) <= 1e-2, f'got {_got!r}, expected {_exp!r}'\n"
            "    else:\n"
            "        assert _got == _exp, f'got {_got!r}, expected {_exp!r}'\n"
            "    _passed += 1\n"
            "except Exception as _e:\n"
            f"    _errors.append({label} + ': ' + type(_e).__name__ + ': ' + str(_e))"
        )
    lines.append("print('__DT__' + _dt_json.dumps({'passed': _passed, 'errors': _errors}), flush=True)")
    # Hard exit right after the record: candidate atexit handlers / finalizers / threads can never
    # print a later (forged) `__DT__` line that `parse_doctest_output` would prefer.
    lines.append("_dt_os._exit(0)")
    return "\n".join(lines) + "\n"


def parse_doctest_output(stdout: str, returncode: int, stderr: str = "") -> Tuple[bool, int, str]:
    """-> (ok, n_passed, error_text). The LAST `__DT__` record wins."""
    recs = re.findall(r"__DT__(\{.*\})", stdout or "")
    if not recs:
        return False, 0, ((stderr or "") + "\n" + (stdout or "")).strip()[-1000:]
    try:
        res = json.loads(recs[-1])
    except json.JSONDecodeError:
        return False, 0, ((stderr or "") + "\n" + (stdout or "")).strip()[-1000:]
    errs = res.get("errors") or []
    return (len(errs) == 0 and returncode == 0), int(res.get("passed") or 0), "\n".join(errs)[:1200]


SMOKE_SENTINEL = "__SMOKE_OK__"


def build_import_smoke_script(code: str, entry_point: Optional[str], as_main: bool = True) -> str:
    """Syntax + module-import + callable(entry_point) guard (zero hallucinated assertions).

    `as_main=True` runs the candidate as `__main__` (benchmark arm). `as_main=False` executes it under a
    non-main `__name__` so `if __name__ == "__main__":` demo blocks (input(), servers, CLIs) are not
    triggered by the interactive harness. Both print `SMOKE_SENTINEL` only after every check ran, so a
    `sys.exit(0)` inside the candidate cannot fake a pass: judge with `smoke_passed(rc, stdout)`.
    """
    tail = f"\nassert callable({entry_point}), '{entry_point} not callable'\n" if entry_point else "\n"
    if as_main:
        return code + tail + f"print({SMOKE_SENTINEL!r}, flush=True)\n"
    return (
        "import contextlib as _sm_ctx, io as _sm_io, os as _sm_os, sys as _sm_sys\n"
        "_cand_ns = {'__name__': '__candidate__'}\n"
        "with _sm_ctx.redirect_stdout(_sm_io.StringIO()):  # candidate prints cannot forge the sentinel\n"
        f"    exec(compile({code!r}, '<candidate>', 'exec'), _cand_ns)\n"
        + (f"assert callable(_cand_ns.get({entry_point!r})), '{entry_point} not callable'\n" if entry_point else "")
        + f"_sm_sys.__stdout__.write({SMOKE_SENTINEL!r} + '\\n'); _sm_sys.__stdout__.flush(); _sm_os._exit(0)\n"
    )


def smoke_passed(returncode: int, stdout: str) -> bool:
    """Import-smoke verdict: clean exit AND the completion sentinel printed on its own line."""
    return returncode == 0 and SMOKE_SENTINEL in (stdout or "").splitlines()


# ---------------------------------------------------------------------------
# Repair
# ---------------------------------------------------------------------------
def build_repair_prompt(spec: str, code: str, err: str, kind: str) -> str:
    """Bounded one-shot repair prompt. `kind` in {doctest, import, tests}."""
    if kind == "doctest":
        return (
            f"### Function Specification\n{spec}\n\n"
            f"### Current Implementation\n```python\n{code}\n```\n\n"
            f"### Public Docstring Example Failure\n```\n{err}\n```\n\n"
            "Fix the bug cleanly and output ONLY the complete corrected ```python ... ``` block."
        )
    if kind == "import":
        return (
            f"### Specification\n{spec}\n\n"
            f"### Current Code\n```python\n{code}\n```\n\n"
            f"### Syntax / Import Error\n```\n{err}\n```\n\n"
            "Fix the syntax/import error and output ONLY the complete runnable ```python ... ``` block."
        )
    if kind == "tests":
        return (
            f"### Task\n{spec}\n\n"
            + (f"### Your Current Answer\n{code}\n\n" if code else "")
            + f"### Workspace Test Failure\n```\n{err}\n```\n\n"
            "Fix the root cause in the workspace files (use `read_file` / `edit_file`), do NOT modify the tests, "
            "then give a concise final summary of the fix."
        )
    raise ValueError(f"unknown repair kind: {kind!r}")


def accept_repair(code: str, cand: str, ok2: bool, passed1: int, passed2: int) -> bool:
    """Accept a repaired candidate only if it parses AND (passes, strictly improves, or the original did not parse)."""
    return bool(check_syntax(cand)[0] and (ok2 or passed2 > passed1 or not check_syntax(code)[0]))


# ---------------------------------------------------------------------------
# Workspace tests
# ---------------------------------------------------------------------------
def _has_pytest(python_exe: str, cwd: Path) -> bool:
    try:
        proc = subprocess.run(
            [python_exe, "-c", "import pytest"],
            cwd=str(cwd), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_pytest(
    target: Path | str,
    cwd: Path | str,
    timeout_s: int = 180,
    python_exe: Optional[str] = None,
) -> Tuple[bool, str]:
    """Run pytest on `target` (falls back to `unittest` when pytest is unavailable).

    -> (passed, "<runner> rc=<code>\\n<output tail>"). NOT sandboxed: callers must confine `target`.
    """
    py = python_exe or sys.executable
    cwd_p = Path(cwd).resolve()
    tgt = Path(target)
    if not tgt.is_absolute():
        tgt = (cwd_p / tgt).resolve()
    if not tgt.exists():
        return False, f"missing rc=2\nverify target does not exist: {tgt}"

    if _has_pytest(py, cwd_p):
        runner = "pytest"
        cmd = [py, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", str(tgt)]
    else:
        runner = "unittest"
        if tgt.is_dir():
            cmd = [py, "-m", "unittest", "discover", "-s", str(tgt), "-t", str(tgt), "-p", "test*.py"]
        else:
            cmd = [py, "-m", "unittest", "discover", "-s", str(tgt.parent), "-t", str(tgt.parent), "-p", tgt.name]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(
            cmd, cwd=str(cwd_p), stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout_s, env=env,
        )
    except subprocess.TimeoutExpired:
        return False, f"{runner} timeout>{timeout_s}s"
    except OSError as exc:  # missing interpreter / cwd (FileNotFoundError, NotADirectoryError, ...)
        return False, f"{runner} rc=127\ncannot launch {py!r}: {type(exc).__name__}: {exc}"
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, f"{runner} rc={proc.returncode}\n{out[-1500:]}"


def split_python_exec_output(obs: str) -> Tuple[int, str, str]:
    """Parse `AuditToolkit._python_exec` output -> (returncode, stdout, stderr)."""
    m = re.match(r"exit_code=(-?\d+)", obs or "")
    if not m:
        return 1, "", obs or ""
    rc = int(m.group(1))
    body = obs[m.end():]
    stdout, stderr = "", ""
    if "\nSTDOUT:\n" in body:
        after = body.split("\nSTDOUT:\n", 1)[1]
        if "\nSTDERR:\n" in after:
            stdout, stderr = after.split("\nSTDERR:\n", 1)
        else:
            stdout = after
    elif "\nSTDERR:\n" in body:
        stderr = body.split("\nSTDERR:\n", 1)[1]
    return rc, stdout, stderr
