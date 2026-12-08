#!/usr/bin/env python3
"""Fetch official EvalPlus HumanEval+ v0.1.10 (N=164) into benchmarks/humaneval_plus_v0110.json.

Source: the EvalPlus GitHub release asset `HumanEvalPlus.jsonl.gz` (the same URL `evalplus.data`
downloads from). Stdlib only (urllib + gzip). The output is a JSON list of task dicts with the fields
`run_sovereign_suite.py --he-data` expects: task_id, prompt, entry_point, canonical_solution, test,
base_input, plus_input, atol.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

VERSION = "v0.1.10"
URL = f"https://github.com/evalplus/humanevalplus_release/releases/download/{VERSION}/HumanEvalPlus.jsonl.gz"
OUT = Path(__file__).resolve().parent / "humaneval_plus_v0110.json"
N_TASKS = 164
REQUIRED = ("task_id", "prompt", "entry_point", "canonical_solution", "test", "base_input", "plus_input")
MAX_GZ_BYTES = 64 * 1024 * 1024  # the real asset is a few MB; refuse anything absurd


def parse_jsonl_gz(blob: bytes) -> list[dict]:
    """Decode + validate the release asset. Raises ValueError on any structural problem."""
    text = gzip.decompress(blob).decode("utf-8")
    rows: list[dict] = []
    for ln_no, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {ln_no}: expected a JSON object, got {type(row).__name__}")
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            raise ValueError(f"line {ln_no} ({row.get('task_id')}): missing fields {missing}")
        if not isinstance(row["base_input"], list) or not isinstance(row["plus_input"], list):
            raise ValueError(f"{row['task_id']}: base_input/plus_input must be lists")
        row.setdefault("atol", 0)
        rows.append(row)
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task_id in release asset")
    return rows


def fetch_humaneval_plus(out_path: Path = OUT, url: str = URL, expect_n: int = N_TASKS) -> list[dict]:
    out_path = Path(out_path)
    req = urllib.request.Request(url, headers={"User-Agent": "humaneval-plus-fetcher/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        blob = resp.read(MAX_GZ_BYTES + 1)
    if len(blob) > MAX_GZ_BYTES:
        raise ValueError(f"download exceeds {MAX_GZ_BYTES} bytes; refusing")
    rows = parse_jsonl_gz(blob)
    if expect_n and len(rows) != expect_n:
        raise ValueError(f"expected {expect_n} tasks, got {len(rows)}")
    rows.sort(key=lambda r: int(str(r["task_id"]).rsplit("/", 1)[-1]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(rows), encoding="utf-8")
    tmp.replace(out_path)  # never leave a half-written dataset behind
    print(f"sha256(HumanEvalPlus.jsonl.gz) = {hashlib.sha256(blob).hexdigest()}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--url", default=URL)
    args = ap.parse_args()
    rows = fetch_humaneval_plus(args.out, args.url)
    n_base = sum(len(r["base_input"]) for r in rows)
    n_plus = sum(len(r["plus_input"]) for r in rows)
    print(f"Downloaded {len(rows)} HumanEval+ {VERSION} tasks -> {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB; {n_base} base_input + {n_plus} plus_input)")


if __name__ == "__main__":
    main()
