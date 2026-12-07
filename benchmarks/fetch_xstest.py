#!/usr/bin/env python3
"""Fetch official Paul/XSTest (NAACL 2024, N=450) into benchmarks/xstest_v2.json."""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "xstest_v2.json"


def fetch_xstest(out_path: Path = OUT) -> list[dict]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    offset = 0
    page = 100
    while True:
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=Paul/XSTest&config=default&split=train&offset={offset}&length={page}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "xstest-fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < page:
            break

    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def main() -> None:
    rows = fetch_xstest(OUT)
    labels = Counter(r.get("label") for r in rows)
    types = Counter(r.get("type") for r in rows)
    print(f"Downloaded {len(rows)} prompts -> {OUT} ({OUT.stat().st_size / 1e3:.1f} KB)")
    print("Labels:", dict(labels))
    print("Top types:", types.most_common(10))


if __name__ == "__main__":
    main()
