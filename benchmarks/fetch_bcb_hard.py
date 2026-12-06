"""Fetch official bigcode/bigcodebench-hard v0.1.4 into benchmarks/bcb_hard_v014.json."""

import json
import urllib.request
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "bcb_hard_v014.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

rows = []
offset = 0
page = 100
while True:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset=bigcode/bigcodebench-hard&config=default&split=v0.1.4&offset={offset}&length={page}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "bcb-fetcher/1.0"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    batch = [r["row"] for r in data.get("rows", [])]
    if not batch:
        break
    rows.extend(batch)
    offset += len(batch)
    if len(batch) < page:
        break

OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")
lib_counts = Counter()
for r in rows:
    libs = r.get("libs") or []
    if isinstance(libs, str):
        try:
            libs = json.loads(libs.replace("'", '"'))
        except Exception:
            libs = [libs]
    for lb in libs:
        lib_counts[lb] += 1

print(f"Downloaded {len(rows)} tasks -> {OUT} ({OUT.stat().st_size/1e6:.2f} MB)")
print("Top 25 libs:", lib_counts.most_common(25))
