#!/usr/bin/env python3
"""
Quantitative macOS Counter-Surveillance KB Retrieval Evaluation (20-query suite).

Evaluates `BM25KnowledgeBase` over the full `src/knowledge/` corpus (all 4 files,
64 chunks) so cross-corpus distractors (ML/AI, math/scaling, auditing playbook)
compete alongside `macos_kernel_detection_forensics.md`.

Metrics reported:
  - Recall@1, Recall@3, Recall@5
  - MRR@5 (Mean Reciprocal Rank at cutoff 5)
  - Source@1 accuracy (macos KB vs. cross-corpus distractors)
  - Per-query and aggregate latency (ms)
  - Per-domain breakdown across all 9 macOS counter-surveillance domains

Saves JSON output to `benchmarks/results/macos_kb_eval.json`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
SRC_DIR = ROOT_DIR / "src"
KB_DIR = SRC_DIR / "knowledge"
DEFAULT_OUT = SCRIPT_DIR / "results" / "macos_kb_eval.json"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_kb import BM25KnowledgeBase  # noqa: E402

MACOS_SOURCE = "macos_kernel_detection_forensics.md"

# ---------------------------------------------------------------------------
# 20-Query Evaluation Suite (Ground-Truth Qrels Verified Against KB Chunks)
# ---------------------------------------------------------------------------
EVAL_QUERIES: List[Dict[str, Any]] = [
    # 1. XNU / SPTM / PAC / SIP / SSV
    {
        "id": "Q01",
        "domain": "xnu_hardware_integrity",
        "query": "How does XNU separate Mach IPC, BSD POSIX auditing, and IOKit driver communication inside the kernel, and why are third-party drivers moved to DriverKit?",
        "relevant_headings": [
            "XNU Hybrid Kernel Layers (Mach, BSD, IOKit, libkern) (part 1)",
        ],
    },
    {
        "id": "Q02",
        "domain": "xnu_hardware_integrity",
        "query": "How do SPTM, TXM, KTRR, and ARM64 Pointer Authentication Codes protect the Apple Silicon kernel from code patching and ROP hijacking?",
        "relevant_headings": [
            "Apple Silicon Hardware Security Mitigations (M1\u2013M4+ Architecture) (part 1)",
            "Apple Silicon Hardware Security Mitigations (M1\u2013M4+ Architecture) (part 2)",
        ],
    },
    {
        "id": "Q03",
        "domain": "xnu_hardware_integrity",
        "query": "How do I verify System Integrity Protection and the APFS Signed System Volume Merkle seal on a Mac, and what flags indicate weakened protections?",
        "relevant_headings": [
            "System Integrity Protection (SIP), SSV, AMFI & Sandbox (part 1)",
        ],
    },
    # 2. Code Signing / Entitlements / Dyld Hijacking
    {
        "id": "Q04",
        "domain": "codesign_dyld",
        "query": "Which dangerous Mach-O code-signing entitlements allow dylib proxying, unsigned JIT memory, or debugger attachment on signed macOS apps?",
        "relevant_headings": [
            "Auditing Mach-O Signatures & Entitlements (part 1)",
            "Auditing Mach-O Signatures & Entitlements (part 2)",
        ],
    },
    {
        "id": "Q05",
        "domain": "codesign_dyld",
        "query": "What macOS CLI commands verify deep strict Mach-O code signatures, Team IDs, CDHashes, Gatekeeper assessment, and notarization tickets on an app bundle?",
        "relevant_headings": [
            "Auditing Mach-O Signatures & Entitlements (part 1)",
        ],
    },
    {
        "id": "Q06",
        "domain": "codesign_dyld",
        "query": "How do I detect DYLD_INSERT_LIBRARIES environment injection, weak dylib hijacking, and argv[0] process masquerading or unlinked fileless execution?",
        "relevant_headings": [
            "Runtime Dyld, Electron & Process Injection Indicators",
        ],
    },
    # 3. ESF / eslogger
    {
        "id": "Q07",
        "domain": "esf_telemetry",
        "query": "How do I stream live kernel-backed process execution, BTM persistence, and TCC modification events using Apple's built-in eslogger CLI?",
        "relevant_headings": [
            "Endpoint Security Framework (`ESF`) & `eslogger` (part 1)",
        ],
    },
    {
        "id": "Q08",
        "domain": "esf_telemetry",
        "query": "Which Endpoint Security Framework notify events detect task_for_pid memory dumping, runtime code-signature invalidation, and remote thread injection?",
        "relevant_headings": [
            "Endpoint Security Framework (`ESF`) & `eslogger` (part 2)",
        ],
    },
    # 4. TCC.db Surveillance Grants
    {
        "id": "Q09",
        "domain": "tcc_surveillance",
        "query": "Where are the system and user TCC.db SQLite databases located on macOS, and how do I run a read-only SQLite audit query for allowed privacy grants?",
        "relevant_headings": [
            "TCC (Transparency, Consent, and Control) \u2014 Camera, Mic, Screen & File Surveillance Audit (part 1)",
        ],
    },
    {
        "id": "Q10",
        "domain": "tcc_surveillance",
        "query": "Which high-risk kTCCService permissions enable silent screen capture or Full Disk Access, and what Unified Logging query checks historical camera and microphone activation?",
        "relevant_headings": [
            "TCC (Transparency, Consent, and Control) \u2014 Camera, Mic, Screen & File Surveillance Audit (part 2)",
        ],
    },
    # 5. Persistence (sfltool dumpbtm, MDM/Root CA MITM, Authorization Plugins)
    {
        "id": "Q11",
        "domain": "persistence_mitm",
        "query": "What is the authoritative macOS 13+ command to dump all registered Background Task Management LaunchAgents, LaunchDaemons, Login Items, and SMAppService helpers?",
        "relevant_headings": [
            "4. Exhaustive macOS Persistence Enumeration Checklist (part 1)",
        ],
    },
    {
        "id": "Q12",
        "domain": "persistence_mitm",
        "query": "How do I audit rogue MDM configuration profiles, silent PPPC payloads, and custom Root CA certificates trusted in System Keychain for HTTPS MITM interception?",
        "relevant_headings": [
            "4. Exhaustive macOS Persistence Enumeration Checklist (part 2)",
            "Blind Spot 3: MDM, Configuration Profiles & Account-Level Takeover",
        ],
    },
    {
        "id": "Q13",
        "domain": "persistence_mitm",
        "query": "Where do macOS Authorization Plugins, PAM modules, LoginHooks, emond rules, and virtual CoreMediaIO camera plugins live for persistence auditing?",
        "relevant_headings": [
            "4. Exhaustive macOS Persistence Enumeration Checklist (part 3)",
        ],
    },
    # 6. Signed Apple Daemon Blind Spots (screensharingd / ARDAgent)
    {
        "id": "Q14",
        "domain": "signed_daemon_blindspots",
        "query": "Why do unsigned-binary scanners miss covert screen sharing on macOS, and how do I audit screensharingd, ARDAgent, AirPlayXPCHelper, and Remote Login?",
        "relevant_headings": [
            "Blind Spot 1: Living Off Signed Apple Daemons & Trusted Apps (part 1)",
            "Blind Spot 1: Living Off Signed Apple Daemons & Trusted Apps (part 2)",
        ],
    },
    # 7. Egress-Layer Monitoring (LuLu / Little Snitch / Router Flows / Network)
    {
        "id": "Q15",
        "domain": "egress_network_monitoring",
        "query": "Why is process-list polling insufficient to catch continuous screen mirroring or audio exfiltration, and how should LuLu, Little Snitch, and router flow monitoring be combined?",
        "relevant_headings": [
            "Blind Spot 2: Process-List Polling vs. Egress-Flow & Kernel-Event Detection (part 1)",
            "Blind Spot 2: Process-List Polling vs. Egress-Flow & Kernel-Event Detection (part 2)",
        ],
    },
    {
        "id": "Q16",
        "domain": "egress_network_monitoring",
        "query": "How do I audit active macOS sockets, DNS resolvers, WPAD or PAC proxy hijacking, and hidden pfctl redirect rules forwarding traffic to a local MITM proxy?",
        "relevant_headings": [
            "5. Network, DNS & Traffic Surveillance Auditing",
        ],
    },
    # 8. Below-OS Capture Dongles & Hypervisor Boundaries
    {
        "id": "Q17",
        "domain": "below_os_boundaries",
        "query": "Why can't XNU or ESF detect inline HDMI or USB-C capture dongles and hypervisor host-side screen capture, and what system_profiler command audits display and Thunderbolt topology?",
        "relevant_headings": [
            "Blind Spot 4: Below-the-OS Physical, Peripheral & Hypervisor Boundaries",
        ],
    },
    # 9. Zero-Click Spyware Forensics (BlastDoor, netusage.sqlite, Amnesty MVT, DFU Recovery)
    {
        "id": "Q18",
        "domain": "zeroclick_forensics_recovery",
        "query": "Which DiagnosticReports crash targets such as BlastDoor, IMTranscoderAgent, WebKit, ImageIO, and CoreAudio signal potential zero-click spyware exploitation?",
        "relevant_headings": [
            "High-Value Zero-Click & Implant Forensic Artifacts (part 1)",
        ],
    },
    {
        "id": "Q19",
        "domain": "zeroclick_forensics_recovery",
        "query": "How does netusage.sqlite reveal network exfiltration from a deleted binary, and how is Amnesty Tech MVT used to scan linked iPhone backups for spyware IOCs?",
        "relevant_headings": [
            "High-Value Zero-Click & Implant Forensic Artifacts (part 2)",
            "High-Value Zero-Click & Implant Forensic Artifacts (part 3)",
        ],
    },
    {
        "id": "Q20",
        "domain": "zeroclick_forensics_recovery",
        "query": "Once a Mac compromise is confirmed, what containment, clean-device credential rotation, and full Apple Configurator DFU Restore recovery steps should be taken?",
        "relevant_headings": [
            "7. Structured Triage Playbook (Read-Only Non-Destructive Audit Order) (part 2)",
        ],
    },
]


def evaluate(kb_dir: Path, top_k: int = 5, min_score: float = 0.8) -> Dict[str, Any]:
    t_idx0 = time.perf_counter()
    kb = BM25KnowledgeBase([kb_dir])
    index_ms = (time.perf_counter() - t_idx0) * 1000.0

    # Verify all declared relevant headings actually exist in the indexed corpus
    indexed_macos_headings: Set[str] = {
        c.heading for c in kb.chunks if c.source == MACOS_SOURCE
    }
    missing_qrels = []
    for item in EVAL_QUERIES:
        for h in item["relevant_headings"]:
            if h not in indexed_macos_headings:
                missing_qrels.append((item["id"], h))
    if missing_qrels:
        raise ValueError(f"Qrel headings missing from KB index: {missing_qrels}")

    source_counts = dict(sorted(Counter(c.source for c in kb.chunks).items()))

    results: List[Dict[str, Any]] = []
    domain_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "r1": 0, "r3": 0, "r5": 0, "rr_sum": 0.0}
    )

    latencies_ms: List[float] = []
    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    src1_hits = 0
    rr_sum = 0.0

    for item in EVAL_QUERIES:
        rel_set = set(item["relevant_headings"])
        t0 = time.perf_counter()
        hits = kb.search(item["query"], top_k=top_k, min_score=min_score)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved = []
        first_rel_rank: int | None = None
        for rank, (score, chunk) in enumerate(hits, start=1):
            is_rel = chunk.source == MACOS_SOURCE and chunk.heading in rel_set
            if is_rel and first_rel_rank is None:
                first_rel_rank = rank
            retrieved.append(
                {
                    "rank": rank,
                    "source": chunk.source,
                    "heading": chunk.heading,
                    "score": round(score, 4),
                    "relevant": is_rel,
                }
            )

        hit_at_1 = first_rel_rank == 1
        hit_at_3 = first_rel_rank is not None and first_rel_rank <= 3
        hit_at_5 = first_rel_rank is not None and first_rel_rank <= 5
        rr_at_5 = (1.0 / first_rel_rank) if hit_at_5 and first_rel_rank is not None else 0.0
        src_at_1 = bool(retrieved) and retrieved[0]["source"] == MACOS_SOURCE

        r1_hits += int(hit_at_1)
        r3_hits += int(hit_at_3)
        r5_hits += int(hit_at_5)
        src1_hits += int(src_at_1)
        rr_sum += rr_at_5

        ds = domain_stats[item["domain"]]
        ds["n"] += 1
        ds["r1"] += int(hit_at_1)
        ds["r3"] += int(hit_at_3)
        ds["r5"] += int(hit_at_5)
        ds["rr_sum"] += rr_at_5

        results.append(
            {
                "id": item["id"],
                "domain": item["domain"],
                "query": item["query"],
                "relevant_headings": item["relevant_headings"],
                "first_relevant_rank": first_rel_rank,
                "hit_at_1": hit_at_1,
                "hit_at_3": hit_at_3,
                "hit_at_5": hit_at_5,
                "reciprocal_rank_at_5": round(rr_at_5, 4),
                "source_at_1_macos": src_at_1,
                "latency_ms": round(elapsed_ms, 4),
                "top_hits": retrieved,
            }
        )

    n = len(EVAL_QUERIES)
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, max(0, int(round(0.95 * len(sorted_lat))) - 1))

    per_domain_summary = {}
    for dom, st in domain_stats.items():
        dn = st["n"]
        per_domain_summary[dom] = {
            "queries": dn,
            "recall_at_1": round(st["r1"] / dn, 4),
            "recall_at_3": round(st["r3"] / dn, 4),
            "recall_at_5": round(st["r5"] / dn, 4),
            "mrr_at_5": round(st["rr_sum"] / dn, 4),
        }

    return {
        "benchmark": "macos_counter_surveillance_kb_retrieval",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "retriever": "BM25KnowledgeBase (src/rag_kb.py)",
        "parameters": {
            "top_k": top_k,
            "min_score": min_score,
            "k1": 1.5,
            "b": 0.75,
        },
        "corpus": {
            "knowledge_dir": str(kb_dir.relative_to(ROOT_DIR)).replace("\\", "/"),
            "total_chunks": len(kb.chunks),
            "chunks_by_source": source_counts,
            "index_build_ms": round(index_ms, 4),
        },
        "summary": {
            "num_queries": n,
            "recall_at_1": round(r1_hits / n, 4),
            "recall_at_3": round(r3_hits / n, 4),
            "recall_at_5": round(r5_hits / n, 4),
            "mrr_at_5": round(rr_sum / n, 4),
            "source_accuracy_at_1": round(src1_hits / n, 4),
            "hits_at_1": r1_hits,
            "hits_at_3": r3_hits,
            "hits_at_5": r5_hits,
            "latency_ms": {
                "mean": round(statistics.mean(latencies_ms), 4),
                "median": round(statistics.median(latencies_ms), 4),
                "p95": round(sorted_lat[p95_idx], 4),
                "min": round(min(latencies_ms), 4),
                "max": round(max(latencies_ms), 4),
                "total": round(sum(latencies_ms), 4),
            },
        },
        "per_domain": per_domain_summary,
        "queries": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25KnowledgeBase on 20 macOS counter-surveillance queries.")
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR, help="Path to knowledge base directory.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Path to write JSON evaluation results.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval cutoff (default: 5).")
    parser.add_argument("--min-score", type=float, default=0.8, help="BM25 min_score threshold (default: 0.8).")
    args = parser.parse_args()

    report = evaluate(args.kb_dir, top_k=args.top_k, min_score=args.min_score)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    s = report["summary"]
    c = report["corpus"]
    print(f"macOS Counter-Surveillance KB Retrieval Eval ({s['num_queries']} queries / {c['total_chunks']} chunks)")
    print("-" * 78)
    print(
        f"Recall@1: {s['recall_at_1']:.4f} ({s['hits_at_1']}/{s['num_queries']}) | "
        f"Recall@3: {s['recall_at_3']:.4f} ({s['hits_at_3']}/{s['num_queries']}) | "
        f"Recall@5: {s['recall_at_5']:.4f} ({s['hits_at_5']}/{s['num_queries']}) | "
        f"MRR@5: {s['mrr_at_5']:.4f}"
    )
    print(
        f"Source@1 (macOS KB): {s['source_accuracy_at_1']:.4f} | "
        f"Latency mean={s['latency_ms']['mean']:.3f} ms, median={s['latency_ms']['median']:.3f} ms, "
        f"p95={s['latency_ms']['p95']:.3f} ms (index={c['index_build_ms']:.3f} ms)"
    )
    print("-" * 78)
    for q in report["queries"]:
        top1 = q["top_hits"][0]["heading"] if q["top_hits"] else "<none>"
        top1_score = q["top_hits"][0]["score"] if q["top_hits"] else 0.0
        rk = q["first_relevant_rank"]
        status = f"rank={rk}" if rk is not None else "MISS"
        print(f"  {q['id']} [{status:6s}] ({q['latency_ms']:.3f} ms) top1={top1_score:6.2f} :: {top1[:62]}")
    print(f"\nSaved JSON report to: {args.out}")


if __name__ == "__main__":
    main()
