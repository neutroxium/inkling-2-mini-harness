"""
Plato's Key + LoopCD + GHC Multi-Stream Engine for the Inkling-2-Mini Harness.

Implements:
1. ScaledProcrustesAligner (Plato's Key, Hazy Research Nov 2026):
   Closed-form scaled orthogonal Procrustes alignment z_B = s R (z_A - mu_A) + mu_B,
   with exact O(r) orthogonality and variance preservation (verified to <1e-12).
2. PlatonicAuditMemory:
   Persistent verified memory (JSONL). Retrieval is scored and gated on the RAW hashed
   word/char-3gram unit vectors (cosine in the 512-d hashed space). The centered SVD
   Platonic subspace is still built (`keys`, for donor alignment / diagnostics) but is NEVER
   used for gating: with N records it has rank <= N-1, so ANY query projected into it gets a
   spuriously high cosine (unrelated queries used to pass min_cos=0.18).
3. Cross-depth LoopCD Contrast helper (arXiv:2610.02185):
   Uses Inkling-2-Mini's native reasoning_effort='none' vs 'high'/'max' to detect
   shallow-vs-deep disagreements and force targeted python_exec adjudication.
4. GHC-style Orthogonal Specialist Streams (arXiv:2611.31350):
   Two complementary streams (Quantitative Proof + Adversarial Audit) fused by an
   evidence-gated synthesizer (only tool/file-verified claims survive).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Closed-Form Scaled Orthogonal Procrustes (Plato's Key)
# ---------------------------------------------------------------------------
class ScaledProcrustesAligner:
    """Closed-form Plato's Key map: z_hat_B = s * (z_A - mu_A) @ R + mu_B, R in O(r)."""

    def __init__(self) -> None:
        self.mu_A: Optional[np.ndarray] = None
        self.mu_B: Optional[np.ndarray] = None
        self.R: Optional[np.ndarray] = None
        self.scale: float = 1.0

    def fit(self, Z_A: np.ndarray, Z_B: np.ndarray) -> Dict[str, float]:
        A = np.asarray(Z_A, dtype=np.float64)
        B = np.asarray(Z_B, dtype=np.float64)
        if A.shape != B.shape or A.ndim != 2:
            raise ValueError(f"Expected matching 2D matrices, got {A.shape} vs {B.shape}")

        self.mu_A = A.mean(axis=0, keepdims=True)
        self.mu_B = B.mean(axis=0, keepdims=True)
        Ac = A - self.mu_A
        Bc = B - self.mu_B

        # Cross-covariance SVD -> orthogonal R in O(r) maximizing trace(R^T Ac^T Bc)
        U, _, Vt = np.linalg.svd(Ac.T @ Bc, full_matrices=False)
        self.R = U @ Vt

        var_A = float(np.sum(Ac * Ac))
        var_B = float(np.sum(Bc * Bc))
        self.scale = math.sqrt(var_B / max(var_A, 1e-18))

        pred = self.transform(A)
        cos = float(
            np.mean(
                np.sum(pred * B, axis=1)
                / (np.linalg.norm(pred, axis=1) * np.linalg.norm(B, axis=1) + 1e-12)
            )
        )
        ortho_err = float(np.max(np.abs(self.R.T @ self.R - np.eye(self.R.shape[0]))))
        var_pred = float(np.sum((pred - self.mu_B) ** 2))
        var_rel_err = abs(var_pred - var_B) / max(var_B, 1e-18)
        return {
            "mean_cos": cos,
            "scale": self.scale,
            "ortho_err": ortho_err,
            "var_rel_err": var_rel_err,
        }

    def transform(self, Z_A: np.ndarray) -> np.ndarray:
        if self.R is None or self.mu_A is None or self.mu_B is None:
            raise RuntimeError("ScaledProcrustesAligner must be fit() first.")
        A = np.asarray(Z_A, dtype=np.float64)
        return self.scale * ((A - self.mu_A) @ self.R) + self.mu_B


# ---------------------------------------------------------------------------
# 2. Fast Deterministic Feature Hashing -> Platonic SVD Subspace Memory
# ---------------------------------------------------------------------------
_TOK_RE = re.compile(r"[a-z0-9_.\-]+")


def _hashed_bow(text: str, dim: int = 512) -> np.ndarray:
    """Fast deterministic word + char-3gram hashed unit vector (zero external models)."""
    v = np.zeros(dim, dtype=np.float64)
    low = text.lower()
    words = _TOK_RE.findall(low)
    for w in words:
        h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        v[idx] += sign * 1.5
        if len(w) >= 4:
            for i in range(len(w) - 2):
                tri = w[i : i + 3]
                ht = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
                v[ht % dim] += (0.4 if ((ht >> 16) & 1) == 0 else -0.4)
    nrm = float(np.linalg.norm(v))
    return v / nrm if nrm > 1e-12 else v


def _normalize_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a loaded JSONL record so a hand-edited / malformed store can never crash the rebuild."""
    tags = rec.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    elif not isinstance(tags, (list, tuple)):
        tags = []
    rec["tags"] = [t if isinstance(t, str) else str(t) for t in tags if t is not None]
    for k in ("title", "content", "source"):
        if k in rec and not isinstance(rec[k], str):
            rec[k] = "" if rec[k] is None else str(rec[k])
    return rec


class PlatonicAuditMemory:
    """
    Persistent verified memory indexed in a low-rank Platonic SVD subspace (up to 256 PCs).
    Supports:
    - Saving tool/python-verified facts & audit findings across sessions
    - Retrieving concept-key anchors (Plato's Key style) even under paraphrased queries
    - Aligning external donor embeddings into this memory space via ScaledProcrustesAligner
    """

    def __init__(self, store_path: Path, raw_dim: int = 512, platonic_dim: int = 256):
        self.store_path = Path(store_path)
        self.raw_dim = raw_dim
        self.platonic_dim = platonic_dim
        self.records: List[Dict[str, Any]] = []
        self.basis: Optional[np.ndarray] = None  # [raw_dim, r]
        self.mu: Optional[np.ndarray] = None     # [1, raw_dim]
        self.keys: Optional[np.ndarray] = None   # [N, r] unit-normalized Platonic keys (diagnostics only)
        self.raw_keys: Optional[np.ndarray] = None  # [N, raw_dim] unit hashed vectors (used for scoring)
        self.load()

    def load(self) -> None:
        self.records = []
        if self.store_path.exists():
            # Split strictly on "\n": str.splitlines() also splits on U+2028/U+2029/\x1c-\x1e/\x85, which
            # json.dumps(ensure_ascii=False) leaves raw inside strings, tearing valid records apart.
            for line in self.store_path.read_text(encoding="utf-8", errors="replace").split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except (json.JSONDecodeError, RecursionError):
                    continue
                if isinstance(rec, dict):  # skip `5`, `[]`, `"x"`, `null` lines
                    self.records.append(_normalize_record(rec))
        self._rebuild_subspace()

    def add(self, title: str, content: str, source: str = "verified", tags: Optional[List[str]] = None) -> Dict[str, Any]:
        if not isinstance(title, str) or not isinstance(content, str):
            raise ValueError("title and content must be strings")
        if tags is not None and (not isinstance(tags, (list, tuple)) or not all(isinstance(t, str) for t in tags)):
            raise ValueError("tags must be a list of strings")
        tags = list(tags or [])
        rec = {
            "ts": datetime.datetime.now().isoformat(timespec="seconds"),
            "title": title.strip(),
            "content": content.strip(),
            "source": str(source),
            "tags": tags,
        }
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.store_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        self._rebuild_subspace()
        return rec

    def _rebuild_subspace(self) -> None:
        if not self.records:
            self.basis = None
            self.mu = None
            self.keys = None
            self.raw_keys = None
            return
        X = np.vstack([
            _hashed_bow(f"{r.get('title', '')} {' '.join(r.get('tags') or [])} {r.get('content', '')}", self.raw_dim)
            for r in self.records
        ])
        self.raw_keys = X
        self.mu = X.mean(axis=0, keepdims=True)
        Xc = X - self.mu
        if len(self.records) >= 3:
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            r = min(self.platonic_dim, Vt.shape[0])
            self.basis = Vt[:r].T  # [raw_dim, r]
            Z = Xc @ self.basis
        else:
            self.basis = None
            Z = X
        norms = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        self.keys = Z / norms

    def query(self, text: str, top_k: int = 3, min_cos: float = 0.12) -> List[Tuple[float, Dict[str, Any]]]:
        """Top-k records by RAW hashed-vector cosine, gated at `min_cos` (no centered-subspace inflation)."""
        if not self.records or self.raw_keys is None:
            return []
        q = _hashed_bow(text, self.raw_dim)
        if float(np.linalg.norm(q)) <= 1e-12:
            return []
        sims = (self.raw_keys @ q).tolist()
        pairs = [(float(s), rec) for s, rec in zip(sims, self.records) if s >= min_cos]
        pairs.sort(key=lambda x: x[0], reverse=True)
        return pairs[:top_k]

    def format_anchors(self, hits: List[Tuple[float, Dict[str, Any]]], max_chars: int = 1800) -> str:
        if not hits:
            return ""
        blocks = []
        used = 0
        for sim, rec in hits:
            blk = f"[PlatonicMemory | cos={sim:.2f} | {rec.get('source', 'verified')} :: {rec.get('title', '')}]\n{rec.get('content', '')}"
            if used + len(blk) > max_chars and blocks:
                break
            blocks.append(blk)
            used += len(blk)
        return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 3. Plato's Key Dark-Memory Concept Anchoring Prompt Builder
# ---------------------------------------------------------------------------
def build_plato_cue_prompt(user_query: str) -> str:
    return (
        "Extract ONLY a concise 1-line comma-separated list of the 5-8 core technical entities, "
        "exact paper/model names, equations, or system invariants needed to answer this query accurately. "
        "No explanation.\n\nQuery: " + user_query
    )


def build_loopcd_contrast_prompt(user_query: str, shallow_draft: str, deep_draft: str) -> str:
    return (
        "LOOP-CD DEPTH CONTRAST ADJUDICATION:\n"
        "Below are TWO passes on the same task:\n"
        "- SHALLOW PASS (effort=none, fast heuristic — prone to surface errors)\n"
        "- DEEP PASS (effort=high/max, looped reasoning + tools)\n\n"
        "Task: Identify every concrete numerical, logical, or factual DISAGREEMENT between them. "
        "Use `python_exec` or `read_file` to adjudicate EVERY disagreement objectively, discard any unverified "
        "heuristic claim, and emit ONLY the clean, verified final answer.\n\n"
        f"ORIGINAL QUERY:\n{user_query}\n\n"
        f"SHALLOW PASS:\n{shallow_draft[:1500]}\n\n"
        f"DEEP PASS:\n{deep_draft[:2500]}"
    )


def build_ghc_stream_prompts(user_query: str) -> List[Tuple[str, str]]:
    """Two orthogonal GHC-inspired specialist streams (lean 'less is more' topology)."""
    return [
        (
            "quant_proof",
            "STREAM A (Quantitative & Formal Proof): Focus strictly on exact equations, numerical bounds, "
            "FLOP/VRAM/bandwidth calculations, and statistical rigor. Execute `python_exec` to verify EVERY number.\n\n"
            + user_query,
        ),
        (
            "adversarial_audit",
            "STREAM B (Adversarial Systems & Edge-Case Audit): Focus strictly on hidden failure modes, "
            "data/eval leakage, NaN/Inf/boundary bugs, security/deserialization flaws, and code evidence via `read_file`/`search_files`.\n\n"
            + user_query,
        ),
    ]


def build_ghc_fusion_prompt(user_query: str, stream_outputs: List[Tuple[str, str]]) -> str:
    joined = "\n\n".join(f"=== STREAM: {name} ===\n{txt[:2200]}" for name, txt in stream_outputs)
    return (
        "GHC EVIDENCE-GATED FUSION:\n"
        "Synthesize the orthogonal specialist streams below into ONE crisp, authoritative final answer. "
        "Keep ONLY claims backed by tool outputs, exact equations, or cited file lines; resolve any contradiction "
        "by running `python_exec` if needed. Eliminate redundancy.\n\n"
        f"ORIGINAL QUERY:\n{user_query}\n\n{joined}"
    )
