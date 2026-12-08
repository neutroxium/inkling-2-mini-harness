"""Lightweight zero-dependency BM25 knowledge retriever for ML/AI & Systems Auditing."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

TOKEN_RE = re.compile(r"[a-z0-9_.\-]+")
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "can", "you", "your", "our", "all",
    "any", "into", "when", "what", "how", "why", "who", "its", "use", "using",
    "used", "than", "then", "also", "only", "over", "each", "more", "most",
    "such", "will", "should", "must", "may", "might", "could", "would", "about",
}


def tokenize(text: str) -> List[str]:
    """Lowercase BM25 tokens; hyphenated terms also emit their parts (`kv-cache` -> kv-cache, kv, cache)."""
    out: List[str] = []
    for raw_t in TOKEN_RE.findall(text.lower()):
        t = raw_t.strip("._-")
        if len(t) > 1 and t not in STOPWORDS:
            out.append(t)
        if "-" in t:
            for sub in t.split("-"):
                sub = sub.strip("._")
                if len(sub) > 1 and sub not in STOPWORDS and sub != t:
                    out.append(sub)
    return out


@dataclass
class Chunk:
    source: str
    heading: str
    text: str
    tokens: List[str]


def chunk_markdown(path: Path, max_chars: int = 1200) -> List[Chunk]:
    try:
        # utf-8-sig: a leading BOM would otherwise hide the first `#` heading.
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    max_chars = max(1, int(max_chars))
    overlap = min(150, max_chars // 4)  # 150 at the default; always < max_chars so the window advances

    sections: List[Tuple[str, str]] = []
    cur_heading = path.name
    buf: List[str] = []

    in_fence = False
    for line in raw.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
        elif not in_fence and line.startswith("#"):
            if buf:
                sections.append((cur_heading, "\n".join(buf).strip()))
                buf = []
            cur_heading = line.lstrip("#").strip() or path.name
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        sections.append((cur_heading, "\n".join(buf).strip()))

    chunks: List[Chunk] = []
    rel = path.name
    for heading, body in sections:
        if not body:
            continue
        if len(body) <= max_chars:
            toks = tokenize(f"{rel} {heading} {body}")
            if toks:
                chunks.append(Chunk(source=rel, heading=heading, text=body, tokens=toks))
        else:
            start = 0
            part = 1
            while start < len(body):
                piece = body[start : start + max_chars].strip()
                if piece:
                    toks = tokenize(f"{rel} {heading} {piece}")
                    if toks:
                        chunks.append(
                            Chunk(source=rel, heading=f"{heading} (part {part})", text=piece, tokens=toks)
                        )
                start += max_chars - overlap
                part += 1
    return chunks


class BM25KnowledgeBase:
    def __init__(self, paths: Iterable[Path] = ()):
        self.paths: List[Path] = []
        self.chunks: List[Chunk] = []
        self.df: dict[str, int] = {}
        self.avgdl: float = 1.0
        # resolved, case-normalized path -> (st_mtime_ns, st_size) at index time; chunks kept per file
        self._indexed_files: Dict[str, Tuple[int, int]] = {}
        self._file_chunks: Dict[str, List[Chunk]] = {}
        for p in paths:
            self.add_path(p)
        self.rebuild_index()

    @staticmethod
    def _sig(fp: Path) -> Optional[Tuple[int, int]]:
        try:
            st = fp.stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    def _index_file(self, fp: Path) -> int:
        """Chunk one file once per (mtime_ns, size) version: unchanged re-adds are no-ops, a modified file
        has its old chunks replaced (dedup by resolved, case-normalized path)."""
        try:
            key = os.path.normcase(str(fp.resolve()))
        except (OSError, RuntimeError):
            return 0
        sig = self._sig(fp)
        if sig is None:
            return 0
        if self._indexed_files.get(key) == sig:
            return 0
        old = self._file_chunks.pop(key, None)
        if old:
            drop = {id(c) for c in old}
            self.chunks = [c for c in self.chunks if id(c) not in drop]
        self._indexed_files[key] = sig
        cs = chunk_markdown(fp)
        self._file_chunks[key] = cs
        self.chunks.extend(cs)
        return len(cs)

    @staticmethod
    def _under(p: Path, root: Path) -> bool:
        try:
            rp = p.resolve()
        except (OSError, RuntimeError):
            return False
        return rp == root or root in rp.parents

    def add_path(self, path: Path) -> int:
        """Index a file or directory; re-adding (or overlapping) paths never double-indexes chunks."""
        path = Path(path).resolve()
        added = 0
        exts = {".md", ".txt", ".rst", ".py", ".yaml", ".yml", ".json"}
        if path.is_file():
            if path not in self.paths:
                self.paths.append(path)
            added += self._index_file(path)
        elif path.is_dir():
            if path not in self.paths:
                self.paths.append(path)
            skip = {".git", ".venv", "__pycache__", "node_modules", "build"}
            for root, dirs, files in os.walk(path):
                # Never follow symlinks / junctions whose target escapes the added root.
                dirs[:] = [d for d in dirs if d not in skip and self._under(Path(root) / d, path)]
                for fn in sorted(files):
                    fp = Path(root) / fn
                    if fp.suffix.lower() not in exts or not self._under(fp, path):
                        continue
                    try:
                        if not fp.is_file() or fp.stat().st_size > 512_000:
                            continue
                    except OSError:
                        continue
                    added += self._index_file(fp)
        self.rebuild_index()
        return added

    def rebuild_index(self) -> None:
        self.df = {}
        total_len = 0
        for c in self.chunks:
            total_len += len(c.tokens)
            for tok in set(c.tokens):
                self.df[tok] = self.df.get(tok, 0) + 1
        self.avgdl = (total_len / len(self.chunks)) if self.chunks else 1.0

    def search(self, query: str, top_k: int = 3, min_score: float = 0.8) -> List[Tuple[float, Chunk]]:
        q_toks = tokenize(query)
        if not q_toks or not self.chunks:
            return []

        n_docs = len(self.chunks)
        k1 = 1.5
        b = 0.75
        scored: List[Tuple[float, Chunk]] = []

        for c in self.chunks:
            dl = len(c.tokens)
            tf_map: dict[str, int] = {}
            for t in c.tokens:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self.df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * dl / self.avgdl)
                score += idf * (tf * (k1 + 1.0) / denom)
            if score >= min_score:
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def format_hits(self, hits: List[Tuple[float, Chunk]], max_chars: int = 2400) -> str:
        if not hits:
            return ""
        out = []
        used = 0
        for score, c in hits:
            block = f"[{c.source} :: {c.heading} | score={score:.2f}]\n{c.text}"
            if used + len(block) > max_chars and out:
                break
            out.append(block)
            used += len(block)
        return "\n\n---\n\n".join(out)
