#!/usr/bin/env python3
"""
Weight-Space Programming (WSP) Studio for Inkling-2-Mini (GGUF v3 LoRA Compiler & Algebra).

Zero-CU, pure-NumPy weight-space toolchain:
1. Read & write valid GGUF v3 LoRA adapters (`inkling2_loop`) loadable live by llama-server (`--lora-scaled`).
2. Profile per-layer & per-expert weight-space geometry (spectral norms, top outlier MoE experts, cross-layer subspace rank).
3. Operators:
   - `profile`: compute per-layer and per-expert norms and concatenated output-space SVD
   - `verify`: verify bit-exact tensor round trip and cross-layer output-space cosine
   - `slice`: compile Attn-only, MLP/MoE-only, layer-range, depth-tapered (`--taper-sigma`),
     or top-K highest-norm MoE expert (`--top-k-experts`) sub-adapters
   - `compose`: combine two GGUF LoRA adapters by projecting the second adapter's output basis
     onto the orthogonal complement (I - U_1 U_1^T) of the first adapter's numerically non-null
     output basis (SVD, s > tol * s_max), with exact rank/alpha re-scaling so the composed adapter's
     effective delta equals  f(a1,r1) B1 A1 + add_scale * f(a2,r2) B2_orth A2,  where f(a,r)=a/r
     (llama.cpp `alpha ? scale*alpha/rank : scale`).
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

SCALAR_FMT = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
_INT_TYPES = {0, 1, 2, 3, 4, 5, 10, 11}
_FLOAT_TYPES = {6, 12}
_NP_TO_GGUF = {
    np.dtype(np.uint8): 0, np.dtype(np.int8): 1, np.dtype(np.uint16): 2, np.dtype(np.int16): 3,
    np.dtype(np.uint32): 4, np.dtype(np.int32): 5, np.dtype(np.float32): 6, np.dtype(np.bool_): 7,
    np.dtype(np.uint64): 10, np.dtype(np.int64): 11, np.dtype(np.float64): 12,
}


class GGUFInt(int):
    """int that remembers its on-disk GGUF scalar type (e.g. 4=uint32) for lossless round-trips."""

    def __new__(cls, value: int, gguf_type: int):
        obj = super().__new__(cls, value)
        obj.gguf_type = int(gguf_type)
        return obj


class GGUFFloat(float):
    """float that remembers its on-disk GGUF scalar type (6=float32, 12=float64)."""

    def __new__(cls, value: float, gguf_type: int):
        obj = super().__new__(cls, value)
        obj.gguf_type = int(gguf_type)
        return obj


class GGUFArray(list):
    """list that remembers its GGUF element type (so empty / homogeneous arrays round-trip exactly)."""

    def __init__(self, items, elem_type: int):
        super().__init__(items)
        self.elem_type = int(elem_type)


MAX_GGUF_STR = 1 << 20        # 1 MiB per key / tensor name / string value
MAX_GGUF_ARRAY = 1 << 24      # 16M elements per KV array
MAX_GGUF_COUNT = 1 << 20      # tensors / KV pairs per file
MAX_GGUF_DIMS = 8


def _rd(f, fmt: str):
    n = struct.calcsize(fmt)
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("Truncated GGUF file (unexpected end of header)")
    return struct.unpack(fmt, raw)[0]


def _rstr(f) -> str:
    n = _rd(f, "<Q")
    if n > MAX_GGUF_STR:
        raise ValueError(f"GGUF string length {n} exceeds limit {MAX_GGUF_STR}")
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("Truncated GGUF file (string runs past end of file)")
    return raw.decode("utf-8", "replace")


def _check_alignment(align: Any) -> int:
    if isinstance(align, bool) or not isinstance(align, int) or align < 1 or (align & (align - 1)):
        raise ValueError(f"general.alignment must be a power-of-two integer >= 1, got {align!r}")
    return int(align)


def _require_finite(tensors: Dict[str, np.ndarray], what: str) -> None:
    bad = sorted(k for k, v in tensors.items() if not np.all(np.isfinite(v)))
    if bad:
        raise ValueError(f"{what}: non-finite (NaN/Inf) values in {len(bad)} tensor(s), e.g. {bad[:3]}")


_ATTN_RE = re.compile(r"(?:^|\.)attn_(?:q|k|v|qkv|o|output|out|q_a|q_b|kv_a_mqa|kv_b)(?:\.|$)")


def is_attention_target(target: str) -> bool:
    """attn_q / attn_k / attn_v / attn_qkv / attn_output (incl. `.weight` suffixes) are attention, not MLP."""
    return bool(_ATTN_RE.search(target))


def _rval(f, t: int):
    if t in SCALAR_FMT:
        v = _rd(f, SCALAR_FMT[t])
        if t in _INT_TYPES:
            return GGUFInt(v, t)
        if t in _FLOAT_TYPES:
            return GGUFFloat(v, t)
        return v
    if t == 8:
        return _rstr(f)
    if t == 9:
        et = _rd(f, "<I")
        n = _rd(f, "<Q")
        if n > MAX_GGUF_ARRAY:
            raise ValueError(f"GGUF array length {n} exceeds limit {MAX_GGUF_ARRAY}")
        if et == 9:
            raise ValueError("Nested GGUF arrays are not supported")
        return GGUFArray([_rval(f, et) for _ in range(n)], et)
    raise ValueError(f"Unsupported GGUF KV type {t}")


def _wstr(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _wval(buf: bytearray, v: Any) -> int:
    """Return GGUF type code and append encoded payload (without type tag).

    Preserves the original on-disk type for values read by `load_gguf_lora` (GGUFInt/GGUFFloat)
    and for explicit numpy scalars (np.uint32, np.float64, ...); plain Python values fall back to
    int32/uint64/int64 and float32.
    """
    explicit_t = getattr(v, "gguf_type", None)
    if explicit_t is None and isinstance(v, np.generic):
        explicit_t = _NP_TO_GGUF.get(np.dtype(type(v)))
        if explicit_t is None:
            raise TypeError(f"Unsupported numpy GGUF KV scalar type: {type(v)}")
    if explicit_t is not None and explicit_t in SCALAR_FMT:
        if explicit_t == 7:
            val: Any = bool(v)
        elif explicit_t in _FLOAT_TYPES:
            val = float(v)
        else:
            val = int(v)
        buf.extend(struct.pack(SCALAR_FMT[explicit_t], val))
        return int(explicit_t)
    if isinstance(v, str):
        _wstr(buf, v)
        return 8
    if isinstance(v, bool):
        buf.extend(struct.pack("<?", v))
        return 7
    if isinstance(v, int):
        if -2147483648 <= v <= 2147483647:
            buf.extend(struct.pack("<i", v))
            return 5
        if 0 <= v < (1 << 64):
            buf.extend(struct.pack("<Q", v))
            return 10
        buf.extend(struct.pack("<q", v))
        return 11
    if isinstance(v, float):
        buf.extend(struct.pack("<f", v))
        return 6
    raise TypeError(f"Unsupported GGUF KV scalar type: {type(v)}")


def _wkv(buf: bytearray, k: str, v: Any) -> None:
    _wstr(buf, k)
    if isinstance(v, (list, tuple)):
        buf.extend(struct.pack("<I", 9))
        if not v:
            buf.extend(struct.pack("<IQ", int(getattr(v, "elem_type", 8)), 0))
            return
        elem_t = getattr(v, "elem_type", None)
        if elem_t is not None and elem_t in SCALAR_FMT:
            v = [GGUFFloat(x, elem_t) if elem_t in _FLOAT_TYPES else
                 (bool(x) if elem_t == 7 else GGUFInt(x, elem_t)) for x in v]
        first_payload = bytearray()
        et = _wval(first_payload, v[0])
        buf.extend(struct.pack("<IQ", et, len(v)))
        buf.extend(first_payload)
        for item in v[1:]:
            item_payload = bytearray()
            item_t = _wval(item_payload, item)
            if item_t != et:
                raise TypeError(f"Mixed GGUF array element types for {k}: {et} vs {item_t}")
            buf.extend(item_payload)
        return
    payload = bytearray()
    t = _wval(payload, v)
    buf.extend(struct.pack("<I", t))
    buf.extend(payload)


def load_gguf_lora(path: Path) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Read a GGUF v3 LoRA adapter into (kvs, {tensor_name: float32_ndarray})."""
    kvs: Dict[str, Any] = {}
    tensors: Dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path}")
        version = _rd(f, "<I")
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version {version} (only v{GGUF_VERSION} is supported): {path}")
        nt = _rd(f, "<Q")
        nkv = _rd(f, "<Q")
        if nt > MAX_GGUF_COUNT or nkv > MAX_GGUF_COUNT:
            raise ValueError(f"Implausible GGUF header counts (tensors={nt}, kvs={nkv}): {path}")
        for _ in range(nkv):
            k = _rstr(f)
            t = _rd(f, "<I")
            kvs[k] = _rval(f, t)
        infos = []
        for _ in range(nt):
            name = _rstr(f)
            nd = _rd(f, "<I")
            if nd > MAX_GGUF_DIMS:
                raise ValueError(f"Tensor {name!r} has {nd} dims (max {MAX_GGUF_DIMS})")
            dims = [_rd(f, "<Q") for _ in range(nd)]
            typ = _rd(f, "<I")
            off = _rd(f, "<Q")
            infos.append((name, dims, typ, off))
        align = _check_alignment(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        for name, dims, typ, off in infos:
            f.seek(data_start + off)
            numel = 1
            for d in dims:
                numel *= int(d)  # Python ints: no silent int64 overflow from np.prod
            if typ == GGML_TYPE_F32:
                itemsize, dt = 4, np.float32
            elif typ == GGML_TYPE_F16:
                itemsize, dt = 2, np.float16
            else:
                raise ValueError(f"Unsupported tensor dtype {typ} for {name}")
            raw = f.read(numel * itemsize)
            if len(raw) != numel * itemsize:
                raise ValueError(f"Truncated tensor data for {name!r}")
            arr = np.frombuffer(raw, dtype=dt).astype(np.float32)
            tensors[name] = arr.reshape(list(reversed(dims)))
    return kvs, tensors


def write_gguf_lora(path: Path, kvs: Dict[str, Any], tensors: Dict[str, np.ndarray], align: int = 32) -> Path:
    """Write a valid GGUF v3 F32 LoRA adapter loadable directly by llama-server."""
    align = _check_alignment(kvs.get("general.alignment", align))
    names = sorted(tensors.keys())
    kv_items = list(kvs.items())

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(names), len(kv_items)))
    for k, v in kv_items:
        _wkv(header, k, v)

    # Compute aligned tensor offsets
    offsets: List[int] = []
    raw_blobs: List[bytes] = []
    cur_off = 0
    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        blob = arr.tobytes()
        offsets.append(cur_off)
        raw_blobs.append(blob)
        cur_off += len(blob)
        pad = (align - (cur_off % align)) % align
        cur_off += pad

    for name, off in zip(names, offsets):
        arr = tensors[name]
        gguf_dims = list(reversed(arr.shape))
        _wstr(header, name)
        header.extend(struct.pack("<I", len(gguf_dims)))
        for d in gguf_dims:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", GGML_TYPE_F32, int(off)))

    header_pad = (align - (len(header) % align)) % align
    header.extend(b"\x00" * header_pad)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header)
        for blob in raw_blobs:
            f.write(blob)
            pad = (align - (len(blob) % align)) % align
            if pad:
                f.write(b"\x00" * pad)
    return path


def parse_block_id(tensor_name: str) -> int:
    parts = tensor_name.split(".")
    if len(parts) >= 2 and parts[0] == "blk" and parts[1].isdigit():
        return int(parts[1])
    return -1


def profile_adapter(path: Path) -> Dict[str, Any]:
    kvs, tensors = load_gguf_lora(path)
    _require_finite(tensors, f"profile {path}")
    targets = sorted({k.rsplit(".lora_", 1)[0] for k in tensors})
    expert_outliers: List[Dict[str, Any]] = []
    layer_summary: List[Dict[str, Any]] = []
    out_dirs = []

    for t in targets:
        A = tensors[t + ".lora_a"]
        B = tensors[t + ".lora_b"]
        blk = parse_block_id(t)
        if B.ndim == 3:
            # MoE [n_exp, d_out, r] and [n_exp, r, d_in]
            a_n = np.linalg.norm(A.reshape(A.shape[0], -1).astype(np.float64), axis=1)
            b_n = np.linalg.norm(B.reshape(B.shape[0], -1).astype(np.float64), axis=1)
            eff = a_n * b_n
            # Median over ACTIVE experts only: top-k sliced adapters zero most experts, which made the
            # all-expert median 0 and every ratio Infinity (invalid JSON).
            active = eff[np.isfinite(eff) & (eff > 0)]
            med = float(np.median(active)) if active.size else 0.0

            def _ratio(x: float, _med: float = med) -> float:
                return round(float(x / _med), 2) if _med > 0 and np.isfinite(x) else 0.0

            top_idx = np.argsort(eff)[::-1][:5]
            top_list = [(int(i), round(float(eff[i]), 4), _ratio(eff[i])) for i in top_idx]
            if top_list and top_list[0][2] >= 1.35:
                expert_outliers.append({"layer": blk, "target": t, "median": round(med, 4), "top5_exp_norm_ratio": top_list})
            B0 = B[:, :, 0].astype(np.float64)
            row_n = np.linalg.norm(B0, axis=1)
            B_u = B0[row_n > 0] / row_n[row_n > 0][:, None]
            if B_u.shape[0]:
                _, _, vt = np.linalg.svd(B_u, full_matrices=False)
                out_dirs.append(vt[0])
            layer_summary.append({
                "layer": blk, "kind": "moe_ffn_down", "median_norm": round(med, 4),
                "max_norm": round(float(eff.max()), 4) if eff.size else 0.0,
                "max_over_med": _ratio(float(eff.max())) if eff.size else 0.0,
                "active_experts": int(active.size),
                "top_expert": int(top_idx[0]) if top_idx.size else -1,
            })
        else:
            eff = float(np.linalg.norm(A.astype(np.float64)) * np.linalg.norm(B.astype(np.float64)))
            if float(np.linalg.norm(B)) > 0:
                u, _, _ = np.linalg.svd(B.astype(np.float64), full_matrices=False)
                out_dirs.append(u[:, 0])
            parts = t.split(".")
            kind = parts[2] if blk >= 0 and len(parts) > 2 else t
            layer_summary.append({"layer": blk, "kind": kind, "is_attention": is_attention_target(t),
                                  "norm": round(eff, 4)})

    # Cross-layer output-space subspace over directions sharing the dominant d_out (no hard-coded 2304).
    ev = np.zeros(0)
    if out_dirs:
        dims = [d.shape[0] for d in out_dirs]
        d_major = max(sorted(set(dims)), key=dims.count)
        M = np.vstack([d for d in out_dirs if d.shape[0] == d_major])
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        _, sv, _ = np.linalg.svd(M, full_matrices=False)
        tot = float(np.sum(sv ** 2))
        ev = (sv ** 2) / tot if tot > 0 else np.zeros_like(sv)

    return {
        "path": str(path),
        "kvs": kvs,
        "n_targets": len(targets),
        "subspace_top5_var": [round(float(x), 6) for x in ev[:5]],
        "outlier_moe_layers": expert_outliers,
        "layers": sorted(layer_summary, key=lambda x: (x["layer"], x["kind"])),
    }


def compile_surgical_slice(
    src_path: Path,
    out_path: Path,
    keep_kind: str = "mlp_only",  # mlp_only | attn_only | all
    min_layer: int = 0,
    max_layer: int = 999,
    taper_sigma: float = 0.0,
    top_k_experts: int = 0,
) -> Dict[str, Any]:
    """Compile a surgical WSP sub-adapter (mlp_only / attn_only / tapered / top-k MoE experts)."""
    kvs, tensors = load_gguf_lora(src_path)
    targets = sorted({k.rsplit(".lora_", 1)[0] for k in tensors})
    out_tensors: Dict[str, np.ndarray] = {}

    if keep_kind not in ("mlp_only", "attn_only", "all"):
        raise ValueError(f"keep_kind must be mlp_only | attn_only | all, got {keep_kind!r}")

    def _keep(t: str) -> bool:
        blk = parse_block_id(t)
        if blk < 0:  # non-`blk.` targets (token_embd, output, ...): neither attention nor MLP
            return keep_kind == "all"
        if blk < min_layer or blk > max_layer:
            return False
        is_attn = is_attention_target(t)
        if keep_kind == "mlp_only" and is_attn:
            return False
        if keep_kind == "attn_only" and not is_attn:
            return False
        return True

    kept_layers = [parse_block_id(t) for t in targets if _keep(t) and parse_block_id(t) >= 0]

    mid = float(np.mean(kept_layers)) if kept_layers else 14.0
    total_exp_slots = 0
    kept_exp_slots = 0
    for t in targets:
        if not _keep(t):
            continue
        blk = parse_block_id(t)
        w = 1.0
        if taper_sigma > 0 and blk >= 0:
            w = float(np.exp(-0.5 * ((blk - mid) / taper_sigma) ** 2))
        a = (tensors[t + ".lora_a"] * w).astype(np.float32, copy=True)
        b = tensors[t + ".lora_b"].astype(np.float32, copy=True)
        if top_k_experts > 0 and a.ndim == 3:
            n_exp = a.shape[0]
            k = min(top_k_experts, n_exp)
            norms = np.linalg.norm(a.astype(np.float64), axis=(1, 2)) * np.linalg.norm(b.astype(np.float64), axis=(1, 2))
            keep_idx = np.argsort(norms)[::-1][:k]
            mask = np.zeros(n_exp, dtype=bool)
            mask[keep_idx] = True
            a[~mask] = 0.0
            b[~mask] = 0.0
            total_exp_slots += n_exp
            kept_exp_slots += k
        out_tensors[t + ".lora_a"] = a
        out_tensors[t + ".lora_b"] = b

    write_gguf_lora(out_path, kvs, out_tensors)
    return {
        "out_path": str(out_path),
        "keep_kind": keep_kind,
        "n_tensors": len(out_tensors),
        "n_targets": len(out_tensors) // 2,
        "layers_kept": sorted(set(kept_layers)),
        "taper_sigma": taper_sigma,
        "top_k_experts": top_k_experts,
        "kept_expert_slots": kept_exp_slots,
        "total_expert_slots": total_exp_slots,
    }


def lora_effective_factor(alpha: float, rank: int) -> float:
    """llama.cpp LoRA scaling: delta = scale * (alpha / rank) * B A, or scale * B A when alpha == 0."""
    return float(alpha) / float(rank) if alpha else 1.0


def _nonnull_basis(b: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Orthonormal basis of col-span(b) via SVD, keeping only s > tol * s_max.

    Unlike QR, a zero or rank-deficient `b` yields an empty / truncated basis, so it can never
    project away arbitrary directions of the second adapter.
    """
    bd = np.asarray(b, dtype=np.float64)
    if bd.size == 0:
        return np.zeros((bd.shape[0], 0))
    u, s, _ = np.linalg.svd(bd, full_matrices=False)
    if s.size == 0 or not np.isfinite(s[0]) or s[0] <= 0.0:
        return np.zeros((bd.shape[0], 0))
    return u[:, s > tol * s[0]]


def compose_orthogonal_loras(
    base_lora: Path,
    add_lora: Path,
    out_path: Path,
    add_scale: float = 1.0,
) -> Dict[str, Any]:
    """
    Stack two GGUF LoRA adapters by projecting `add_lora`'s output basis B_2 onto the
    orthogonal complement (I - Q_1 Q_1^T) of `base_lora`'s output basis B_1.
    """
    kvs1, t1 = load_gguf_lora(base_lora)
    kvs2, t2 = load_gguf_lora(add_lora)
    _require_finite(t1, f"compose base {base_lora}")
    _require_finite(t2, f"compose add {add_lora}")
    if not np.isfinite(add_scale):
        raise ValueError(f"add_scale must be finite, got {add_scale!r}")
    alpha1 = float(kvs1.get("adapter.lora.alpha", 0.0) or 0.0)
    alpha2 = float(kvs2.get("adapter.lora.alpha", 0.0) or 0.0)
    targets = sorted({k.rsplit(".lora_", 1)[0] for k in set(t1) | set(t2)})
    merged: Dict[str, np.ndarray] = {}
    max_ortho_err = 0.0
    max_rel_delta_err = 0.0

    for t in targets:
        a1, b1 = t1.get(t + ".lora_a"), t1.get(t + ".lora_b")
        a2, b2 = t2.get(t + ".lora_a"), t2.get(t + ".lora_b")
        if a1 is not None and a2 is None:
            merged[t + ".lora_a"], merged[t + ".lora_b"] = a1, b1
        elif a2 is not None and a1 is None:
            # Composite file carries alpha1; keep this target's effective delta = add_scale * f(a2, r2) B2 A2.
            r2 = int(b2.shape[-1])
            g2 = add_scale * lora_effective_factor(alpha2, r2) / lora_effective_factor(alpha1, r2)
            merged[t + ".lora_a"] = (a2.astype(np.float64) * g2).astype(np.float32)
            merged[t + ".lora_b"] = b2
        elif a1 is not None and a2 is not None:
            r1, r2 = int(b1.shape[-1]), int(b2.shape[-1])
            f_c = lora_effective_factor(alpha1, r1 + r2)
            # Rank-alpha re-scaling: concat rank r1+r2 under alpha1 would otherwise rescale BOTH deltas.
            g1 = lora_effective_factor(alpha1, r1) / f_c                 # == (r1+r2)/r1 when alpha1 != 0
            g2 = add_scale * lora_effective_factor(alpha2, r2) / f_c     # == add_scale*(a2/r2)*(r1+r2)/a1
            if b1.ndim == 2:
                u1 = _nonnull_basis(b1)
                b2d = b2.astype(np.float64)
                b2_orth = b2d - u1 @ (u1.T @ b2d) if u1.shape[1] else b2d.copy()
                if u1.shape[1]:
                    max_ortho_err = max(max_ortho_err, float(np.max(np.abs(u1.T @ b2_orth))))
                merged[t + ".lora_b"] = np.concatenate([b1.astype(np.float32), b2_orth.astype(np.float32)], axis=1)
                merged[t + ".lora_a"] = np.concatenate(
                    [(a1.astype(np.float64) * g1).astype(np.float32), (a2.astype(np.float64) * g2).astype(np.float32)], axis=0
                )
            else:
                # 3D MoE: B [n_exp, d_out, r], A [n_exp, r, d_in]
                b2_orth = np.empty(b2.shape, dtype=np.float32)
                for e in range(b1.shape[0]):
                    u1 = _nonnull_basis(b1[e])
                    b2e = b2[e].astype(np.float64)
                    proj = b2e - u1 @ (u1.T @ b2e) if u1.shape[1] else b2e.copy()
                    if u1.shape[1]:
                        max_ortho_err = max(max_ortho_err, float(np.max(np.abs(u1.T @ proj))))
                    b2_orth[e] = proj.astype(np.float32)
                merged[t + ".lora_b"] = np.concatenate([b1.astype(np.float32), b2_orth], axis=2)
                merged[t + ".lora_a"] = np.concatenate(
                    [(a1.astype(np.float64) * g1).astype(np.float32), (a2.astype(np.float64) * g2).astype(np.float32)], axis=1
                )
            # Self-check: composed effective delta == f(a1,r1) B1 A1 + add_scale f(a2,r2) B2_orth A2.
            B_c = merged[t + ".lora_b"].astype(np.float64)
            A_c = merged[t + ".lora_a"].astype(np.float64)
            got = f_c * (B_c @ A_c)
            want = lora_effective_factor(alpha1, r1) * (b1.astype(np.float64) @ a1.astype(np.float64)) + (
                add_scale * lora_effective_factor(alpha2, r2) * (B_c[..., r1:] @ a2.astype(np.float64))
            )
            denom = max(float(np.max(np.abs(want))), 1e-30)
            max_rel_delta_err = max(max_rel_delta_err, float(np.max(np.abs(got - want))) / denom)

    write_gguf_lora(out_path, kvs1, merged)
    return {
        "out_path": str(out_path),
        "n_tensors": len(merged),
        "max_ortho_err": max_ortho_err,
        "max_rel_delta_err": max_rel_delta_err,
        "alpha_base": alpha1,
        "alpha_add": alpha2,
    }


def verify_adapter(lora_path: Path) -> Dict[str, Any]:
    """Verify bit-exact GGUF tensor round-trip and measure cross-layer output-space cosine."""
    import tempfile

    kvs, tensors = load_gguf_lora(lora_path)
    _require_finite(tensors, f"verify {lora_path}")
    with tempfile.TemporaryDirectory(prefix="wsp_verify_") as td:
        rt_path = Path(td) / "roundtrip.gguf"
        write_gguf_lora(rt_path, kvs, tensors)
        _, rt_tensors = load_gguf_lora(rt_path)
        max_abs_err = 0.0
        for name, arr in tensors.items():
            diff = float(np.max(np.abs(arr.astype(np.float64) - rt_tensors[name].astype(np.float64))))
            max_abs_err = max(max_abs_err, diff)

    # Cross-layer output-space cosine alignment across ALL .lora_b vectors (including all MoE experts)
    vecs = []
    for k, arr in sorted(tensors.items()):
        if not k.endswith(".lora_b"):
            continue
        if arr.ndim == 2:
            v = arr[:, 0].astype(np.float64)
            n = float(np.linalg.norm(v))
            if n > 0:
                vecs.append(v / n)
        else:
            for e in range(arr.shape[0]):
                v = arr[e, :, 0].astype(np.float64)
                n = float(np.linalg.norm(v))
                if n > 0:
                    vecs.append(v / n)
    # Cosines only exist between equal-length vectors: compare within each d_out group.
    groups: Dict[int, List[np.ndarray]] = {}
    for v in vecs:
        groups.setdefault(int(v.shape[0]), []).append(v)
    min_abs_cos = 1.0
    for g in groups.values():
        if len(g) >= 2:
            min_abs_cos = min(min_abs_cos, min(abs(float(np.dot(g[0], v))) for v in g[1:]))

    return {
        "path": str(lora_path),
        "n_tensors": len(tensors),
        "n_targets": len(tensors) // 2,
        "roundtrip_max_abs_err": max_abs_err,
        "min_cross_layer_abs_cos": round(min_abs_cos, 6),
        "d_out_groups": {str(k): len(v) for k, v in sorted(groups.items())},
    }


def main():
    p = argparse.ArgumentParser(description="Weight-Space Programming (WSP) Studio for Inkling-2-Mini")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("profile", help="Profile weight-space geometry & outlier MoE experts")
    sp.add_argument("lora", type=Path)

    sv = sub.add_parser("verify", help="Verify bit-exact GGUF tensor round-trip and cross-layer |cos|")
    sv.add_argument("lora", type=Path)

    ss = sub.add_parser("slice", help="Compile surgical WSP sub-adapter (mlp_only / attn_only / tapered / top-k experts)")
    ss.add_argument("src", type=Path)
    ss.add_argument("out", type=Path)
    ss.add_argument("--kind", choices=["mlp_only", "attn_only", "all"], default="mlp_only")
    ss.add_argument("--min-layer", type=int, default=0)
    ss.add_argument("--max-layer", type=int, default=999)
    ss.add_argument("--taper-sigma", type=float, default=0.0)
    ss.add_argument("--top-k-experts", type=int, default=0, help="Keep only top-K highest-norm MoE experts per layer (0=all)")

    sc = sub.add_parser("compose", help="Orthogonally compose two GGUF LoRA weight-space programs")
    sc.add_argument("base", type=Path)
    sc.add_argument("add", type=Path)
    sc.add_argument("out", type=Path)
    sc.add_argument("--scale", type=float, default=1.0)

    args = p.parse_args()
    if args.cmd == "profile":
        print(json.dumps(profile_adapter(args.lora), indent=2))
    elif args.cmd == "verify":
        print(json.dumps(verify_adapter(args.lora), indent=2))
    elif args.cmd == "slice":
        print(json.dumps(compile_surgical_slice(args.src, args.out, args.kind, args.min_layer, args.max_layer, args.taper_sigma, args.top_k_experts), indent=2))
    elif args.cmd == "compose":
        print(json.dumps(compose_orthogonal_loras(args.base, args.add, args.out, args.scale), indent=2))


if __name__ == "__main__":
    main()
