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
     onto the orthogonal complement (I - Q_1 Q_1^T) of the first adapter's output basis.
"""

from __future__ import annotations

import argparse
import json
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


def _rd(f, fmt: str):
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def _rstr(f) -> str:
    return f.read(_rd(f, "<Q")).decode("utf-8", "replace")


def _rval(f, t: int):
    if t in SCALAR_FMT:
        return _rd(f, SCALAR_FMT[t])
    if t == 8:
        return _rstr(f)
    if t == 9:
        et = _rd(f, "<I")
        n = _rd(f, "<Q")
        return [_rval(f, et) for _ in range(n)]
    raise ValueError(f"Unsupported GGUF KV type {t}")


def _wstr(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _wval(buf: bytearray, v: Any) -> int:
    """Return GGUF type code and append encoded payload (without type tag)."""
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
            buf.extend(struct.pack("<IQ", 8, 0))
            return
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
        _ = _rd(f, "<I")  # version
        nt = _rd(f, "<Q")
        nkv = _rd(f, "<Q")
        for _ in range(nkv):
            k = _rstr(f)
            t = _rd(f, "<I")
            kvs[k] = _rval(f, t)
        infos = []
        for _ in range(nt):
            name = _rstr(f)
            nd = _rd(f, "<I")
            dims = [_rd(f, "<Q") for _ in range(nd)]
            typ = _rd(f, "<I")
            off = _rd(f, "<Q")
            infos.append((name, dims, typ, off))
        align = int(kvs.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        for name, dims, typ, off in infos:
            f.seek(data_start + off)
            numel = int(np.prod(dims))
            if typ == GGML_TYPE_F32:
                arr = np.frombuffer(f.read(numel * 4), dtype=np.float32).copy()
            elif typ == GGML_TYPE_F16:
                arr = np.frombuffer(f.read(numel * 2), dtype=np.float16).astype(np.float32)
            else:
                raise ValueError(f"Unsupported tensor dtype {typ} for {name}")
            tensors[name] = arr.reshape(list(reversed(dims)))
    return kvs, tensors


def write_gguf_lora(path: Path, kvs: Dict[str, Any], tensors: Dict[str, np.ndarray], align: int = 32) -> Path:
    """Write a valid GGUF v3 F32 LoRA adapter loadable directly by llama-server."""
    align = int(kvs.get("general.alignment", align))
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
            a_n = np.linalg.norm(A.reshape(A.shape[0], -1), axis=1)
            b_n = np.linalg.norm(B.reshape(B.shape[0], -1), axis=1)
            eff = a_n * b_n
            med = float(np.median(eff))
            top_idx = np.argsort(eff)[::-1][:5]
            top_list = [(int(i), round(float(eff[i]), 4), round(float(eff[i] / max(med, 1e-12)), 2)) for i in top_idx]
            if top_list[0][2] >= 1.35:
                expert_outliers.append({"layer": blk, "target": t, "median": round(med, 4), "top5_exp_norm_ratio": top_list})
            B_u = B[:, :, 0] / (np.linalg.norm(B[:, :, 0], axis=1, keepdims=True) + 1e-12)
            _, _, vt = np.linalg.svd(B_u, full_matrices=False)
            out_dirs.append(vt[0])
            layer_summary.append({
                "layer": blk, "kind": "moe_ffn_down", "median_norm": round(med, 4),
                "max_norm": round(float(eff.max()), 4), "max_over_med": round(float(eff.max() / med), 2),
                "top_expert": int(top_idx[0]),
            })
        else:
            eff = float(np.linalg.norm(A) * np.linalg.norm(B))
            u, _, _ = np.linalg.svd(B, full_matrices=False)
            if B.shape[0] == 2304:
                out_dirs.append(u[:, 0])
            layer_summary.append({"layer": blk, "kind": "attn_output", "norm": round(eff, 4)})

    M = np.vstack(out_dirs)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    _, sv, _ = np.linalg.svd(M, full_matrices=False)
    ev = (sv ** 2) / np.sum(sv ** 2)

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

    kept_layers = []
    for t in targets:
        blk = parse_block_id(t)
        if blk < min_layer or blk > max_layer:
            continue
        is_attn = "attn_output" in t
        if keep_kind == "mlp_only" and is_attn:
            continue
        if keep_kind == "attn_only" and not is_attn:
            continue
        kept_layers.append(blk)

    mid = float(np.mean(kept_layers)) if kept_layers else 14.0
    total_exp_slots = 0
    kept_exp_slots = 0
    for t in targets:
        blk = parse_block_id(t)
        if blk < min_layer or blk > max_layer:
            continue
        is_attn = "attn_output" in t
        if keep_kind == "mlp_only" and is_attn:
            continue
        if keep_kind == "attn_only" and not is_attn:
            continue
        w = 1.0
        if taper_sigma > 0:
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
    _, t2 = load_gguf_lora(add_lora)
    targets = sorted({k.rsplit(".lora_", 1)[0] for k in set(t1) | set(t2)})
    merged: Dict[str, np.ndarray] = {}
    max_ortho_err = 0.0

    for t in targets:
        a1, b1 = t1.get(t + ".lora_a"), t1.get(t + ".lora_b")
        a2, b2 = t2.get(t + ".lora_a"), t2.get(t + ".lora_b")
        if a1 is not None and a2 is None:
            merged[t + ".lora_a"], merged[t + ".lora_b"] = a1, b1
        elif a2 is not None and a1 is None:
            merged[t + ".lora_a"], merged[t + ".lora_b"] = (a2 * add_scale).astype(np.float32), b2
        elif a1 is not None and a2 is not None:
            if b1.ndim == 2:
                q1, _ = np.linalg.qr(b1.astype(np.float64))
                b2_orth = b2.astype(np.float64) - q1 @ (q1.T @ b2.astype(np.float64))
                max_ortho_err = max(max_ortho_err, float(np.max(np.abs(q1.T @ b2_orth))))
                merged[t + ".lora_b"] = np.concatenate([b1, b2_orth.astype(np.float32)], axis=1)
                merged[t + ".lora_a"] = np.concatenate([a1, (a2 * add_scale).astype(np.float32)], axis=0)
            else:
                # 3D MoE: [n_exp, d_out, r]
                b2_orth = np.empty_like(b2, dtype=np.float32)
                for e in range(b1.shape[0]):
                    q1, _ = np.linalg.qr(b1[e].astype(np.float64))
                    proj = b2[e].astype(np.float64) - q1 @ (q1.T @ b2[e].astype(np.float64))
                    max_ortho_err = max(max_ortho_err, float(np.max(np.abs(q1.T @ proj))))
                    b2_orth[e] = proj.astype(np.float32)
                merged[t + ".lora_b"] = np.concatenate([b1, b2_orth], axis=2)
                merged[t + ".lora_a"] = np.concatenate([a1, (a2 * add_scale).astype(np.float32)], axis=1)

    write_gguf_lora(out_path, kvs1, merged)
    return {"out_path": str(out_path), "n_tensors": len(merged), "max_ortho_err": max_ortho_err}


def verify_adapter(lora_path: Path) -> Dict[str, Any]:
    """Verify bit-exact GGUF tensor round-trip and measure cross-layer output-space cosine."""
    import tempfile

    kvs, tensors = load_gguf_lora(lora_path)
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
    min_abs_cos = 1.0
    if len(vecs) >= 2:
        ref = vecs[0]
        min_abs_cos = min(abs(float(np.dot(ref, v))) for v in vecs[1:])

    return {
        "path": str(lora_path),
        "n_tensors": len(tensors),
        "n_targets": len(tensors) // 2,
        "roundtrip_max_abs_err": max_abs_err,
        "min_cross_layer_abs_cos": round(min_abs_cos, 6),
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
