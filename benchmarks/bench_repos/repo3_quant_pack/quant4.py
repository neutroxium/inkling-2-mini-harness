"""4-bit symmetric group-wise tensor quantizer and uint8 nibble packer."""

import numpy as np


def quantize_group_int4(x: np.ndarray, group_size: int = 32) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """
    Symmetric signed 4-bit quantization (q in [-7, 7]) per group of `group_size` along flattened tensor.
    Must handle ANY input shape even when total numel is not a multiple of group_size,
    pack two signed int4 values (offset by +8 -> [1..15]) into one uint8 byte, and reconstruct cleanly.
    """
    orig_shape = x.shape
    flat = np.asarray(x, dtype=np.float32).reshape(-1)
    groups = flat.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / 8.0, 1.0).astype(np.float32)
    q = np.clip(np.round(groups / scales), -8, 7).astype(np.int8)
    packed = pack_int4(q.reshape(-1))
    return packed, scales.reshape(-1), orig_shape


def pack_int4(q_int8: np.ndarray) -> np.ndarray:
    """Pack even-length int8 values in [-7, 7] into uint8 bytes (low nibble = even idx, high nibble = odd idx)."""
    arr = np.asarray(q_int8, dtype=np.int16).reshape(-1)
    lo = arr[0::2]
    hi = arr[1::2]
    return ((hi << 4) | lo).astype(np.uint8)


def unpack_int4(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack uint8 bytes back into signed int8 values in [-7, 7] of length `count`."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    lo = (p & 0x0F).astype(np.int16) - 8
    hi = ((p >> 4) & 0x0F).astype(np.int16) - 8
    out = np.empty(p.size * 2, dtype=np.int8)
    out[0::2] = lo
    out[1::2] = hi
    return out[:count]


def dequantize_group_int4(packed: np.ndarray, scales: np.ndarray, orig_shape: tuple[int, ...], group_size: int = 32) -> np.ndarray:
    n_groups = scales.size
    q = unpack_int4(packed, n_groups * group_size).reshape(n_groups, group_size).astype(np.float32)
    recon = (q * scales[:, None]).reshape(-1)
    numel = int(np.prod(orig_shape))
    return recon[:numel].reshape(orig_shape)
