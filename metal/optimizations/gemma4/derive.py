"""Deterministic exports of local Assistant tensors. Leave model inputs unchanged."""

import json
import struct
from pathlib import Path

from .weights import digest


def write_pack(path, tensors, *, metadata=None):
    """Write a single safetensors file in key order with a stable header and no paths."""
    import mlx.core as mx
    import numpy as np

    types = {
        mx.bfloat16: "BF16",
        mx.uint32: "U32",
        mx.int32: "I32",
        mx.uint8: "U8",
        mx.float32: "F32",
        mx.float16: "F16",
        mx.int8: "I8",
    }
    header = {}
    if metadata:
        if any(type(k) is not str or type(v) is not str for k, v in metadata.items()):
            raise ValueError("Expected string metadata")
        header["__metadata__"] = metadata
    end = 0
    names = sorted(tensors)
    if not names or "__metadata__" in names:
        raise ValueError("Expected model tensors")
    for name in names:
        a = tensors[name]
        header[name] = dict(
            dtype=types[a.dtype], shape=list(a.shape), data_offsets=[end, end + a.nbytes]
        )
        end += a.nbytes
    encoded = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    encoded += b" " * (-len(encoded) % 8)
    with Path(path).open("xb") as f:
        f.write(struct.pack("<Q", len(encoded)))
        f.write(encoded)
        for name in names:
            a = tensors[name]
            data = np.asarray(mx.contiguous(a).view(mx.uint8))
            if data.nbytes != a.nbytes or f.write(memoryview(data).cast("B")) != a.nbytes:
                raise OSError("Incomplete model export")
    return digest(path)


def compare(source, approximation):
    """Error measured against values the unmodified runtime actually reads."""
    import mlx.core as mx

    if source.shape != approximation.shape:
        raise ValueError("Mismatched tensor shapes")
    x = source.astype(mx.float32)
    delta = approximation.astype(mx.float32) - x
    stats = mx.stack([mx.sum(mx.square(x)), mx.sum(mx.square(delta)), mx.max(mx.abs(delta))])
    if not mx.all(mx.isfinite(stats)).item():
        raise ValueError("Non-finite reconstruction error")
    energy, error, peak = stats.tolist()
    return dict(
        elements=x.size,
        energy=energy,
        error=error,
        maximum=peak,
        relative_l2=(error / max(energy, 1e-30)) ** 0.5,
    )
