"""Fold local corrections into 44 tensors. All codes and vocabulary IDs stay fixed."""

import json
from time import perf_counter

import mlx.core as mx

from .. import assistant_affine as affine
from .. import weights

NAMES = dict(
    inp="input_layernorm",
    post="post_attention_layernorm",
    pre_ff="pre_feedforward_layernorm",
    post_ff="post_feedforward_layernorm",
    q_norm="self_attn.q_norm",
)


def repack(source, destination, updated, digest):
    tic = perf_counter()
    if destination.exists():
        raise FileExistsError(destination)
    cfg = json.loads((source / "config.json").read_text())
    recipe = affine.spec(cfg, source)
    if (
        not recipe
        or recipe.get("selection") != "japanese"
        or "channels" in recipe
        or tuple(recipe[k] for k in ("body", "head", "rows", "group")) != (4, 8, 32768, 64)
    ):
        raise ValueError("Expected the unadjusted Japanese 32768-row W4/W8 Assistant")
    original = mx.load(str(source / "model.safetensors"))
    converted = dict(original)
    stats = []
    for i, layer in enumerate(updated):
        prefix = f"model.layers.{i}."

        def replace(name, value):
            key = prefix + name
            before = original[key]
            if (
                before.shape != value.shape
                or before.dtype != value.dtype
                or value.dtype != mx.bfloat16
            ):
                raise ValueError("Invalid folded parameter")
            diff = value.astype(mx.float32) - before.astype(mx.float32)
            stats.append(
                dict(
                    key=key,
                    elements=value.size,
                    modified=mx.sum(before != value).item(),
                    mean_abs=mx.mean(mx.abs(diff)).item(),
                    max_abs=mx.max(mx.abs(diff)).item(),
                )
            )
            converted[key] = mx.contiguous(value)

        for k, name in NAMES.items():
            replace(name + ".weight", layer[k])
        for j, suffix in enumerate((".scales", ".biases"), 1):
            replace("self_attn.q_proj" + suffix, layer["q"][j])
            for name, value in zip(
                ("gate", "up"), mx.split(layer["gate_up"][j], 2, axis=0), strict=True
            ):
                replace(f"mlp.{name}_proj" + suffix, value)
    if len(stats) != 44 or {u["key"] for u in stats} != {
        k for k, x in original.items() if x is not converted[k]
    }:
        raise ValueError("Unexpected parameter list")
    mx.eval(converted)
    destination.mkdir(parents=True)
    output = destination / "model.safetensors"
    mx.save_safetensors(str(output), converted)
    # Only write the configuration after every parameter, including the
    # original W4 codes, token IDs and the entire head, has round-tripped.
    restored = mx.load(str(output))
    if converted.keys() != restored.keys() or any(
        x.shape != restored[k].shape
        or x.dtype != restored[k].dtype
        or not mx.array_equal(x, restored[k]).item()
        for k, x in converted.items()
    ):
        raise ArithmeticError("Export failed tensor verification")
    provenance = dict(format=1, base=recipe["sha256"], gains=digest)
    recipe.update(channels=provenance, sha256=weights.digest(output))
    with (destination / "config.json").open("x") as f:
        json.dump(cfg, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    return dict(
        event="repacked",
        recipe=recipe,
        tensors=len(original),
        adjusted=stats,
        bytes=output.stat().st_size,
        config=weights.digest(destination / "config.json"),
        base_config=weights.digest(source / "config.json"),
        peak=mx.get_peak_memory(),
        seconds=perf_counter() - tic,
    )
