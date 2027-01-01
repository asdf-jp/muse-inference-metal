"""Validate the dense text geometry and load packed MLX affine codes as-is."""

import hashlib
import json
from collections import Counter
from pathlib import Path

LIMIT = 262144
WINDOW = 1024
HIDDEN = 5376
VOCAB = 262144
FFN = 21504
LAYERS = 60
LAYOUT = (["sliding_attention"] * 5 + ["full_attention"]) * 10
PREFIX = "language_model.model."


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(c):
    if c.get("model_type") != "gemma4":
        raise ValueError("Expected Gemma 4")
    args = c["text_config"]
    for k, want in dict(
        hidden_size=HIDDEN,
        intermediate_size=FFN,
        vocab_size=VOCAB,
        num_hidden_layers=LAYERS,
        max_position_embeddings=LIMIT,
        layer_types=LAYOUT,
        head_dim=256,
        global_head_dim=512,
        num_attention_heads=32,
        num_key_value_heads=16,
        num_global_key_value_heads=4,
        attention_k_eq_v=True,
        sliding_window=WINDOW,
        enable_moe_block=False,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        attention_bias=False,
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        hidden_activation="gelu_pytorch_tanh",
        final_logit_softcapping=30.0,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1e6,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    ).items():
        if args.get(k) != want:
            raise ValueError(f"Unsupported Gemma 4 31B field {k}")
    if args.get("rope_traditional") or args.get("use_double_wide_mlp"):
        raise ValueError("Unsupported RoPE or MLP")
    if c.get("tie_word_embeddings", True) is not True:
        raise ValueError("Expected tied embeddings")


def layout():
    """Map name to (output, input) for matrices or (length,) for vectors."""
    result = {"embed_tokens": (VOCAB, HIDDEN), "norm.weight": (HIDDEN,)}
    for i in range(LAYERS):
        layer = f"layers.{i}."
        attn = layer + "self_attn."
        full = i % 6 == 5
        head = 512 if full else 256
        kv = 2048 if full else 4096
        result[attn + "q_proj"] = (32 * head, HIDDEN)
        result[attn + "k_proj"] = (kv, HIDDEN)
        if not full:
            result[attn + "v_proj"] = (kv, HIDDEN)
        result[attn + "o_proj"] = (HIDDEN, 32 * head)
        for name in ("q_norm", "k_norm"):
            result[attn + name + ".weight"] = (head,)
        result[layer + "mlp.gate_proj"] = (FFN, HIDDEN)
        result[layer + "mlp.up_proj"] = (FFN, HIDDEN)
        result[layer + "mlp.down_proj"] = (HIDDEN, FFN)
        for name in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            result[layer + name + "_layernorm.weight"] = (HIDDEN,)
        result[layer + "layer_scalar"] = (1,)
    return result


def spec(config):
    validate(config)
    q = config["quantization"]
    widths, tensors = {}, {}
    for name, shape in layout().items():
        if len(shape) == 1:
            tensors[name] = shape, "bfloat16"
            continue
        params = q.get(PREFIX + name, q)
        bits = params["bits"]
        if (
            params.get("mode", "affine") != "affine"
            or params["group_size"] != 64
            or bits not in (4, 5, 6)
        ):
            raise ValueError(f"Unsupported affine format for {name}")
        widths[name] = bits
        n, k = shape
        tensors[name + ".weight"] = (n, k * bits // 32), "uint32"
        for field in (".scales", ".biases"):
            tensors[name + field] = (n, k // 64), "bfloat16"
    # Only these two published projection layouts have matching Metal schedules.
    mixed = hashlib.sha256(json.dumps(widths, sort_keys=True).encode()).hexdigest()
    if (
        set(widths.values()) != {4}
        and mixed != "d32a5a0cd1ab173def8677e4611a7312a2706ef298787b14260f759f84619457"
    ):
        raise ValueError("Unsupported affine layout for Gemma 4 31B")
    return tensors, widths


def load(path):
    import mlx.core as mx

    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    tensors, widths = spec(config)
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for name in tensors:
        f = index[PREFIX + name]
        if Path(f).name != f or not f.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        files.setdefault(f, []).append(name)
    unknown = {k[len(PREFIX) :] for k in index if k.startswith(PREFIX)} - tensors.keys()
    if unknown:
        raise ValueError(f"Unexpected text tensors {sorted(unknown)[:3]}")
    weights = {}
    for file, names in sorted(files.items()):
        shard = mx.load(str(path / file))
        for name in names:
            arr = shard[PREFIX + name]
            size, dtype = tensors[name]
            if arr.shape != size or arr.dtype != getattr(mx, dtype):
                raise ValueError(f"Invalid {name}, got {arr.shape} {arr.dtype}")
            weights[name] = arr
    mx.eval(weights)
    return weights, widths


def coverage(widths):
    geometry = layout()
    elements = Counter()
    for name, n in widths.items():
        a, b = geometry[name]
        elements[n] += a * b
    return dict(matrices=dict(Counter(widths.values())), parameters=dict(elements))
