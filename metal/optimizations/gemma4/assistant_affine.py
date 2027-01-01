"""Prepare the Japanese W8/W4 or full-vocabulary W4 draft locally."""

import hashlib
import json
import re
import time
from pathlib import Path

from . import files, weights

HEAD = "model.embed_tokens.weight"
TABLE = "assistant.token_ids"
FORMAT = "assistant_affine"
TOKENIZER_SHA256 = "75a6583c1a418e2bbd79c60d95d28e0f5bf549ad3f2990b5bdb5238c6c2bf70c"
JAPANESE = "907ae088895a1edc2d276aa70b5d50a7ef02c952d131b724031bf32495fc084b"
FULL = "dea0e0436ff1a6cddf9a9ab3f19f55ebb5367a467bc5cecf3f205f73f25a6a9f"
MIXED_GAINS = "cd9bce0dc62887ec4df7a7581cefc9840d43924983ff470bd79cdf2ee65c8964"
MIXED_DRAFT = "eb1b06f5f286eba06228d7dde9f2acf0675481370f809f0a89ea6fa65569018a"
IT_GAINS = "dc5d970a5c88d556adea781c2f355d1ea81d205c53c2c9453c8301cfcd67a19e"
IT_DRAFT = "8d32b896ab45f6b28c5616ddea80c28304bc02a9b1f6afbfe3d3dda58e752881"
# The standard IT target also accepts a locally calibrated, IT-only draft.
CALIBRATIONS = {
    MIXED_DRAFT: ("mixed", MIXED_GAINS),
    IT_DRAFT: ("standard", IT_GAINS),
}
PROVENANCE = {
    name: files.MODELS["assistant"]["sha256"][name] for name in ("config.json", "model.safetensors")
}


def candidates(path):
    """Rank by script then ID, independent of any prompt, model output or seed."""
    if weights.digest(path) != TOKENIZER_SHA256:
        raise ValueError("The shortlist requires the pinned Assistant tokenizer")
    vocab = json.loads(path.read_bytes())["model"]["vocab"]
    if set(vocab.values()) != set(range(weights.VOCAB)) or len(vocab) != weights.VOCAB:
        raise ValueError("Incomplete token mapping")
    kana = re.compile(r"[\u3000-\u30ff\uff00-\uffef]")
    han = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")

    def priority(item):
        word, token = item
        if token < 256 or kana.search(word):
            return 0, token
        if han.search(word):
            return (1 if len(word) == 1 else 2), token
        if len(word) == 1 and word.isascii():
            return 1, token
        return 3, token

    return sorted(i for _, i in sorted(vocab.items(), key=priority)[:32768])


def spec(config, path):
    """Bind the recipe to both source and output bytes before loading tensors."""
    base = dict(config)
    recipe = base.pop(FORMAT, None)
    if (
        not isinstance(recipe, dict)
        or recipe.get("source") != PROVENANCE
        or hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()
        != "534274516861ab5bc5f00c5c057252208fc2d6e1c905301d7a81eaf125c9a991"
    ):
        raise ValueError("Expected a prepared Gemma 4 Assistant")
    sha = weights.digest(path / "model.safetensors")
    expected = dict(
        format=1, group=64, body=4, head=4, rows=weights.VOCAB, source=PROVENANCE, sha256=sha
    )
    if sha != FULL:
        expected.update(rows=32768, head=8, selection="japanese", tokenizer=TOKENIZER_SHA256)
        if sha in CALIBRATIONS:
            expected["channels"] = dict(format=1, base=JAPANESE, gains=CALIBRATIONS[sha][1])
        elif sha != JAPANESE:
            raise ValueError("Unknown Assistant weights or calibration")
    if json.dumps(recipe, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("Changed Assistant recipe or content digest")
    return recipe


def teacher(recipe):
    return CALIBRATIONS.get(recipe["sha256"], (None, None))[0]


def require_teacher(recipe, target):
    if teacher(recipe) != target:
        raise ValueError("Unexpected calibration teacher. Choose a separate --drafts directory.")


def compatible(recipe, profile, directory, target):
    """A pin proves identity. Also check that the selected path requested it."""
    kind = recipe.get("selection", "full")
    if directory in ("full", "japanese") and kind != directory:
        raise ValueError("The prepared draft does not match --draft")
    if profile == "turbo" and target == "mixed" and teacher(recipe) != "mixed":
        raise ValueError("For the mixed target calibrate Turbo with the mixed model")


def inspect(path, profile, *, target=None):
    path = Path(path)
    recipe = spec(json.loads((path / "config.json").read_text()), path)
    if profile not in ("standard", "turbo") or ("channels" in recipe) != (profile == "turbo"):
        raise ValueError(
            "Standard needs the original Japanese or full draft. "
            "Turbo requires a calibrated Japanese draft."
        )
    compatible(recipe, profile, path.name, target)
    return recipe


def read(tensors, recipe, name, shape):
    import mlx.core as mx

    bits = recipe["head" if name == HEAD else "body"] if len(shape) == 2 else 16
    a = tensors.pop(name)
    if bits == 16:
        if a.shape != shape or a.dtype != mx.bfloat16:
            raise ValueError(f"Invalid Assistant tensor {name}")
        return a
    n, k = shape
    scale = tensors.pop(name.removesuffix("weight") + "scales")
    bias = tensors.pop(name.removesuffix("weight") + "biases")
    if (
        a.shape != (n, k * bits // 32)
        or a.dtype != mx.uint32
        or scale.shape != bias.shape
        or scale.shape != (n, k // recipe["group"])
        or scale.dtype != mx.bfloat16
        or bias.dtype != mx.bfloat16
    ):
        raise ValueError(f"Invalid packed Assistant matrix {name}")
    return a, scale, bias


def combine(pair):
    import mlx.core as mx

    if isinstance(pair[0], tuple):
        return tuple(mx.concatenate(arrays) for arrays in zip(*pair, strict=True))
    return mx.concatenate(pair)


def convert(source, destination, kind):
    import mlx.core as mx

    from .derive import compare, write_pack

    start = time.perf_counter()
    if kind not in ("japanese", "full"):
        raise ValueError("Use japanese or full")
    head, body, group = (8 if kind == "japanese" else 4), 4, 64
    rows = 32768 if kind == "japanese" else weights.VOCAB
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if destination.resolve().is_relative_to(source):
        raise ValueError("Keep the export outside the source")
    files.verify(source, "assistant")
    revision = files.MODELS["assistant"]["rev"]
    source_hash = PROVENANCE
    original = source / "model.safetensors"
    config = json.loads((source / "config.json").read_text())
    mapping = candidates(source / "tokenizer.json") if kind == "japanese" else None
    destination.mkdir(parents=True, exist_ok=False, mode=0o700)
    data = mx.load(str(original))
    pack = {}
    stats = {}
    if mapping is not None:
        pack[TABLE] = mx.array(mapping, mx.int32)
    verified = time.perf_counter()
    for name, a in sorted(data.items()):
        if a.dtype != mx.bfloat16 or a.ndim not in (1, 2):
            raise ValueError(f"Unexpected Assistant tensor {name}")
        if name == HEAD and mapping is not None:
            a = mx.take(a, pack[TABLE], axis=0)
        bits = head if name == HEAD else body
        if a.ndim != 2 or bits == 16:
            pack[name] = a
            if not mx.all(mx.isfinite(a)).item():
                raise ValueError(f"Invalid draft source {name}")
            continue
        if not name.endswith(".weight") or a.shape[1] % group:
            raise ValueError(f"Unsupported matrix {name}")
        opts = dict(group_size=group, bits=bits, mode="affine")
        codes, scale, bias = mx.quantize(a, **opts)
        base = name.removesuffix("weight")
        pack[name] = codes
        pack[base + "scales"] = scale
        pack[base + "biases"] = bias
        approx = mx.dequantize(codes, scale, bias, **opts)
        stats[name] = dict(bits=bits, **compare(a, approx))
    mx.eval(pack)
    prepared = time.perf_counter()
    model = destination / "model.safetensors"
    sha = write_pack(model, pack)
    recipe = dict(
        format=1, head=head, body=body, group=group, rows=rows, source=source_hash, sha256=sha
    )
    if mapping is not None:
        recipe.update(selection="japanese", tokenizer=TOKENIZER_SHA256)
    config[FORMAT] = recipe
    written = time.perf_counter()
    new = mx.load(str(model))
    if set(new) != set(pack) or not all(mx.array_equal(new[k], v).item() for k, v in pack.items()):
        raise ValueError("Assistant export did not round-trip")
    # Publish the configuration last. An interrupted export is not loadable.
    target = destination / "config.json"
    with target.open("x") as out:
        out.write(json.dumps(config, indent=2, sort_keys=True) + "\n")
    inspect(destination, "standard")
    return dict(
        event="conversion",
        recipe=recipe,
        revision=revision,
        config_sha256=weights.digest(target),
        source_bytes=original.stat().st_size,
        bytes=model.stat().st_size,
        metrics=stats,
        source_s=verified - start,
        quantize_check_s=prepared - verified,
        pack_hash_s=written - prepared,
        seconds=time.perf_counter() - start,
        peak=mx.get_peak_memory(),
    )
