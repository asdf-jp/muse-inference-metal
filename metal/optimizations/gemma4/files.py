"""Pinned local inputs. Only an explicit download command uses the network."""

import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .weights import digest, spec

MODELS = json.loads(Path(__file__).with_name("models.lock.json").read_text())
TARGETS = ("standard", "mixed")


def identify(path):
    config = Path(path) / "config.json"
    if not config.is_file():
        raise ValueError(
            "Missing target config.json. Run python gemma4.py model --download "
            "for standard IT or check the target directory."
        )
    fingerprint = digest(config)
    for name in TARGETS:
        if MODELS[name]["sha256"]["config.json"] == fingerprint:
            return name
    raise ValueError("Unknown target configuration. Use a pinned Gemma 4 31B IT export.")


def verify(path, name=None):
    """Verify all consumed files at startup, including both template and tokenizer."""
    path = Path(path)
    if name == "assistant" and not path.is_dir():
        raise ValueError(
            "Missing BF16 Assistant. Run python gemma4.py model --download or check --assistant."
        )
    name = name or identify(path)
    entry = MODELS[name]
    for file, expected in entry["sha256"].items():
        item = path / file
        if file == "README.md" and not item.exists():
            continue
        if (
            not item.is_file()
            or item.stat().st_size != entry["bytes"][file]
            or digest(item) != expected
        ):
            raise ValueError(f"Missing or changed {name} file {file}")
    if name in TARGETS:
        spec(json.loads((path / "config.json").read_text()))
        for file in ("added_tokens.json", "special_tokens_map.json", "chat_templates"):
            if (path / file).exists():
                raise ValueError(f"Unpinned tokenizer input {file}")
    return name


@contextmanager
def unpublished(destination, *inputs):
    """Build in a private sibling. Do not overlay existing downloads or models."""
    path = Path(destination).absolute()
    for root in inputs:
        if path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("Choose a destination outside the model directories")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Use a new directory for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".gemma4-", dir=path.parent) as staging:
        pending = Path(staging) / path.name
        yield pending
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Destination appeared during preparation of {path.name}")
        pending.rename(path)


def download(name, destination):
    """Fetch only the fixed file set and revision. Never run repository code."""
    from huggingface_hub import hf_hub_download

    entry = MODELS[name]
    if entry.get("local_only"):
        raise ValueError("Use an existing, authorized local mixed checkpoint")
    with unpublished(destination) as pending:
        need = sum(entry["bytes"].values()) + (1 << 30)
        if shutil.disk_usage(pending.parent).free < need:
            raise OSError("Insufficient disk space for the requested checkpoint")
        for file in entry["sha256"]:
            hf_hub_download(
                repo_id=entry["repo"], filename=file, revision=entry["rev"], local_dir=pending
            )
        verify(pending, name)
    return {"name": name, "revision": entry["rev"], "verified": True}
