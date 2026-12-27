"""Shared I/O, pinned downloads and validation for the two build variants."""
import concurrent.futures
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
VARIANTS = ("exact", "turbo")
DEFAULT_WORK = PROJECT / ".local"
WORKER = "muse_glimmer_batching_worker"
LOCKFILES = ("requirements.lock", "sources.lock.json", "wheel.lock.json", "model.lock.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    """Publish a complete JSON object or leave the previous pointer untouched."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write("\n")
    Path(out.name).replace(path)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def checked(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing, linked or unexpected content: {path}")
    return path


def inside(root, relative):
    parts = Path(relative).parts
    if not parts or Path(relative).is_absolute() or ".." in parts:
        raise ValueError(f"Unsafe relative path: {relative!r}")
    item = root.joinpath(*parts)
    if not item.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes work directory: {relative!r}")
    return item


def inventory(folder):
    result = {}
    for file in sorted(folder.rglob("*")):
        if file.is_symlink():
            raise ValueError(f"Unexpected symlink in package: {file}")
        if file.is_file() and "__pycache__" not in file.parts:
            result[str(file.relative_to(folder))] = digest(file)
    return result


def check_python():
    if sys.version_info[:2] != (3, 12) or sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Use native arm64 CPython 3.12 for macOS.")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run with the virtual environment's Python.")
    for line in (PROJECT / "requirements.lock").read_text().splitlines():
        if line and not line.startswith("#"):
            pkg, ver = line.split()[0].split("==")
            if importlib.metadata.version(pkg) != ver:
                raise ValueError(f"Install the locked dependencies. Expected {pkg}=={ver}.")


def stock():
    spec = read(PROJECT / "wheel.lock.json")
    dist = importlib.metadata.distribution(spec["name"])
    root = Path(dist.locate_file("muse_inference")).resolve()
    if dist.version != spec["version"] or not root.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("Expected the pinned wheel in this virtual environment")
    if inventory(root) != spec["files"]:
        raise ValueError("The installed Muse wheel differs from the locked macOS arm64 package")
    return root


def archives(cache, *, download=False, include_reference=False):
    spec = read(PROJECT / "sources.lock.json")
    # The upstream Muse archive is just evidence for the third-party audit.
    # Normal builds already have the fork's Python and CMake sources.
    if not include_reference:
        spec["upstream"] = [r for r in spec["upstream"] if r["dir"] != "muse"]
    cache.mkdir(exist_ok=True, parents=True)

    def materialize(row):
        dst = inside(cache, row["file"])
        if download and not dst.exists():
            url = row["url"]
            if not re.match(r"^https://(github\.com|codeload\.github\.com|developer\.apple\.com)/", url):
                raise ValueError("Unexpected upstream host")
            print("Getting", dst.name, flush=True)
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                tmp = Path(scratch) / "archive"
                subprocess.run(
                    ["curl", "-q", "--proto", "=https", "--proto-redir", "=https",
                     "--retry", "3", "--max-time", "600", "-fsSL", url, "-o", tmp],
                    check=True, stdin=subprocess.DEVNULL,
                )
                checked(tmp, row["sha256"])
                try:
                    os.link(tmp, dst)
                except FileExistsError:  # concurrent fetch of the same immutable input
                    pass
        checked(dst, row["sha256"])

    entries = spec["upstream"] + list(spec["mlx"].values())
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(materialize, entries))
    print("Verified", len(entries), "source archives", flush=True)
    return spec


def model_path(folder):
    spec = read(PROJECT / "model.lock.json")
    return inside(folder, spec["files"][0]["rfilename"])


def model(folder, *, download=False):
    spec = read(PROJECT / "model.lock.json")
    if download:
        from huggingface_hub import hf_hub_download
    for f in spec["files"]:
        name = f["rfilename"]
        path = inside(folder, name)
        if download and not path.exists():
            hf_hub_download(repo_id=spec["repo"], filename=name, revision=spec["revision"],
                            local_dir=folder)
        if not path.is_file() or path.stat().st_size != f["size"]:
            raise ValueError(f"Missing model file or wrong size: {path}")
        checked(path, f["sha256"])
        print("Verified", name, flush=True)
    return model_path(folder)

