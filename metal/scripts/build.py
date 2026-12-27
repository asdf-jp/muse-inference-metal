"""Transactional builds. Only a verified generation can become current."""
import datetime
import fcntl
from pathlib import Path
import re
import shutil
import tempfile
import time

from .core import (WORKER, PROJECT, archives, checked, check_python, digest,
                   inside, inventory, read, save, stock)
from .native import check_binary, compile_worker
from .prepare import CONFIG, LAYERS, inputs, prepare


def location(work, kind):
    if kind not in LAYERS:
        raise ValueError(kind)
    root = work.expanduser().resolve()
    if re.search(r"[\s;:$#'\"\\]", str(root)):
        raise ValueError("Use a simple work path without spaces or shell metacharacters.")
    path = inside(root, kind)
    if path.is_symlink():
        raise ValueError(f"Refusing a linked build root: {path}")
    return path


def verify_folder(folder, kind):
    manifest = read(folder / "manifest.json")
    if manifest["variant"] != kind or manifest["generation"] != folder.name:
        raise ValueError("Generation or variant mismatch")
    if manifest["inputs"] != inputs(kind):
        raise ValueError("Sources or recipes changed. Rebuild this variant.")
    pkg = folder / "overlay/muse_inference"
    if inventory(pkg) != manifest["files"]:
        raise ValueError("Runtime package differs from the verified build")
    for f, sha in manifest["applied"].items():
        checked(inside(folder, f), sha)
    config_sha = read(PROJECT / "wheel.lock.json")["checkout"][CONFIG]
    required = {"overlay/muse_inference/" + CONFIG: config_sha}
    for group in LAYERS[kind]:
        for part, spec in read(PROJECT / group / "layer.json").items():
            for file, desc in spec["files"].items():
                root = "src/executorch/" if part == "native" else "overlay/muse_inference/"
                required[root + file] = desc["after"]
    portable = read(PROJECT / "optimizations/glimmer/common/portable.json")
    target = "exact" if kind in ("exact", "test-exact") else "stock"
    required["src/executorch/backends/mlx/third-party/mlx/mlx/backend/metal/device.cpp"] = portable[target]["after"]
    if required != manifest["applied"]:
        raise ValueError("Patched sources do not match variant recipe")
    return pkg, manifest


def current(work, kind):
    base = location(work, kind)
    ptr = read(base / "current.json")
    if ptr.get("variant") != kind:
        raise ValueError("Mismatched current pointer")
    folder = inside(base, ptr["generation"])
    if folder.parent != base or folder.is_symlink():
        raise ValueError("Invalid generation path")
    checked(folder / "manifest.json", ptr["sha256"])
    return verify_folder(folder, kind)


def build(work, kind, cache, jobs):
    started = time.monotonic()
    check_python()
    wheel = stock()
    snapshots = inputs(kind)
    pins = archives(cache)
    base = location(work, kind)
    base.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root = Path(tempfile.mkdtemp(prefix="build-", dir=base))
        print("Clean build", kind, root, flush=True)
        sources = prepare(kind, root, wheel, cache, pins)
        binary, metal, versions = compile_worker(root, kind, pins, jobs)
        pkg = root / "overlay/muse_inference"
        native = pkg / "_native"
        shutil.copy2(binary, native / WORKER)
        # Exact uses the wheel's Metal library. Turbo uses the local MLX build.
        if kind == "turbo":
            shutil.copy2(metal, native / "mlx.metallib")
        linked = check_binary(native / WORKER, kind)
        if str(root).encode() in binary.read_bytes():
            raise ValueError("Absolute work path embedded in compiled worker")
        if snapshots != inputs(kind):
            raise ValueError("Project changed during build")
        expected = read(PROJECT / "wheel.lock.json")["files"]
        for name, sha in sources.items():
            checked(inside(root, name), sha)
            if name.startswith("overlay/muse_inference/"):
                expected[name.removeprefix("overlay/muse_inference/")] = sha
        expected["_native/" + WORKER] = digest(binary)
        if kind == "turbo":
            expected["_native/mlx.metallib"] = digest(metal)
        if inventory(pkg) != expected:
            raise ValueError("The assembled package contains unexpected files")
        manifest = {
            "variant": kind, "generation": root.name, "tools": versions, "jobs": jobs,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seconds": round(time.monotonic() - started, 3), "inputs": snapshots,
            "applied": sources, "files": expected, "links": linked,
            "compiled_metallib": digest(metal), "metallib_source": "local" if kind == "turbo" else "wheel",
            "worker": digest(binary), "metallib": expected["_native/mlx.metallib"],
        }
        save(root / "manifest.json", manifest)
        verify_folder(root, kind)
        save(base / "current.json", {"variant": kind, "generation": root.name,
                                      "sha256": digest(root / "manifest.json")})
        print(kind, manifest["worker"], manifest["seconds"], "seconds", flush=True)
        return root

