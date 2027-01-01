"""Local native generations. The Glimmer work area and pins are never rewritten."""

import fcntl
import importlib.metadata as metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import sysconfig
import tempfile
import time
from pathlib import Path

from scripts.core import stock

from .weights import digest

SRC = Path(__file__).resolve().parent
METAL = SRC.parents[1]
WORK = METAL / ".local" / "gemma4"
MODULE = "_gemma4" + sysconfig.get_config_var("EXT_SUFFIX")


def location(variant):
    if variant not in ("baseline", "turbo"):
        raise ValueError("Unknown variant")
    return WORK / variant


def inventory(variant):
    inputs = [
        SRC / name
        for name in (
            "CMakeLists.txt",
            "cache.h",
            "model.cpp",
            "sample.h",
            "requirements.lock",
            "build.py",
        )
    ]
    if variant == "turbo":
        inputs += [
            SRC / name
            for name in (
                "dispatch.h",
                "assistant_core.h",
                "suffix.h",
                "lean_tree.h",
                "path_budget.h",
            )
        ]
        inputs += [*sorted(SRC.glob("*.metal")), *sorted(SRC.glob("*.msl"))]
        common = SRC.parent / "glimmer" / "common"
        inputs += [common / "hardware.inc", common / "qualify.inc"]
    return {str(p.relative_to(METAL)): digest(p) for p in inputs}


def environment():
    if (
        sys.version_info[:2] != (3, 12)
        or sys.platform != "darwin"
        or platform.machine() != "arm64"
        or sys.prefix == sys.base_prefix
    ):
        raise RuntimeError("Use native arm64 CPython 3.12 in a dedicated macOS venv.")
    stock()
    packages = {}
    for row in (SRC / "requirements.lock").read_text().splitlines():
        if row and not row.startswith("#"):
            name, want = row.split()[0].split("==")
            got = metadata.version(name)
            if got != want:
                raise RuntimeError(f"Expected {name}=={want}. Install the Gemma dependency lock.")
            packages[name] = got
    return dict(versions=packages, python=platform.python_version(), arch=platform.machine())


def build(variant):
    start = time.monotonic()
    base = location(variant)
    base.mkdir(parents=True, exist_ok=True)
    with (base / "build.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        env = environment()
        inputs = inventory(variant)
        generation = Path(tempfile.mkdtemp(dir=base, prefix="build-"))
        tools = Path(sys.executable).parent
        context = dict(
            os.environ,
            PATH=str(tools) + os.pathsep + os.environ["PATH"],
            CLANG_MODULE_CACHE_PATH=str(generation / "clang-cache"),
        )
        cmake = tools / "cmake"
        subprocess.run(
            [
                cmake,
                "-S",
                SRC,
                "-B",
                generation,
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-DG4_TURBO={int(variant == 'turbo')}",
            ],
            check=True,
            env=context,
        )
        subprocess.run([cmake, "--build", generation, "-j", "8"], check=True, env=context)
        names = [MODULE] + (["gemma4.metallib"] if variant == "turbo" else [])
        if inventory(variant) != inputs:
            raise RuntimeError("Build inputs changed during compilation")
        manifest = dict(
            variant=variant,
            inputs=inputs,
            environment=env,
            xcode=subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
            files={name: digest(generation / name) for name in names},
            seconds=time.monotonic() - start,
        )
        record = generation / "manifest.json"
        record.write_text(json.dumps(manifest, indent=2) + "\n")
        pointer = generation / "publish.tmp"
        pointer.write_text(json.dumps(dict(name=generation.name, sha256=digest(record))))
        pointer.replace(base / "current.json")
        print(
            json.dumps(
                dict(build=str(generation), files=manifest["files"], seconds=manifest["seconds"])
            )
        )


def check(variant):
    base = location(variant)
    pointer = json.loads((base / "current.json").read_text())
    folder = (base / pointer["name"]).resolve()
    if folder.parent != base.resolve() or not folder.name.startswith("build-"):
        raise ValueError("Invalid build pointer")
    record = folder / "manifest.json"
    if digest(record) != pointer["sha256"]:
        raise ValueError("Manifest digest mismatch")
    info = json.loads(record.read_text())
    if (
        info["inputs"] != inventory(variant)
        or info["environment"] != environment()
        or info["variant"] != variant
    ):
        raise ValueError("Stale Gemma build. Rebuild the selected variant.")
    expected = {MODULE, "gemma4.metallib"} if variant == "turbo" else {MODULE}
    if set(info["files"]) != expected:
        raise ValueError("Missing build artifacts")
    for name, sha in info["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Artifact changed: {name}")
    return folder, info


def native(variant):
    import mlx.core  # noqa: F401  # Register the MLX nanobind domain before importing our extension.

    folder, info = check(variant)
    loaded = sys.modules.get("_gemma4")
    if loaded:
        if Path(loaded.__file__) != folder / MODULE:
            raise RuntimeError("Select one native generation per process")
        return loaded, info
    spec = importlib.util.spec_from_file_location("_gemma4", folder / MODULE)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    if ext.turbo != (variant == "turbo"):
        raise RuntimeError("Incorrect binary variant")
    if ext.turbo:
        ext.initialize(str(folder / "gemma4.metallib"))
    sys.modules["_gemma4"] = ext
    return ext, info
