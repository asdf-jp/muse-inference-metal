"""Compile the complete worker. No existing native objects or mutable build caches."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .core import WORKER


def build_env(root, jobs):
    env = {k: os.environ[k] for k in ("HOME", "LANG", "DEVELOPER_DIR", "USER", "LOGNAME")
           if k in os.environ}
    venv = Path(sys.prefix)
    temp = root / "tmp"
    temp.mkdir()
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    env.update(PATH=f"{venv}/bin:/usr/bin:/bin:/usr/sbin:/sbin",
               TMPDIR=str(temp) + "/", VIRTUAL_ENV=str(venv), PYTHONNOUSERSITE="1",
               PYTHONPYCACHEPREFIX=str(root / "pycache"),
               XDG_CACHE_HOME=str(root / "cache"), CLANG_MODULE_CACHE_PATH=str(root / "modules"),
               CMAKE_BUILD_PARALLEL_LEVEL=str(jobs), GIT_CEILING_DIRECTORIES=str(root))
    return env


def configure(root, kind):
    et = root / "src/executorch"
    py = Path(sys.executable)
    kernels = et / "examples/models/muse-glimmer/helion_kernels"
    registries = [kernels / f"m{chip}_max_offgraph_{dtype}_kernels.cpp"
                  for chip in ((4, 5) if kind == "turbo" else (5, 4)) for dtype in ("bf16", "q4")]
    if kind == "turbo":
        # The pinned delegate accepts an explicit registry list, not a source
        # glob. Omitting this TU silently disables both M5 Ultra chains.
        registries.append(et / "backends/mlx/runtime/m5ultra_registry.cpp")
    if not all(f.is_file() for f in registries):
        raise FileNotFoundError("Missing upstream Helion shader registry")
    remap = shlex.quote(f"-ffile-prefix-map={root}=.")
    includes = remap + " -isystem " + shlex.quote(str(root / "mlx-extra/metal-cpp"))
    if kind == "turbo":
        includes += " -I" + shlex.quote(str(et / "muse_metal"))
        includes += " -iquote " + shlex.quote(str(et / "backends/mlx/runtime"))
    return [
        f"-DEXECUTORCH_SOURCE_DIR={et}",
        f"-DEXECUTORCH_BUILD_PRESET_FILE={et}/tools/cmake/preset/mlx.cmake",
        "-DCMAKE_OSX_DEPLOYMENT_TARGET=26.2", "-DCMAKE_OSX_ARCHITECTURES=arm64",
        "-DCMAKE_BUILD_TYPE=Release", "-DEXECUTORCH_BUILD_CUDA=OFF",
        "-DET_MLX_CACHE_KERNEL_SOURCES=" + ";".join(map(str, registries)),
        f"-DMUSE_GLIMMER_STB_INCLUDE_DIR={root}/src/stb",
        f"-DPYTHON_EXECUTABLE={py}", f"-DPython3_EXECUTABLE={py}",
        "-DEXECUTORCH_BUILD_PYBIND=OFF", "-DEXECUTORCH_BUILD_EXECUTOR_RUNNER=OFF",
        "-DEXECUTORCH_BUILD_EXTENSION_ASR_RUNNER=OFF", "-DEXECUTORCH_BUILD_KERNELS_LLM=ON",
        "-DEXECUTORCH_BUILD_KERNELS_QUANTIZED=ON", "-DEXECUTORCH_ENABLE_LOGGING=ON",
        "-DET_MLX_ENABLE_OP_LOGGING=OFF", "-DET_MIN_LOG_LEVEL=Error", "-DBUILD_TESTING=OFF",
        "-DMUSE_GLIMMER_BUILD_BATCHING=ON", "-DMUSE_GLIMMER_BUILD_BATCHING_TESTS=OFF",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        f"-DCMAKE_TOOLCHAIN_FILE={root}/offline.cmake", f"-DCMAKE_CXX_FLAGS={includes}",
        f"-DCMAKE_C_FLAGS={remap}",
        *(["-DCMAKE_EXE_LINKER_FLAGS=-framework IOKit -framework CoreFoundation"]
          if kind == "turbo" else []),
    ]


def check_offline(root, pins):
    build = root / "build/executorch/backends/mlx/mlx"
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    if "FETCHCONTENT_FULLY_DISCONNECTED:BOOL=ON" not in cache:
        raise ValueError("Nested MLX fetched unpinned dependencies")
    for key, row in pins["mlx"].items():
        path = root / "mlx-extra" / row["dir"]
        if f"FETCHCONTENT_SOURCE_DIR_{key.upper()}:PATH={path}" not in cache or not path.is_dir():
            raise ValueError(f"Missing dependency override: {key}")
    if any(build.rglob("*-subbuild")) or any(build.rglob("*-populate-prefix")):
        raise ValueError("Unexpected MLX dependency population")


def compile_worker(root, kind, pins, jobs):
    if not 1 <= jobs <= 32:
        raise ValueError("Choose 1–32 compile jobs")
    env = build_env(root, jobs)
    cmake = Path(sys.prefix) / "bin/cmake"
    versions = {}
    for label, args in (
        ("os", ["sw_vers", "-productVersion"]),
        ("xcode", ["xcodebuild", "-version"]),
        ("clang", ["xcrun", "clang", "--version"]),
        ("metal", ["xcrun", "--sdk", "macosx", "metal", "--version"]),
        ("sdk", ["xcrun", "--sdk", "macosx", "--show-sdk-version"]),
        ("cmake", [cmake, "--version"]),
    ):
        versions[label] = subprocess.check_output(args, env=env, text=True).splitlines()[0]
    versions["python"] = sys.version.split()[0]
    print(versions, flush=True)
    out = root / "build"
    log = root / "build.log"
    commands = [
        [cmake, "-S", root / "src/muse/packaging/native", "-B", out, *configure(root, kind)],
        [cmake, "--build", out, "--target", WORKER, "--parallel", str(jobs)],
    ]
    with log.open("x") as stream:
        for cmd in commands:
            print("Running", cmd[1], "–", log, flush=True)
            print(shlex.join(map(str, cmd)), file=stream, flush=True)
            result = subprocess.run(cmd, cwd=root / "src/executorch", env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                lines = log.read_text(errors="replace").splitlines()
                for line in ([x for x in lines if "error:" in x][:8] + lines[-12:]):
                    print(line, file=sys.stderr)
                raise RuntimeError(f"CMake failed. See {log}")
    check_offline(root, pins)
    metadata = (out / "CMakeCache.txt").read_text()
    match = re.search("^MLX_METALLIB_PATH:INTERNAL=(.+)$", metadata, re.M)
    metal = Path(match[1]).resolve() if match else None
    if not metal or not metal.is_relative_to(out) or not metal.is_file():
        raise ValueError("MLX must have built its own metallib")
    binary = out / "examples/models/muse-glimmer-batching" / WORKER
    if not binary.resolve().is_relative_to(out) or not os.access(binary, os.X_OK):
        raise ValueError("Worker was not compiled in this build tree")
    return binary, metal, versions


def check_binary(exe, kind):
    """Check runtime dependencies and variant markers before activation."""
    linked = subprocess.check_output(["otool", "-L", exe], text=True)
    deps = [line.strip().split(" (compatibility")[0] for line in linked.splitlines()[1:]]
    if not deps or not all(s.startswith(("/usr/lib/", "/System/Library/")) for s in deps):
        raise ValueError(f"Unexpected dynamic libraries: {deps}")
    image = exe.read_bytes()
    if (b"Turbo GPU " in image) != (kind == "turbo"):
        raise ValueError("Turbo device-selection marker mismatch")
    if (b"Exact GPU " in image) != (kind != "turbo"):
        raise ValueError("Exact device-selection marker mismatch")
    if (b"OX_TEACHER" in image) != kind.startswith("test-"):
        raise ValueError("Measurement instrumentation marker mismatch")
    for tag in (b"MUSE_ULTRA_SPLITS", b"m9u_o_d74420ca5ad501c7", b"M9P_PACK"):
        if (tag in image) != (kind == "turbo"):
            raise ValueError(f"Incorrect compiled registry or policy: {tag!r}")
    return deps

