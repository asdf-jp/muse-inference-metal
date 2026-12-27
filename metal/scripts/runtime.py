"""Launch exactly one pre-verified installation with no ambient tuning overrides."""
import os
from pathlib import Path
import runpy
import sys

TURBO_ENV = {
    "MUSE_ULTRA_RING": "1", "MUSE_ULTRA_SPLITS": "64", "MUSE_M5_PROFILE": "stable",
    "M9P_PACK": "6", "M9P_PREFILL": "73", "M9P_GROW": "2", "M9P_SEAL": "2", "M9P_ROTATE": "0",
}


def environment(variant, cache):
    # Only the selected child receives the Turbo policy variables.
    env = {k: os.environ[k] for k in ("USER", "HOME", "LOGNAME", "LANG", "LC_ALL", "DEVELOPER_DIR")
           if k in os.environ}
    cache.mkdir(exist_ok=True, parents=True)
    env.update(PATH=f"{sys.prefix}/bin:/usr/bin:/bin:/usr/sbin:/sbin", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", XDG_CACHE_HOME=str(cache), HF_HOME=str(cache / "hf"),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", NO_PROXY="127.0.0.1,localhost")
    if variant == "turbo":
        env.update(TURBO_ENV)
    elif variant not in ("exact", "official", "test-reference", "test-exact"):
        raise ValueError(variant)
    return env


def arguments(pte, port, context=1048576, cap=1, keep=1):
    if not 1024 <= port <= 65535 or port == 8082:
        raise ValueError("Use a free, unprivileged research port other than 8082")
    if not 8192 <= context <= 1048576 or not 1 <= cap <= 64 or not 0 <= keep <= 128:
        raise ValueError("Invalid context or slot limits")
    return ["serve", "--model", str(pte), "--host", "127.0.0.1", "--port", str(port),
            "--context", str(context), "--default-max-tokens", "4096",
            "--concurrency", str(cap), "--prefix-cache-entries", str(keep),
            "--dflash", "--dflash-n-draft", "7", "--helion-attention", "--device-optimized-linears"]


def command(package, pte, port, context, cap, keep):
    return [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(package),
            *arguments(pte, port, context, cap, keep)]


def load(package):
    path = Path(package).resolve()
    sys.path.insert(0, str(path.parent))
    import muse_inference
    if Path(muse_inference.__file__).resolve().parent != path:
        raise RuntimeError("Wrong Muse frontend loaded")
    print("Frontend", path, file=sys.stderr, flush=True)


if __name__ == "__main__":
    load(sys.argv.pop(1))
    runpy.run_module("muse_inference", run_name="__main__", alter_sys=True)

