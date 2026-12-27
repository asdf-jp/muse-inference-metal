"""Assemble the checked-out Muse sources and one private set of patched dependencies."""
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
import zipfile

from .core import PROJECT, LOCKFILES, checked, digest, inside, inventory, read


# Test-only builds have distinct roots and cannot be selected by serve.
LAYERS = {
    "exact": ("optimizations/glimmer/exact",),
    "turbo": ("optimizations/glimmer/turbo",),
    "test-reference": ("checks/reference",),
    "test-exact": ("optimizations/glimmer/exact", "checks/observe"),
}

REPO = PROJECT.parent
PACKAGE = "python/src/muse_inference/"
CMAKE = "packaging/native/CMakeLists.txt"
CHAT = "_glimmer_chat.py"
CONFIG = "default_config.toml"


def check_config(release, checkout):
    """Upstream #132 changes one CUDA default after rc7. Reject any other drift."""
    expected = tomllib.loads(release.read_text(encoding="utf-8"))
    if expected["backends"]["cuda"]["dflash"] is not False:
        raise ValueError("Unexpected CUDA default in the rc7 wheel")
    expected["backends"]["cuda"]["dflash"] = True
    if tomllib.loads(checkout.read_text(encoding="utf-8")) != expected:
        raise ValueError("Only the post-rc7 CUDA DFlash default may differ")


def shared_frontend():
    """Only explicitly pinned application files may enter the overlay."""
    spec = read(PROJECT / "wheel.lock.json")
    if set(spec["checkout"]) != {CONFIG}:
        raise ValueError("Unexpected checkout override")
    for name, sha in (spec["files"] | spec["checkout"]).items():
        if name == CHAT or name.startswith(("_native/", "_vendor/", "tokenizers/")):
            continue
        path = name if name in ("models.yaml", CONFIG) else PACKAGE + name
        yield name, path, sha


def checkout_files(kind):
    yield CMAKE
    for _, path, _ in shared_frontend():
        yield path
    for layer in LAYERS[kind]:
        recipe = read(PROJECT / layer / "layer.json")
        for entry in recipe.get("python", {}).get("files", {}).values():
            if "checkout" in entry:
                yield entry["checkout"]


def inputs(kind):
    paths = list(LOCKFILES) + ["glimmer.py"]
    dirs = ["optimizations/glimmer/common", *LAYERS[kind]]
    if kind.startswith("test-"):
        dirs.append("checks/shared")
    for folder in dirs:
        paths.extend(folder + "/" + p for p in inventory(PROJECT / folder))
    paths.extend("scripts/" + p for p in ("__init__.py", "core.py", "prepare.py", "native.py",
                                           "build.py", "runtime.py"))
    files = {name: digest(inside(PROJECT, name)) for name in sorted(paths)}
    for name in checkout_files(kind):
        files["@repo/" + name] = digest(inside(REPO, name))
    return files


def extract(root, cache, pins):
    src = root / "src"
    src.mkdir()
    cmake = src / "muse" / CMAKE
    cmake.parent.mkdir(parents=True)
    shutil.copyfile(inside(REPO, CMAKE), cmake)
    for spec in pins["upstream"]:
        if spec["dir"] == "muse":
            continue
        dst = inside(src, spec["dir"])
        if dst.is_symlink() or (dst.exists() and (not dst.is_dir() or any(dst.iterdir()))):
            raise ValueError(f"Nonempty gitlink: {dst}")
        with tempfile.TemporaryDirectory(dir=root) as staging:
            with tarfile.open(cache / spec["file"]) as tar:
                tar.extractall(staging, filter="data")
            folder, = Path(staging).iterdir()
            if folder.is_symlink() or not folder.is_dir() or not folder.name.endswith("-" + spec["rev"]):
                raise ValueError(f"Unexpected archive root for {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            folder.replace(dst)

    deps = root / "mlx-extra"
    deps.mkdir()
    # ExecuTorch forwards the toolchain file into its ExternalProject. Parent
    # CMake flags alone do not stop nested MLX from fetching dependencies.
    settings = ['set(FETCHCONTENT_FULLY_DISCONNECTED ON CACHE BOOL "" FORCE)']
    for key, spec in pins["mlx"].items():
        file = cache / spec["file"]
        name = spec["dir"]
        if not re.fullmatch(r"[\w.-]+", name) or not re.fullmatch("[a-z_]+", key):
            raise ValueError("Unsafe dependency identifier")
        if file.suffix == ".zip":
            with zipfile.ZipFile(file) as z:
                for member in z.namelist():
                    if inside(deps, member).relative_to(deps).parts[0] != name:
                        raise ValueError(member)
                z.extractall(deps)
        else:
            with tarfile.open(file) as tar:
                for item in tar:
                    if (Path(item.name).parts[0] != name or not (item.isreg() or item.isdir())):
                        raise ValueError(item.name)
                tar.extractall(deps, filter="data")
        settings.append('set(FETCHCONTENT_SOURCE_DIR_' + key.upper() +
                        ' "$' + '{CMAKE_CURRENT_LIST_DIR}/mlx-extra/' + name + '" CACHE PATH "" FORCE)')
    (root / "offline.cmake").write_text("\n".join(settings) + "\n")


def expand(path):
    """Inline audited fragments in the appropriate upstream namespace."""
    def replace(match):
        return inside(PROJECT / "optimizations/glimmer/common", match[1].decode()).read_bytes()
    return re.sub(rb"^// @shared ([a-z_]+\.inc)\n", replace, path.read_bytes(), flags=re.M)


def apply_group(area, group, tree, spec):
    paths = spec["files"]
    for name, desc in paths.items():
        path = inside(tree, name)
        if "checkout" in desc:
            if (group != "python" or area != PROJECT / "optimizations/glimmer/turbo"
                    or name not in (CHAT, "_m5_requests.py") or desc["checkout"] != PACKAGE + name
                    or "copy" in desc):
                raise ValueError(f"Unexpected direct source: {name}")
        if desc["before"] is None:
            if not ("copy" in desc or "checkout" in desc) or path.exists() or path.is_symlink():
                raise ValueError(f"Unexpected existing file: {name}")
        elif "copy" in desc:
            raise ValueError(f"Cannot overwrite an existing file: {name}")
        else:
            checked(path, desc["before"])

    if "patch" in spec:
        data = checked(area / (group + ".patch"), spec["patch"]).read_bytes()
        # Fail closed on undeclared patch targets. Do not walk up to a user's
        # Git checkout when the output directory is inside the project.
        files = re.findall(rb"^diff --git a/(\S+) b/(\S+)$", data, re.M)
        expected = [(k.encode(), k.encode()) for k, v in paths.items()
                    if "copy" not in v and "checkout" not in v]
        if files != expected:
            raise ValueError(f"Wrong patch inventory: {area}")
        env = {"PATH": "/usr/bin:/bin", "GIT_CEILING_DIRECTORIES": str(tree.parent),
               "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
        for check in (["--check"], []):
            subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", "-p1", *check],
                           input=data, cwd=tree, env=env, check=True)

    for name, desc in paths.items():
        path = inside(tree, name)
        if "checkout" in desc:
            source = checked(inside(REPO, desc["checkout"]), desc["after"])
            shutil.copyfile(source, path)
        elif "copy" in desc:
            source = inside(PROJECT, desc["copy"])
            if not any(source.is_relative_to(d) for d in (area, PROJECT / "optimizations/glimmer/common",
                                                            PROJECT / "checks/shared")):
                raise ValueError(f"Cross-variant dependency: {source}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as out:
                out.write(expand(source))
        checked(path, desc["after"])


def prepare(kind, root, wheel, cache, pins):
    extract(root, cache, pins)
    frontend = root / "overlay/muse_inference"
    # Keep the wheel-only vendor tree and assets. Exact, test-exact and
    # test-reference deliberately retain the verified upstream chat adapter.
    frontend.mkdir(parents=True)
    for directory in ("_native", "_vendor", "tokenizers"):
        shutil.copytree(wheel / directory, frontend / directory,
                        ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copyfile(wheel / CHAT, frontend / CHAT)
    for name, path, sha in shared_frontend():
        dest = inside(frontend, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checked(inside(REPO, path), sha), dest)
    spec = read(PROJECT / "wheel.lock.json")
    if inventory(frontend) != (spec["files"] | spec["checkout"]):
        raise ValueError("Copied frontend failed validation")
    check_config(wheel / CONFIG, frontend / CONFIG)
    trees = {"native": root / "src/executorch", "python": frontend}
    pinned = {"overlay/muse_inference/" + CONFIG: spec["checkout"][CONFIG]}
    for layer in LAYERS[kind]:
        area = PROJECT / layer
        for group, spec in read(area / "layer.json").items():
            apply_group(area, group, trees[group], spec)
            for name, desc in spec["files"].items():
                pinned[str((trees[group] / name).relative_to(root))] = desc["after"]
    # Run last, after validating the complete native source of the selected
    # release. Only loader fallback handling changes, never MLX arithmetic.
    common = PROJECT / "optimizations/glimmer/common"
    portable = read(common / "portable.json")
    path = "backends/mlx/third-party/mlx/mlx/backend/metal/device.cpp"
    target = "exact" if kind in ("exact", "test-exact") else "stock"
    apply_group(common, "native", trees["native"],
                {"patch": portable["patch"], "files": {path: portable[target]}})
    pinned["src/executorch/" + path] = portable[target]["after"]
    return pinned

