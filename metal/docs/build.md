# Building and testing on Apple silicon

[Quick start](../README.md) · [Source dependencies](../sources.lock.json) · [Python wheels](../requirements.lock) · [Model hashes](../model.lock.json)

This guide covers Glimmer Exact and Turbo. For Gemma, follow the [MLX installation and build](gemma4.md#install) in a separate virtual environment.

## What you need

Build for Apple silicon in a native arm64 terminal. The [rc7 package](https://pypi.org/project/muse-inference/0.1.0rc7/) requires macOS 26.2 or later. The tested configuration is an 80-core M5 Ultra with 256 GiB running macOS 27.0 (26A428).

| Tool | Tested version |
|---|---|
| Xcode, SDK | 27.3 (27C47), macOS 27.3 |
| Apple clang | 21.0.0, clang-2100.5.3.3 |
| Metal Toolchain | 27C47, Apple metal 32023.928 |
| CPython | 3.12.14, isolated venv |
| CMake, torch | 3.31.10, 2.15.0 |
| Git, curl | Apple Git 2.54.0, curl 8.7.1 |

Complete Xcode’s first launch. Install the Metal Toolchain from [Xcode Settings → Components](https://developer.apple.com/documentation/xcode/downloading-and-installing-additional-xcode-components) or run `xcodebuild -downloadComponent MetalToolchain`. Verify the environment in the terminal you will use for the build.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
uname -m
xcodebuild -version
xcodebuild -showComponent MetalToolchain
xcrun --sdk macosx metal --version
xcrun --sdk macosx --show-sdk-version
python3.12 --version
```

Allow 30 GiB for Python, both builds and the model, plus space for caches and logs. The model accounts for about 18 GB. Each additional build needs about 1 GiB.

## Fresh environment

Run these commands from the root of the [tagged checkout](../../README.md#get-started) or source archive. Use a path without spaces. The build reads the Python and CMake sources in the parent directory. No submodule checkout is needed.

```sh
cd metal
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
python -m pip check
python glimmer.py fetch
python glimmer.py build --variant exact --jobs 8
python glimmer.py build --variant turbo --jobs 8
python glimmer.py check --variant exact
python glimmer.py check --variant turbo
python -m unittest discover -s tests -v
```

The initial installation and `fetch` need network access. The build checks the [wheel hashes](../requirements.lock) and [source archives](../sources.lock.json). Afterward either variant can be compiled offline. [Source layout](source-map.md)

Use `--work /absolute/simple/path` consistently to keep all generations and models outside the checkout. For an offline build, use `--archives /path/to/archives` with both `fetch` and `build` to share verified, immutable inputs. To prepare Python wheels separately on a compatible host, use `python -m pip download --only-binary=:all: --require-hashes -r requirements.lock -d wheels` and then install with `--no-index --find-links=wheels`. Never share downloaded inputs without checking their licenses.

## Build outputs

Run `python glimmer.py check --variant exact` or `python glimmer.py check --variant turbo` to get the current generation name (`build-…`) and digests. With the default work directory, look under `.local/<variant>/<generation>/` for these files.

| Relative path | Purpose |
|---|---|
| `overlay/muse_inference/_native/muse_glimmer_batching_worker` | Compiled arm64 worker |
| `overlay/muse_inference/_native/mlx.metallib` | Metal library used by this worker |
| `manifest.json` | Build inputs, output hashes and versions |
| `build.log` | Compiler and linker output |

Keep the entire generation in place. Run the [server](../README.md#run-a-local-server) through `glimmer.py serve` to select the corresponding Python overlay, worker and library. The model is only required for inference. The [offline record checks](recheck.md) and the build checks above can run without it.

## Managing builds

Each build has its own directory. The `current.json` pointer changes only after that variant builds successfully. Failed builds keep their logs. Leave a running server’s directory in place. After editing sources, rebuild and run `check` again.

- `.local/archives/` contains shared source downloads.
- `.local/exact/` and `.local/turbo/` contain separate build directories and current pointers.
- `.local/test-reference/` and `.local/test-exact/` are reserved for [score comparisons](recheck.md).
- `.local/models/metal-int4-text-vision/` holds the model.

## Model

Review the [model terms](distribution.md#model-and-tokenizer) before downloading.

```sh
python glimmer.py model --download
python glimmer.py check --variant exact --models .local/models
python glimmer.py check --variant turbo --models .local/models
```

The first command retrieves the pinned revision of [Meta's ExecuTorch model](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text-vision) and checks size and SHA-256. Use the provider's normal account flow if access is required. Keep credentials outside the tree. To reuse a complete local copy, use `python glimmer.py model --models /path/to/parent` and pass the same parent to `serve`, `regress.py` and the benchmarks. Serving performs no model downloads. Full verification at startup can take several seconds. Startup and file checks are excluded from the request benchmarks.

## Diagnosing a problem

| Symptom | Checks |
|---|---|
| No compatible wheel | Verify native arm64 and CPython 3.12. Use the complete pinned environment. |
| Metal executable cannot be found | Check `DEVELOPER_DIR` and the component in the **same terminal**. The command-line tools alone are insufficient. |
| Archive, wheel or patch mismatch | Stop. Check the URL, revision, OS and version, then use a fresh cache or environment. Do not turn off hash checks. |
| CMake or Metal fails | Inspect the first error in the generation's `build.log`. Use a short work path without spaces, reduce `--jobs` and verify free disk. |
| Unsupported device | Only `cores=80 Apple10=1 NAX=1 route=validated-shapes` is in scope. On this device Turbo also reports two registered cache kernel chains. |
| Bind error | Use a free unprivileged port. The launcher rejects port 8082 and always binds to 127.0.0.1. |
| Resource pressure or allocation error | Start with `--concurrency 1 --keep 1`. Stop the test when memory pressure increases. Do not infer multi-session capacity from the context limit. |
| Unexpected outputs | Check the model digest, full manifest, global slot cap, prefill geometry, actual cache hits, template date, seed and explicit sampling fields. See [compatibility](compatibility.md). |
