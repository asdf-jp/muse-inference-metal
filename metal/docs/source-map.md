# Reading the source tree

This fork’s `main` branch descends from upstream `main` at `2593f4f4ffe11e0786decd688aa620b3f4abf5c8`. The pinned Mac wheel is from the [rc7 release](https://github.com/meta-models/muse-inference/releases/tag/v0.1.0rc7), three upstream commits earlier. See [rc7 compatibility results](rc7.md). The fork uses `metal-v0.1.0` for its own source release. To compare with upstream from a full clone, use the rc7 commit ID below because the upstream tag is absent from this fork.

```sh
git diff --exit-code 0cad95b10701044ebd21a02d49736fc519d7fbbc 2593f4f4ffe11e0786decd688aa620b3f4abf5c8 -- python/src/muse_inference models.yaml packaging/native third-party/executorch
git merge-base --is-ancestor 2593f4f4ffe11e0786decd688aa620b3f4abf5c8 HEAD
git diff 2593f4f4ffe11e0786decd688aa620b3f4abf5c8 HEAD -- python/src/muse_inference
```

## Two launchers and one HTTP application

Use [Gemma](gemma4-runtime.md) for MLX safetensors or Glimmer for the ExecuTorch export. Each launcher imports the rc7 server in its own environment. Glimmer uses the native batching adapter. Gemma supplies a serving factory to the same HTTP application and keeps its build, template, draft and cache management separate. No model auto-detection or worker replacement is needed.

## Glimmer source layout

Both Glimmer variants use the same branch. Run the build from `metal/` in a checkout or in the [source archive](distribution.md#source-package). The builder also reads the parent directory. The archive requires neither Git history nor a submodule checkout.

```text
repository root
├── python/src/muse_inference/    shared app and Turbo chat changes
├── models.yaml, default_config.toml, packaging/native/CMakeLists.txt
└── metal/
    ├── gemma4.py                 MLX launcher
    ├── optimizations/gemma4/     Gemma runtime, input locks and kernels
    ├── glimmer.py, scripts/      build, validate and run
    ├── optimizations/glimmer/
    │   ├── common/               hardware checks, tokenizer and loader
    │   ├── exact/                Exact native and vendor changes
    │   └── turbo/                Turbo native and vendor changes
    ├── checks/                   Glimmer fixed-history builds and Gemma checks
    └── .local/<variant>/build-*/ generated locally, excluded from Git
```

## What comes from this checkout

The [builder](../scripts/prepare.py) checks the shared application files and configuration against the [rc7 wheel inventory](../wheel.lock.json). It uses the [native CMake file](../../packaging/native/CMakeLists.txt) from this checkout. Manifest entries under `@repo/` track the parent files each build actually takes. Only `default_config.toml` has a separate checkout hash. The build checks both files and parses them to verify that the only change from the wheel is `backends.cuda.dflash` switching from false to true. The verified wheel supplies bundled vendor code, native resources, tokenizers and the original chat adapter.

Only Turbo replaces the chat adapter with [the edited source](../../python/src/muse_inference/_glimmer_chat.py) and adds [request helpers](../../python/src/muse_inference/_m5_requests.py). The Turbo recipe checks both files by digest. The bundled Glimmer 1.5 template keeps its defaults. An external template controls its own defaults when the request omits the reasoning effort. Exact and both test recipes retain the upstream adapter.

The remaining Python patches target wheel-only vendor files. Native patches apply to isolated, pinned copies of ExecuTorch and MLX. The upstream submodule pointer stays intact. Normal builds fetch 22 source archives. The optional notice audit also fetches the original Muse release for comparison.

## How the builds differ

Both builds use the same official INT4 weights. Exact uses the wheel’s Metal library and preserves the reference calculation order on the tested paths. Turbo builds its own Metal library and registers M5 Ultra kernels. It can reuse INT8 views of immutable KV history, select mixed-precision attention and adapt DFlash proposals to the batch. [Numerical differences](data/history/README.md#turbo-numerics)

## Where a change belongs

| Area | File or layer | Why |
|---|---|---|
| Downloads, model and interpreter checks | [core.py](../scripts/core.py) | Shared dependency and digest policy |
| Archive and source assembly | [prepare.py](../scripts/prepare.py) | Reject unexpected source bytes and undeclared patch targets |
| Registry selection and compilation | [native.py](../scripts/native.py) | Explicit Helion source list, device headers, toolchain and link checks |
| Build activation | [build.py](../scripts/build.py) | Per-variant generation, file inventory and atomic pointer |
| CLI and launch | [glimmer.py](../glimmer.py), [runtime.py](../scripts/runtime.py) | Validate the complete package, isolate Python, set only the intended worker policy |
| GPU eligibility | [hardware](../optimizations/glimmer/common/hardware.inc), [qualification](../optimizations/glimmer/common/qualify.inc) | IOKit core count, Apple family, NAX and device name |
| Tokenizer identity and split predicate | [tokenizer.inc](../optimizations/glimmer/common/tokenizer.inc) | Shared byte checks and safe boundaries. Expanded in the variant's own namespace. |
| Metal library loading | [common patch](../optimizations/glimmer/common/native.patch) | Avoid falling back to an unrelated shader file in a developer's build tree |
| Exact numerics | [layer](../optimizations/glimmer/exact/layer.json), [native patch](../optimizations/glimmer/exact/native.patch), [support files](../optimizations/glimmer/exact/files/) | Sampling order, proposal verification, attention, row packing, scheduler and cache |
| Turbo numerics | [layer](../optimizations/glimmer/turbo/layer.json), [native patch](../optimizations/glimmer/turbo/native.patch), [support files](../optimizations/glimmer/turbo/files/) | Adaptive DFlash, lookup, mixed precision, KV, scheduling and registry |
| Request handling | [Exact](../optimizations/glimmer/exact/python.patch), [Turbo](../optimizations/glimmer/turbo/python.patch) | Differences in token counting, serving protocol, streaming and state |
| Optional comparison layer | [reference](../checks/reference/), [observed Exact](../checks/observe/), [shared observation](../checks/shared/) | Test-only trace and fixed-history code, never part of either deployable binary |

The patches modify `MLXInterpreter.h` and other overlapping files in different ways. Applying both sequentially or selecting approximate math with a runtime switch would weaken isolation. Each build starts from a fresh tree and applies a single production recipe. The additional observation layer is available only through the separate verification path.

For each recipe, an existing file has immutable `before` and `after` digests. New files use `before: null` and a source under `files/` or a shared location. A line starting with `// @shared` names a common source fragment. Patch context and fragment digests are checked before compiling. After the branch-specific checks, the loader patch is applied to either the upstream or Exact version of MLX's device implementation. Only library fallback and error handling differ in that final step.

## Inspect a built tree

Run the [installation steps](build.md) first. Inspect the path printed by `check`. Each generation's `src/executorch` shows exactly what CMake compiled, and `overlay/muse_inference` contains a copy of the pinned wheel's Python package with the chosen changes. The local `manifest.json` includes file hashes and linked libraries. Keep build logs, packages and manifests local.

```sh
python verify_builds.py
python glimmer.py build --variant exact --work .local/replica --archives .local/archives
python glimmer.py build --variant turbo --work .local/replica --archives .local/archives
python verify_builds.py --other .local/replica
```

This checks for cross-variant file links, device-specific strings, the optional observer marker and shared pins. The second check additionally compares the executable code section and Metal library of each variant across two roots. The full executable SHA-256 is reported separately. With Xcode 27.3, changing the build root or relinking can change call stubs, UUID and code signature even with identical machine code in `__TEXT,__text`. A code-section hash alone is insufficient evidence of numerical compatibility. Use the generated-ID and fixed-history checks as well.

To update a dependency patch, regenerate its unified diff from pinned sources. Review the changed files and notices before updating recipe hashes. Keep model-specific changes under `optimizations/<model>/`.
