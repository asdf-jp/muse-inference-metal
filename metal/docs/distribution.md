# Source distribution and third-party inputs

[Notices](../../NOTICE.md) · [Per-file changes](../notices/inputs/file-map.csv) · [Native pins](../notices/inputs/sources.csv) · [Wheels](../notices/inputs/wheels.csv) · [Installation](build.md)

## Project license

Copyright 2026 ASDF Inc.

ASDF Inc. licenses its original contributions under the [Apache License, Version 2.0](../../LICENSE) (SPDX `Apache-2.0`). This covers the original portions of patches and source files, build and measurement tools, calibration tables, synthetic prompts and fixture generators, documentation, benchmark data, charts and the interactive viewer. It applies to the extent ASDF Inc. holds rights in those materials. No exclusive rights are claimed in individual facts or measurements.

For example, you can change a synthetic task and publish your own runs, translate the documentation, or include a chart in a commercial report. When redistributing covered material, include a copy of the license, retain applicable attribution and mark files you changed as described in [section 4](https://www.apache.org/licenses/LICENSE-2.0). For clarity, distinguish new measurements from the bundled measurements. No separate benchmark license or prior permission from ASDF Inc. is needed for uses permitted by the license.

Third-party excerpts and patches retain the applicable upstream copyright notices and terms. See [NOTICE.md](../../NOTICE.md). This license does not grant rights to separately obtained models, packages or trademarks. The inventory below describes the pinned inputs.

## Source package

The Git repository preserves upstream history, including upstream tokenizer assets, examples, media, wheel tooling and CI definitions. The table below describes the **separate Metal source archive**. A full clone or an automatically generated archive of the entire repository has a different scope. The model checkpoint is separate in either case.

To prepare a local archive of muse-inference-metal v0.1.0 from the [release tag](../../README.md#get-started), use the **repository root**, a clean checkout, and a new output name. Only tracked files at the specified revision are included. Review the file list and included notices after any dependency or source change.

```sh
git archive --format=tar.gz --prefix=muse-inference-metal/ \
  -o muse-inference-metal-source.tar.gz refs/tags/metal-v0.1.0 -- \
  LICENSE NOTICE.md README.md default_config.toml models.yaml \
  packaging/native/CMakeLists.txt python/src/muse_inference \
  tests/conftest.py tests/test_glimmer_serving_profiles.py metal
tar -tzf muse-inference-metal-source.tar.gz
```

For building, testing and auditing dependencies, use the extracted project or the checkout and change into `metal/`.

## Source distribution

| Item | In the Metal source archive | Before redistribution |
|---|---|---|
| Source changes | Unified diffs, hand-written files, embedded Metal source fragments, common build system and checks | Preserve the [notices](../../NOTICE.md), applicable licenses, change markings and copyright headers. A patch can reproduce upstream code. |
| Benchmarks | Synthetic tasks, fixture generator, settings, hashes, numeric records, figures, and instructions | The [project license](#project-license) covers the original work here. The included records allow [replotting](protocol.md) without raw replies, reasoning text, prompts from real users or external datasets. |
| Official weights and tokenizer | Links, checksums and loader only | Users fetch separately. No mirror or bundled download. Review the precise revision, packaging, model policy and any changes in the terms before proposing a mirror. |
| Python packages, complete upstream source or generated overlay | Version and digest manifests, attribution and selected license texts only | Users fetch directly. A copy of a wheel or a generated overlay includes additional third-party code and may include models' tokenizer files, other binaries and licenses. Audit it independently. |
| Workers, shader libraries, object files, SDK | Excluded | Review static and dynamic dependencies, file-level terms, availability of covered source, attribution and Apple agreements for the actual proposed package. Signing and notarization have not been attempted. |
| Local environment, logs and caches | Excluded | Keep credentials, host paths, native events, tool arguments, raw token sequences, model output, crash reports and tensors outside the export. |

## Model and tokenizer

Use the [pinned ExecuTorch repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/tree/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9). Its [LICENSE](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/LICENSE) is Apache-2.0. The repository also includes a [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/USAGE_POLICY.md). Read the [current version linked by Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) before access or use. It addresses the intended adult audience, unlawful or harmful uses, third-party rights and privacy, misleading uses and disclosure of known system risks. Treat model access and use separately from licensing the runtime. This project does not interpret the legal interaction of those documents or represent that a runtime license covers the model.

The [export provenance](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/blob/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text-vision/provenance/provenance.json) traces the [INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), [draft and vision projection](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF). Its export instructions refer to rc5. The serving baseline here is rc7. No re-export is needed. Obtain `metal-int4-text-vision/model.pte` and `pos_embed.bin` with `python glimmer.py model --download` or verify your own copy with `python glimmer.py model --models /path/to/parent`. The [manifest](../model.lock.json) pins both files. Keep any access tokens outside this tree.

The rc7 wheel provides the 1.5 template and tokenizer. Its `tokenizers/glimmer_1_5/README.md` identifies a shared vocabulary from [Glimmer 1.0](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/cec94fcfd6512f2cfe708138c32533b346ea4f69) and a [configuration source](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1b461a261934254dc8f8a1cdce71687c72498b50), with a different template and context size for 1.5. Use the locked wheel. Do not substitute a different tokenizer.

## Source obligations

| Origin | Terms for the source distribution |
|---|---|
| [Muse Inference 0.1.0rc7](https://pypi.org/project/muse-inference/0.1.0rc7/) | [Apache-2.0](../notices/inputs/Apache-2.0.txt) for the Muse layer. When redistributing, give recipients the license, prominently mark changed files, retain relevant source notices and pass on applicable attribution from any upstream NOTICE. The [modified Muse adapter](../../python/src/muse_inference/_glimmer_chat.py) and the [capacity](../bench/one_capture.py) and [scheduler](../bench/slot_control.py) launchers are marked. See [sections 3–6](https://www.apache.org/licenses/LICENSE-2.0) for the patent grant, termination conditions, attribution and trademark limits. No endorsement is implied. |
| [ExecuTorch](https://github.com/pytorch/executorch/tree/3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574) | [BSD-3-Clause](../notices/inputs/ExecuTorch-BSD.txt). Retain the copyright list, conditions and disclaimer in source. Reproduce them with any binary, in its documentation or accompanying materials. Do not use contributor names for endorsement without permission. Applies also to copied scheduler material and the patched `_vendor` files. The wheel's `_vendor/provenance.json` pins this revision, and its BSD notice matches the source. |
| [MLX](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879) | Include the [MIT copyright and permission text](../notices/inputs/MLX-MIT.txt) with copies or substantial portions. Preserve individual Apple credits. The loader targets `device.cpp`. Embedded source in Exact's `ox_attn.h` and native diff names eight Steel headers under [the pinned kernel directory](https://github.com/ml-explore/mlx/tree/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/kernels/steel). A repository-level license does not override file exceptions, e.g. [cexpf.h](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/kernels/cexpf.h) in the external build. |
| Generated kernel provenance | The four upstream M4/M5 Max registry headers record torch 2.15.0 and Helion [BF16](https://github.com/pytorch/helion/blob/b36ebfa3d5b7e820f45daad682e0827cd96807a5/LICENSE) and [Q4](https://github.com/pytorch/helion/blob/6b842c2cd013672e56447bab25d709acee13ba68/LICENSE) captures. Both Helion license files match [this BSD text](../notices/Helion-BSD.txt), SHA-256 `4fce2b0a1989015a96f625fe1eeed8d1450e35a4c7319a47f0788f7c54d2814f`. This records generator provenance. It does not assume that a generator's license automatically controls all output. |

The [23 source archives in the audit](../notices/inputs/sources.csv) include the upstream Muse reference. Only 22 are downloaded for compilation, which uses local Muse sources. [34 root and selected nested texts](../notices/inputs/source-files.csv) are preserved, including [additional inputs](../notices/inputs/native-inputs.txt). The rc7 wheel's native notice contains 25 sections matching corresponding upstream texts after trimming boundary whitespace. It does not cover every input of this build.

- Preserve MIT notices for the three nlohmann/json inputs, FP16, FXdiv, fmt and the MIT option for stb. Check the optional fmt exception before relying on it. For CPUinfo, pthreadpool, pocketfft, gflags, Meta C++ tokenizers and RE2 follow the individual BSD notices, including binary documentation and any endorsement limits.
- FlatBuffers, FlatCC (including its NOTICE), Abseil, SentencePiece and [Metal-cpp](https://developer.apple.com/metal/cpp/) have Apache-2.0 root terms. SentencePiece includes separate Abseil, darts-clone, esaxx and protobuf-lite terms. PCRE2 includes a BSD exception for specified binary uses and a separately licensed JIT. No exception is assumed here.
- Eigen is primarily MPL-2.0. Read its other COPYING files, including BSD, Apache and MINPACK. Both builds list `libeigen_blas.a` at link time and have 23 dependency files referencing Eigen. If distributing an executable containing MPL-covered code, make the corresponding covered source, including relevant changes, available under the MPL and tell recipients how to obtain it by reasonable means. Preserve notices. The [MPL, sections 3.1–3.4](https://www.mozilla.org/en-US/MPL/2.0/) and [Mozilla FAQ](https://www.mozilla.org/en-US/MPL/2.0/FAQ/) describe the file-level scope and larger works. Check the actual linked artifacts and arrange durable source access before distributing binaries. No Eigen files are patched here.
- The [Apple developer agreements](https://developer.apple.com/support/terms/) and applicable [Xcode and Apple SDK agreement](https://www.apple.com/legal/sla/docs/xcode.pdf) are separate from Metal-cpp. Install Xcode and the Metal Toolchain through Apple. Do not package those tools or SDK files in this source release.

## Audit records and limitations

The [Python inventory](../notices/inputs/wheels.csv) reports the exact 55 locked wheels and their declared licenses. [Wheel evidence](../notices/inputs/wheel-files.csv) indexes notice paths by digest, including vendored components. Check the underlying files before any wheel distribution. In particular, torch and NumPy list several licenses, certifi and tqdm involve MPL, and the `tokenizers` 0.23.3 wheel lacks a separate matched license file. Its [tagged source](https://github.com/huggingface/tokenizers/blob/v0.23.3/LICENSE) has Apache-2.0 terms. This Python package is distinct from Meta's C++ tokenizers. Do not infer blanket permission from a wheel's top-level classifier.

The [file inventory](../notices/inputs/file-map.csv) covers every recipe target and the two adapted launchers. `before` and `after` are stage-specific digests. Shared and optional layers can target the same file. The `review` column records attribution checks. Shared fragments are described in the [source map](source-map.md). The Turbo `q_reference.inc` table contains 13 × 256 query-scale statistics from synthetic calibration. `pair1.inc` contains 1,040 fitted draft-ranking coefficients from experimental traces. They are fixed, reviewable inputs, separate from the official checkpoint. The build needs no private generator, log or object file.

[Dependency counts](../notices/inputs/build-inputs.csv) use compiler `*.o.d` records, assigning each file to its most specific source pin. [Link inputs](../notices/inputs/link-inputs.csv) list distinct archive names, frameworks and libraries on each worker link command. Zero dependencies can mean configuration-only, code generation, an unselected component or missing coverage of non-C++ inputs. Linking an archive does not establish which sections survived. Neither list is a complete binary software bill of materials. Re-run after updating any input.

From `metal/` in a clean, locked environment after [building both variants](build.md), use a fresh destination for each export.

```sh
python -m pip download --only-binary=:all: --require-hashes -r requirements.lock -d .local/wheels
python glimmer.py fetch --include-reference
python audit_notices.py --archives .local/archives --wheels .local/wheels \
  --work .local --out .local/audit
diff -ru notices/inputs .local/audit
```

Omit `--work .local` to skip compiler records. Toolchain changes can affect the build and link inventories.

## Gemma models and tools

The source package includes the fork's Gemma code, synthetic text examples, recipes, schedules and verification tools. The [model lock](../optimizations/gemma4/models.lock.json) lists SHA-256 digests, revisions and sizes of external inputs. Users obtain the following assets separately and should check the applicable terms for their exact exports.

| Input | Provenance and scope |
|---|---|
| IT text model | The pinned [MLX Community 4-bit export](https://huggingface.co/mlx-community/gemma-4-31b-it-4bit/tree/696d436c404745a59f30e4939a658162b0a9e57f) identifies Apache-2.0. See [Google's model card](https://huggingface.co/google/gemma-4-31B-it) and [license page](https://ai.google.dev/gemma/docs/gemma_4_license). The fork uses the text weights, tokenizer and chat template. |
| Draft source | The pinned [MLX Community BF16 Assistant](https://huggingface.co/mlx-community/gemma-4-31B-it-assistant-bf16/blob/28e92270316e89288579ec59c17939541d9ca433/README.md) carries the `gemma` license tag. The [Google Assistant card](https://huggingface.co/google/gemma-4-31B-it-assistant) identifies Apache-2.0. Review this metadata difference and the [Gemma terms](https://ai.google.dev/gemma/terms) before use or redistribution. This project does not resolve the discrepancy or distribute an Assistant. |
| Optional mixed checkpoint | The local export identifies `exalandru/Gemma-4-31B-IT-Heretic-ARA-oQ4e`, [Heretic ARA](https://huggingface.co/trohrbaugh/gemma-4-31b-it-heretic-ara) and [oMLX](https://github.com/jundot/omlx) in its card. The card declares Apache-2.0. Availability and rights to this specific derivative have not been independently established. The user must supply an authorized copy. It can have substantially different behavior and safeguards. |
| Calibration | [Preparation](gemma4-runtime.md#assistant-preparation) derives draft files locally. Corrections are fitted with the chosen teacher on the included synthetic scenes. Neither raw conversations, tensor values, learned correction vectors nor derivative weights are in the archive. Keep the results private pending a separate review of the models and derived artifacts. |
| MLX-LM | [Pinned source](https://github.com/ml-explore/mlx-lm/tree/bd0c171d51c5791b9640688ae23b915cf3fdf4b5) for [optional checks](gemma4-checks.md) only. Its [license](https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/LICENSE) stays in the downloaded tree. |

Gemma imports the unmodified [muse-inference rc7 wheel](https://pypi.org/project/muse-inference/0.1.0rc7/) and links the locally installed MLX package. Its separate [lock](../optimizations/gemma4/requirements.lock), [52-wheel inventory](../notices/gemma4/wheels.csv) and [88 candidate notice files](../notices/gemma4/wheel-files.csv) cover the tested macOS arm64 environment. The `tokenizers` and `sentencepiece` wheels lacked a separately matched license file. See the tagged [Tokenizers](https://github.com/huggingface/tokenizers/blob/v0.23.3/LICENSE) and [SentencePiece](https://github.com/google/sentencepiece/blob/v0.2.3/LICENSE) sources. Counts and package metadata do not establish terms for redistribution of an assembled binary.

The optional OpenAI Python SDK test client has its own [lock](../checks/gemma4/client.lock), [16-wheel inventory](../notices/gemma4-client/wheels.csv) and [18 candidate notices](../notices/gemma4-client/wheel-files.csv). Some dependencies overlap the server lock. The two directories represent separate environments.

To audit from `metal/`, use the Gemma environment and fresh destinations. The audit reads ZIP members and compares package identities and digests without importing their Python code.

```sh
python -m pip download --only-binary=:all: --require-hashes \
  -r optimizations/gemma4/requirements.lock -d .local/gemma4/wheels
python -m checks.gemma4.wheels --wheels .local/gemma4/wheels --out .local/gemma4/audit
diff -ru notices/gemma4 .local/gemma4/audit

# Optional test client
python -m pip download --only-binary=:all: --require-hashes \
  -r checks/gemma4/client.lock -d .local/gemma4/client-wheels
python -m checks.gemma4.wheels --client --wheels .local/gemma4/client-wheels \
  --out .local/gemma4/client-audit
diff -ru notices/gemma4-client .local/gemma4/client-audit
```
