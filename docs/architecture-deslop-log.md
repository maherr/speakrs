# Architecture debt log

**Last updated:** 2026-12-19 18:08 -0500

**35 opened, 29 paid, 6 carried.** The first pass paid 28 candidates after `444271d` and recorded seven carries at `dbbb1f0`. One retry paid C5 as P29 in `fcb2719`. The six remaining items include two tooling gaps. Ledger commits are separate from candidate payments.

## Review scope

The starting tree was clean. No repository instructions, glossary, ADR directory, prior review log or pause marker existed. History spans five commits. The CLI changed three times. The reproducer, root manifest and lockfile changed twice each. The library arrived in one import.

The scan covered file history, interfaces, call sites, tests and duplicate blocks across the 64 original Rust files. The final scan included 67 Rust files. Detailed review concentrated on the binaries and their library paths. This is an inventory of the evidence found, without a line-by-line audit claim.

The deletion test favored a single owner for model sets, session lifetime, batching and output. The shared loader earns its interface in both binaries. The output writer had just one storage adapter, so removing that seam kept the ndarray assignment local. The two example front ends still show their own argument and usage handling. That small repetition keeps each example readable on its own. No public Rust function changed its parameters or return type.

## Paid

| ID | Commit | Outcome |
| --- | --- | --- |
| P01 | `94eff47` | Parse aliases once and use the library mode for loading, logging and JSON. |
| P02 | `4280fa9` | Use one optional stub loader and retain its handle in both binaries. |
| P03 | `9fa7b88` | Return sample errors for truncated integer and float WAVs. |
| P04 | `f49ef96` | Apply the half-second merge gap in the pipeline. Serialize its turns and count borrowed labels. |
| P05 | `549b88e` | Move the required split tail into the manager. Preserve the separate CUDA cache. |
| P06 | `83088ee` | Use one session builder in the reproducer, keeping CPU and MIGraphX provider choices distinct. |
| P07 | `c75332d` | Share batch-file discovery on load and reset. Delete the unused segmentation GPU builder. |
| P08 | `5006b9b` | Drop unreachable CUDA graph and filter-bank branches. Share ORT setup across model types. |
| P09 | `40ef857` | Share window counting, avoid the offset vector and reject steps shorter than one sample. |
| P10 | `fc85208` | Assign ndarray views directly. Remove the single storage adapter and unused split profiling tag. |
| P11 | `3578ca5` | Give slice, column and streaming masks one strict speech threshold. |
| P12 | `56ece1c` | Use the owned pipeline and checked PCM decoding in all four examples. |
| P13 | `a66da5b` | Correct CLI, runtime, cache, example and fork documentation. |
| P14 | `3954319` | Replace the whole ORT session set and its batch options only after a successful load. |
| P15 | `e0bb3f2` | Use the selected rows directly and exercise the production training filter in the fixture test. |
| P16 | `40190cd` | Align the two vendored OpenSSL pins with the root lockfile for OpenSSL 4. |
| P17 | `792172d` | Propagate startup, inference and JSON output errors to the CLI exit status. |
| P18 | `7e8883c` | Discover the 32-window multi-mask model used by the downloader and tensors. |
| P19 | `d3abb3f` | Measure dispatch and readback once and reuse the resulting batch vector. |
| P20 | `ab34a9a` | Keep the validated runtime loaded through ORT initialization. Resolve the path once and isolate missing-library tests. |
| P21 | `d6baa9b` | Select the embedding path from the loaded model. Remove duplicated routing and redundant tail loops. |
| P22 | `2658ca7` | Reject incomplete streams and preserve the originating worker failure. |
| P23 | `ee45325` | Share dispatch for full and partial batches. Leave zero fill to the backend. |
| P24 | `7256f8d` | Count single calls, batches and decode time accurately across flushes. |
| P25 | `7a9705a` | Restrict Rayon to CoreML. The root dependency graph dropped five packages. |
| P26 | `972b491` | Resolve the two outstanding rustfmt diffs after the changes. |
| P27 | `ba7f559` | Share split batching across sequential and concurrent inference. Retain features only for pending masks. |
| P28 | `44fe2b8` | Use one private timing macro in both model loaders. |
| P29 | `fcb2719` | Resolve every required file under one snapshot root, then check the complete set before loading. See [C5 retry](#c5-retry). |

## C5 retry

**Paid.** The retry started on a clean `main` at `dbbb1f0`. Both CLI startup and pretrained library loading use `ModelManager::ensure`. Previously the manager kept the first path and discarded later paths. A local cache reference change between lookups could return a stale or incomplete directory. A directory occupying a required file path could also pass the cache check.

The manager now stops on the first mismatched path and checks that every required entry is still a file at the end. It compares logical paths so shared blob symlinks remain valid. It keeps the existing public interface, requested file sets, cache locations and backend selection. There is no automatic retry or extra model fetch. This checks directory consistency at resolution time. It cannot authenticate manually copied files or protect them from later filesystem changes.

- **Mixed revisions.** Disposable cache references changed after the first or ninth lookup. Both previously accepted complete but mixed resolutions now fail with a snapshot error. An incomplete first revision also fails before inference. The retained tests exercise all 68 possible later lookup positions across the three distinct manifests, stop at the mismatch, reject a directory in place of nested CoreML weights and catch removal of a previously resolved file.
- **Partial directories.** All 11 CPU CLI cases matched their expected outcomes. Complete base and multi-mask sets worked. Removing the optional batch still allowed single-window use. A filter bank plus a multi-mask file without the single tail still fails at initialization. A multi-mask model without the filter bank still fails when features are requested. The retry preserved these existing errors to avoid changing which backend produces embeddings. Failed reload retained the working filter bank. Removing and restoring the batch changed the reported size from 32 to 1 and back.
- **Isolation.** The retry used locked, offline Cargo builds with an isolated network namespace, synthetic ONNX models and a disposable manifest selecting the installed system OpenBLAS. The tracked static OpenBLAS configuration and both lockfiles are unchanged. The first pass exercised the static build. No live model hub, GPU hardware or upstream reference data was used for the retry.

## Carried

- **C1. Upstream fixtures** (`vendor/speakrs/fixtures/`) The package omits the recordings, models and Python reference arrays used by 13 tests. Synthetic outputs cannot establish parity with those references. Restore the matching upstream 0.3.1 fixtures and run the full library suite.
- **C2. CoreML paths** (`vendor/speakrs/src/inference/{coreml,embedding/native,segmentation/parallel}`, `pipeline/chunk_embedding`) The Apple-only paths still duplicate native model lookup and the 589-frame mask loop. Their worker ordering and buffer lifetimes need an Apple runtime. Compare sequential and parallel CoreML runs before consolidating those paths. Check native tracing after the loader change.
- **C3. CUDA parity** (`vendor/speakrs/src/inference/embedding/{batch,load/sessions}.rs`) Synthetic CPU models verify shape selection. They cannot verify NVIDIA kernels, memory peaks or numerical accuracy. Compare both CUDA modes on the real model set, including full batches, short tails and reloads.
- **C4. MIGraphX lifetime and cache** (`vendor/speakrs/src/inference/embedding/session.rs`, `src/bin/ort-migraphx-repro.rs`) The cache checks for a nonempty sibling file. The CPU worker fix does not prove cache compatibility or GPU process teardown. Check cold and warm starts, model replacement, memory during reset and process exit with the matching AMD runtime.
- **C6. Rust Tear coverage** (`tests/`, `vendor/speakrs/src/pipeline/tests.rs`) The available Tear runbook clears TypeScript local hosts on another platform. Its Rust adapter is unqualified here. Replay the mask, stream and reload properties through an admitted Rust adapter when available.
- **C7. pstack-tdd availability** (`tests/`) The named skill was absent from the installed skill locations. Native test-first checks ran in its place. Verify the skill source outside this repository before using it on the next pass.

### Missing reference tests under C1

The unfiltered run failed on the same 13 absent-file cases before and after the source changes. None were changed to pass by skipping missing data.

| Test module | Failing tests |
| --- | --- |
| `clustering::ahc` | `cluster_matches_python_fixture` |
| `clustering::plda` | `batch_matches_single`, `transform_from_models_has_expected_shapes`, `transform_matches_python_fixture` |
| `clustering::vbx` | `cluster_vbx_matches_python_fixture` |
| `pipeline` | `assign_embeddings_matches_python_fixture`, `borrowed_pipeline_new_with_config_stores_custom_default_config`, `extract_embeddings_matches_python_fixture`, `filter_embeddings_matches_python_fixture`, `pipeline_builder_applies_custom_default_config_to_build`, `run_inference_only_plus_finish_matches_run_with_config` |
| `powerset` | `hard_decode_matches_fixture`, `mapping_matrices_match_fixtures` |

## Verification

- Both manifests passed formatting and all-target Clippy with warnings denied. The root suite passed 6 tests. The dynamic library build with CUDA and MIGraphX passed 62 ordinary tests after the retry (60 on the first pass) and 7 doctests. The opt-in native worker test passed separately with ONNX Runtime 1.26.0. The optional metrics suite passed 9 tests. The unfiltered library command remains red for C1.
- Checked dynamic loading alone, with each GPU feature separately, with both, and without default features. Confirmed that CoreML still selects Rayon. These are build and resolution checks.
- Native cases cover 50 flag pairs, 4,440 window layouts and 2,601 threshold combinations. A truncated WAV formerly panicked. A full output device returned a write error with exit status 1.
- Disposable synthetic ONNX models and WAVs exercised the installed CPU runtime. CLI JSON matched the baseline apart from elapsed time. All four example outputs matched byte for byte. Sequential and concurrent results matched for 16 combinations of durations and session variants plus five split-model cases with three speakers crossing a batch. The two failing-model controls surfaced the originating error.
- The worker originally crashed after successful inference. It joined cleanly in ten fresh processes after the handle fix. Session reset retained the last good batch size on a failed replacement. Holding the old set until success can increase peak memory during reload. JSONL fields and timing order were checked on single and batched calls. Debug tracing now names the 32-window multi-mask batch correctly and omits the previous native placeholder timers.
- The synthetic model checks were local experiments. The test suite retains the generated input properties and the opt-in worker regression. The model binaries and temporary harnesses are outside the tracked source.

Run from the repository root with a compatible shared runtime for the last command.

```sh
cargo test --locked --all-targets
cargo test --locked --manifest-path vendor/speakrs/Cargo.toml --features load-dynamic,cuda,migraphx --lib
cargo test --locked --manifest-path vendor/speakrs/Cargo.toml --features load-dynamic,cuda,migraphx --doc
ORT_DYLIB_PATH=/path/to/libonnxruntime.so cargo test --locked --manifest-path vendor/speakrs/Cargo.toml --features load-dynamic,cuda,migraphx --lib runtime_initialized_on_a_worker -- --ignored
```
