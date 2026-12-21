# speakrs (maherr fork)

**Last updated:** 2026-12-19

`speakrs-cli` tells you who spoke when in a mono 16 kHz WAV file. [Witness](https://github.com/maherr/onnxruntime-migraphx-rdna4/tree/main/witness) uses this CLI. The library is a vendored copy of [avencera/speakrs](https://github.com/avencera/speakrs) 0.3.1 with local changes for inference and model loading.

## Build and run

```sh
cargo build --locked --release --bin speakrs-cli
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
target/release/speakrs-cli recording.wav > turns.json
```

Use a shared ONNX Runtime library compatible with the pinned `ort` 2.0.0-rc.12 crate and the selected execution provider. The [RDNA 4 build](https://github.com/maherr/onnxruntime-migraphx-rdna4) and [Witness installer](https://github.com/maherr/onnxruntime-migraphx-rdna4/blob/main/scripts/install-witness-stack.sh) cover the AMD setup.

| Flag | Execution mode | Segmentation step |
| --- | --- | --- |
| `--cpu` (default) | CPU | 1 second |
| `--gpu` or `--migraphx` | AMD MIGraphX embeddings | 1 second |
| `--cuda` | NVIDIA CUDA embeddings | 1 second |
| `--cuda-fast` | NVIDIA CUDA embeddings | 2 seconds |

`--mode` accepts the same names without the leading dashes. The last selection wins. The CLI runs segmentation on CPU in all four modes.

The first run fetches the required models. CUDA modes share a separate cache under `$XDG_CACHE_HOME/speakrs-cli/cuda-models` or `$HOME/.cache/speakrs-cli/cuda-models`. This keeps CUDA model variants out of CPU and MIGraphX discovery. On Unix, set `MIGRAPHX_TF_STUB_PATH` to override the optional MIGraphX stub location.

## Output

Standard output contains one JSON object. Each entry in `segments` has `start` and `end` in seconds and a `speaker` label. The CLI joins consecutive turns by the same speaker when the gap is strictly less than half a second. The other fields are `speakers` (distinct labels), `duration_secs`, `processing_secs` and `execution_mode`. Diagnostics go to standard error.

For RTTM, use the library's [diarize_wav example](vendor/speakrs/examples/README.md). For the standalone [_dl_fini reproducer](https://maherr.dev/rdna4-missing-rung/), run `cargo run --locked --bin ort-migraphx-repro -- --model path/to/model.onnx`. It defaults to MIGraphX and supports `--cpu` for comparison.

## Development

Run `cargo test --locked --all-targets` for the CLI. The library has its own manifest and lockfile. Its reference tests also need the downloaded model files linked at `vendor/speakrs/fixtures/models`. See the [architecture log](docs/architecture-deslop-log.md) for the full command and test coverage, and the [glossary](GLOSSARY.md) for terminology.

The CLI is MIT licensed. The library is Apache-2.0, by Praveen Perera. The import preserves the [original manifest](vendor/speakrs/Cargo.toml.orig) and [license](vendor/speakrs/LICENSE). It omits upstream Git history.
