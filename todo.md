# speakrs follow-up work

**Last updated:** 2026-12-19 18:08 -0500

## Waiting on

- [ ] **C1. Upstream fixtures** Restore the matching upstream 0.3.1 fixtures and run the full library suite. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C2. CoreML paths** Compare sequential and parallel CoreML runs before consolidating those paths. Check native tracing after the loader change. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C3. CUDA parity** Compare both CUDA modes on the real model set, including full batches, short tails and reloads. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C4. MIGraphX lifetime and cache** Check cold and warm starts, model replacement, memory during reset and process exit with the matching AMD runtime. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C6. Rust Tear coverage** Replay the mask, stream and reload properties through an admitted Rust adapter when available. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C7. pstack-tdd availability** Verify the skill source outside this repository before using it on the next pass. [Evidence and reason](docs/architecture-deslop-log.md#carried)

## Completed

- [x] **C5. Partial model directories** Test partial and mixed-revision directories before changing fallback behavior. Forcing a fallback can change which embeddings are used. [Evidence and reason](docs/architecture-deslop-log.md#c5-retry) Paid as P29 in `fcb2719`.

The [paid changes](docs/architecture-deslop-log.md#paid) are recorded by commit.
