# speakrs follow-up work

**Last updated:** 2026-12-21

## Waiting on

- [ ] **C2. CoreML paths** Compare sequential and parallel CoreML runs before consolidating those paths. Check native tracing after the loader change. [Evidence and reason](docs/architecture-deslop-log.md#carried)
- [ ] **C4. MIGraphX lifetime and cache** Check cold and warm starts, model replacement, memory during reset and process exit with the matching AMD runtime. [Evidence and reason](docs/architecture-deslop-log.md#carried)

## Completed

- [x] **C1. Upstream fixtures** Restore the matching upstream 0.3.1 fixtures and run the full library suite. [Result](docs/architecture-deslop-log.md#c1-reference-tests) Paid as P30 in `03d4f3f`.
- [x] **C5. Partial model directories** Test partial and mixed-revision directories before changing fallback behavior. Forcing a fallback can change which embeddings are used. [Evidence and reason](docs/architecture-deslop-log.md#c5-retry) Paid as P29 in `fcb2719`.

The [paid changes](docs/architecture-deslop-log.md#paid) are recorded by commit.
