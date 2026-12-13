# Resume a recorded neural kernel run

The replay verifier can resume a run stopped by its guest transition budget.
Supply the raw session and its JSON report together. The session contains all
model-bound tensors. The report identifies the next host call, checked boundaries
and accumulated guest and external-response counts. Inference still uses only
the original frozen model and the external transport recording. The positional
kernel argument is ignored when using `--model`.

For example, the following command checks the original paused GPU session and
continues through the first console write on the fused CPU backend.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline \
  python scripts/verify_kernel_host_replay.py unused-wasm \
  examples/unkernel/minimal/first-console-replay.json \
  --model artifacts/unkernel/full-model/compact.pt --device fused \
  --resume-snapshot artifacts/unkernel/host-replay/neural-cuda-16000-session.pt \
  --resume-report artifacts/unkernel/host-replay/neural-cuda-16000.json \
  --max-steps 1420463 --progress-interval 50000 \
  --snapshot artifacts/unkernel/host-replay/continued-session.pt \
  --output artifacts/unkernel/host-replay/continued.json
```

For another invocation use the previous pair of outputs as the resume inputs,
choose distinct paths for the new outputs and specify a fresh budget. To start
from initialization, omit both resume arguments. A zero budget checks the pair
without executing guest instructions. The CLI exits with 2 for a planned budget
stop, 0 after verifying the first console boundary and 1 on a replay mismatch.
Progress intervals determine the largest uninterrupted run requested from the
model. Host requests always return control immediately. Snapshot files are
written at completion of an invocation, so choose the overall budget according
to how often a durable checkpoint is needed.

## Semantics

`--max-steps` counts additional guest transitions. A host call at the exact
budget limit still has its response checked and applied before the pause. The
next invocation resumes at the saved PC and skips all previously verified calls.
A mid-initializer continuation completes initialization, checks the entire
memory image and applies the external input once. An entry continuation starts
after those steps. The report retains the checked prefix and cumulative counts.
Execution and entry timings describe the current invocation. The
`resumed_from` object records the prior report digest, raw session digest and
prior counters.

Each new suspended report checksums the session file, canonical recording,
model provenance, complete counters, observations and final control state.
This detects mismatched or damaged files. These digests do not authenticate
untrusted data. The original 16,000-transition GPU report predates linked
cursors. Migration accepts only the pinned digest triple for that exact report,
its original raw session and its external recording. Newly generated report
and snapshot pairs can be resumed the same way regardless of machine paths.

## Verification on 2026-12-13

Reopening the original 16,000-transition pair with a zero budget preserved all
six raw tensor fields exactly. The new linked pair restored with the Wasm
compiler, Wasmtime, audit and reference modules unavailable. One fused CPU
transition then reached 16,001 total guest transitions, with the original two
external responses retained.

A small independent Wasmtime recording exercises multiple interruptions. These
occur during initialization, on entry, immediately after a response carrying
an i64 above 2^53 and within the next guest call. The resumed execution matches
the uninterrupted run in every raw tensor, boundary, counter and output byte.
The tests also reject changed recordings, altered cursors, omitted pairs,
completed runs and swapped snapshots from the same model before advancing it.
The real kernel's current execution evidence is in the
[full module report](008-full-module.md).


The longer resumed run in `artifacts/unkernel/host-replay/fused-final.json`
continued from the original GPU snapshot. It executed 1,420,463 more guest
transitions and 11 additional host responses. At 1,436,463 cumulative guest
transitions the first console fragment was `[    0.000000] L`. The resumed
invocation reported 43.44 seconds. This timing excludes the prior GPU run.
All 13 boundaries match the independent reference in import identity, cumulative
transition count, arguments, requested reads, pre/post RAM hashes, mutable
globals, operand values, frame indices and bases, external writes, response
bits and console bytes. This check compares the observed host boundaries.
It does not establish equality of all intervening per-instruction states.
