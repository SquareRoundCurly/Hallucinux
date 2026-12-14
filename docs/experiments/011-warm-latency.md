# Warm-turn regression on a deployed bundle

The [Goal 011 check](../../scripts/benchmark_graft_warm.py) asks how long a
deployed model takes to perform the [Goal 010 workloads](010-benchmark.md).
Each run loads one complete bundle, including any learned router and
workspace or context experts. Its controls are the original prompt
checkpoint and the [published Goal 010 execution digests](../../examples/graft/goal-010.json).
Use the original paired harness to measure a speedup between source builds.

| Workload | Target | Goal 010 median |
|---|---:|---:|
| Save a five-digit number, full turn | ≤ 11 s | 8.544 s |
| Read it after a blind restore, full turn | ≤ 20 s | 12.303 s |
| `expr 19 + 23`, guest time | ≤ 22 s | 11.006 s |

## Reproduce

Use the [Goal 009 environment](009-base-model.md). Set the laptop to the
same performance profile as Goal 010. Reserve about 3 GB for the 16
snapshots, boundary logs and report. Run serially with an otherwise idle
machine and keep the sources and model files unchanged. The example uses
the Goal 010 selected bundle. Set `bundle` to the precise deployed file for
each additional run and choose a new output directory.

```sh
bundle=artifacts/goal010/selected/linux-135m.nvm
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  artifacts/unkernel/cuda-env/bin/python scripts/benchmark_graft_warm.py \
  --cpu 4 --rounds 5 --bundle "$bundle" --out artifacts/goal011/warm-control
```

The check pins the process to logical CPU 4 by default and sets one PyTorch
thread for each of intra-op and inter-op execution. The CPU decoder uses
FP32 and neural Linux uses FP64. Use `--rounds 1` for a short diagnostic.
Five rounds are required for an official threshold comparison.

The model first writes 12345 to a clean guest to warm its execution plan.
Each measured round starts a new workspace for a write, restores that
write's own snapshot with empty chat for a blind read, and starts another
clean workspace for arithmetic. The numbers and prompts come directly from
the [paired harness](../../scripts/benchmark_graft_latency.py). The model
answers the same question about France before each arithmetic timer starts.
The next request sees the actual response even when it differs from
`Paris`. The report records that difference. No expected command or
response is supplied to the model.

## Interpret the report

- `report.json` records full-turn, guest, generation, save, restore and
  prelude time separately. Turn time starts immediately before
  `GraftedLinux.turn` and ends when the final answer returns. Guest time
  uses the workspace transport's own duration. Restore, hashing, prelude
  and persistence are outside that measurement.
- `generations` includes the actual assistant frames, seconds, generated
  token counts including the end token, and mean milliseconds per token.
  Counts come from the decoder's output IDs when it renders each payload.
  Averages include the cost of processing the prompt and any routing.
  They do not measure each individual token's latency.
- `guest_exact` requires the original prompt and a single matching command,
  console bytes, tool text, status, transition count, import count, host
  boundary digest, initial state and final state. The logical state digest
  covers active and parked tensors, RAM and device state. `protocol_exact`
  additionally requires the original final answer and, for arithmetic,
  the exact direct prelude. Each mismatch is listed in `differences`.
- `measurements` describes only matching guest executions. If any attempted
  guest workload differs, `measured_within_target` is null for that
  workload. If only the language answers differ, the measured timing is
  still visible. `target_met` remains null unless the warmup and all five
  rounds for that workload satisfy the strict protocol.
- Require `complete` before using the scores. The report binds the source,
  bundle, adapter, prompt checkpoint and benchmarking files to SHA-256
  identities and checks all language tensors and the kernel before and
  after execution. A successful process exit indicates completed scoring.
  Look at the per-workload fields to decide whether targets were met.

This check excludes cold boot and fresh process startup. The
[original results](010-results.md) report both separately. The
[fixture tests](../../tests/test_benchmark_graft_warm.py) cover timing
boundaries, blind restores, alternate replies and digest mismatches.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/pytest -q tests/test_benchmark_graft_warm.py
```
