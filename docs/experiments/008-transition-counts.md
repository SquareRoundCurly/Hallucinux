# Goal 008 | Guest transitions through shutdown

A conventional V8 run of the [pinned minimal kernel](008-minimal-kernel-target.md)
reached the shell prompt after **218,584,917** estimated guest transitions.
The seven queued commands took the run through `proc_exit(0)` at
**284,026,934** transitions. These counts budget a neural run of this specific
workload. Claims about execution from weights require separate
[live driver evidence](008-live-driver.md).

## Measured boundaries

The profiler recorded all 1,544 import requests in sequence. Each total includes
13 module-start steps. Import IDs start at zero. Console rows identify the
first write completing the indicated token, which can span several writes.

| Observation | Import ID | Guest transitions |
| --- | ---: | ---: |
| First Linux console bytes | 12 | 1,436,463 |
| Root filesystem mount message | 149 | 1,940,575 |
| First task switch | 152 | 2,133,645 |
| Kernel announces `Run /init as init process` | 671 | 23,537,626 |
| Init script emits `NEURAL_LINUX_INIT` | 992 | 194,142,255 |
| First `neural-linux# ` prompt | 1,033 | 218,584,917 |
| `uname -a` output | 1,093 | 225,958,548 |
| File read prints `WORKSPACE_PERSIST_OK` | 1,301 | 250,966,614 |
| `expr 19 + 23` prints `42` | 1,385 | 261,206,906 |
| Child shell prints `CHILD_EXEC_OK` | 1,471 | 275,101,397 |
| Kernel reports power down | 1,542 | 284,022,254 |
| Host receives `proc_exit(0)` | 1,543 | 284,026,934 |

The kernel announcement precedes the init script's own output by 170,604,629
steps. A long pause between imports is expected here. The longest interval
was 13,561,136 steps between imports 746 and 747. Reaching a step limit between
imports gives a partial observation. Only a later import can confirm the next
boundary. Changes to the kernel, input bytes, IRQ timing, memory capacity,
clock or entropy source can change these counts.

## Reproduce the profile

Use the [minimal source build](008-minimal-kernel-target.md) with its pinned
host tree. The experiment used Node v24.21.0 with JSPI, one guest CPU and
16 MiB RAM. The profiler adapts a temporary copy of the exact
[host oracle](008-host-abi.md) after checking its SHA-256. It writes the
instrumented module and all intermediate traces to a temporary directory.
The original module and existing traces stay unchanged. Choose a new
`--output` path to retain multiple runs.

```sh
./scripts/uv run --locked --offline python scripts/profile_unkernel_transitions.py \
  --output artifacts/unkernel/transition-counts.json
```

Adding `--reference artifacts/unkernel/host-replay/reference.json` cross-checks
the [independent IR replay](008-live-driver.md#checking-the-recorded-events-offline).
The measured run matched initialization and all 13 import totals and deltas
through the first console request. The Python profiler never loads a neural
checkpoint. The live runtime never reads this profile. Use the profile only
with the offline verifier after recording the live events.

```sh
./scripts/uv run --locked --offline python scripts/verify_unkernel_continuation.py \
  artifacts/unkernel/driver/first.jsonl \
  --transitions artifacts/unkernel/transition-counts.json
```

The verifier also needs the ordinary host trace and the matching model
provenance. Supply additional trace files in chronological order for resumed
runs. Use `--require-complete` to require shutdown.

## Counting rules

The profiler decodes Wasm instructions with the project audit reader. It adds
a mutable i64 global to a private copy and increments it once per straight-line
sequence by the number of lowered guest instructions in that sequence.
V8 selects the actual branches, loops, table targets and task continuations.
No instruction counter, observer or instrumented kernel is part of the model.

- `block`, `loop` and interior `end` delimit control regions at zero cost.
  `if` costs one conditional jump. The true arm executes the jump at `else`.
  Calls and branches count before transfer, including calls that never return.
- The function's final `end` costs one lowered return. A same-result wrapper
  block directs branches to the function label through that return while an
  explicit `return` bypasses it. This preserves existing branch depths.
- An import request contributes one extra `host.call` in the imported function.
  An observed return contributes one more guest step to pop its import frame
  before the next request. A suspended task incurs that step only when resumed.
  A discarded task never incurs it. Host response transport itself costs zero
  guest steps. At exit the count is 284,023,878 steps in defined functions,
  1,544 import requests and 1,512 returns.
- Static accounting yields 805,379 retained instructions. The model reserves
  PC zero and appends a return sentinel to each function. Summing preceding
  instruction counts and sentinels independently gives global PC 8,093 for
  `ret_from_fork` and 8,378 for `_start`. The counters cover completed paths
  in this successful run. A trap inside a partially counted sequence would
  require separate instrumentation.

## Reading the evidence

The JSON schema is `neural-vm.unkernel-transitions.v1`. Each
`boundaries[call_id]` includes the original journal sequence, import identity,
`guest_transitions_total`, `guest_transitions_since_previous`, and the two
cumulative components `defined_transitions` and `host_stub_transitions`.
The first delta excludes initialization. A live `before_host` and its matching
`after_host` share the same cumulative total.

Each `pre` and `post` object records a SHA-256 of all guest RAM and both live
mutable globals in the host journal's format. For a switch or exit, `post`
captures the immediate suspension. An older continuation can resume later.
The profiler made 3,088 full memory observations. These observations cannot
establish equality of private frames or intermediate register values between
imports.

The instrumented run matched the pinned 3,366-event journal, 3,375 stdout
bytes, initial and final RAM digests, task lifecycle and clean halt. The
instrumented module including debug exports had SHA-256
`0725d423caef80c804b4deeaba296087ea17a4233c4a25e61e9c5f3f4c65902a`.
The SHA-256 of the compact, sorted JSON encoding of the entire boundaries
array was `3e9fbaef1fa35b80f4b10dc9e0037ecd61cc007d8b9a0b115e3398216fb95964`.
This digest is independent of the optional reference report's timing fields.

```sh
./scripts/uv run --locked --offline python - <<'PY'
import hashlib, json
from pathlib import Path
profile = json.loads(Path("artifacts/unkernel/transition-counts.json").read_bytes())
data = json.dumps(profile["boundaries"], sort_keys=True, separators=(",", ":")).encode()
print(hashlib.sha256(data).hexdigest())
PY
./scripts/uv run --locked --offline pytest -q tests/test_unkernel_transitions.py
```

The focused tests compare instrumented Wasmtime executions to the original
typed IR on small guests. They cover control flow, call boundaries, signed
counter encodings, suspended and dropped tasks, marker detection, source pins
and evidence preservation. They require no kernel build.
