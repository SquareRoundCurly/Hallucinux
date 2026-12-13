# Goal 008 live neural Linux driver

The complete compact checkpoint emitted its first 16 Linux console bytes on
2026-12-13. The live host provided arguments, input, entropy, timestamps and I/O
acknowledgements. The driver took no Wasm source, host recording, memory image
or reference executor as input. A separate offline comparison checked the
resulting trace against the pinned conventional run and the independent IR
transition counts.

| Observation | Result |
| --- | --- |
| First stdout bytes | `[    0.000000] L` |
| Exact hex | `5b20202020302e3030303030305d204c` |
| Guest transitions | 1,436,463, including 13 during module initialization |
| Completed imports | 13 |
| Full 16 MiB RAM hashes compared | 28 |
| Time inside the first recorded driver run | 37.05 s |
| Final guest status | Running at PC 14, immediately after the host acknowledgement |

The model identity was
`78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b`.
The original live JSONL trace SHA-256 was
`0145b29ecfe141a5fc168da77a7620b21185bbb428b54665347a0d53e1cc460b`.
The final RAM SHA-256 was
`6f8a9758f08fb021bc338aa92f6cb7100259e2f745ed8412460a28938d8f27e0`.
The time includes the driver’s host checks and trace callbacks. Loading the
checkpoint, preparing the runner and saving the workspace occur separately.
This measurement used the fused CPU runner. Later runner changes can affect timing.

## Reproducing the first write

Use the [complete model](008-full-module.md) built with
`--circuit-backend compact` and the corresponding `.pt.provenance.json`.
Use the default per-expert schedule in the build script. The separately tested
`--outer-gates` option changes model identity and cannot restore this session.

The fused CPU runner needs `g++` with C++17 support. It compiles the packaged
tensor kernel into a temporary shared library before inference. The runner
reads the compact circuit wiring and coefficients from the frozen model and
operates on CPU PyTorch tensors in FP64. No guest code enters the C++ compiler.

```sh
./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  artifacts/unkernel/full-model/compact.pt \
  --device fused --max-steps 1600000 --chunk-size 500000 --stop-after-console \
  --command 'uname -a' \
  --command 'mkdir -p /root/work' \
  --command 'echo WORKSPACE_PERSIST_OK > /root/work/state' \
  --command 'cat /root/work/state' \
  --command 'expr 19 + 23' \
  --command '/bin/sh -c "echo CHILD_EXEC_OK"' \
  --command 'poweroff -f' \
  --trace artifacts/unkernel/driver/first.jsonl \
  --report artifacts/unkernel/driver/first.json \
  --save artifacts/unkernel/driver/first.pt
```

Each `--command` queues one UTF-8 line with a trailing newline. The host never
parses those lines. Use `--stdin-file PATH` for exact binary input. On the minimal
kernel the driver holds boot input until the module initializer returns, sets
the exported IRQ word through the [live host](008-host-runtime.md), then calls
`_start`. The console stream goes to stdout. Progress and the final machine-readable
summary go to stderr. The report retains the current invocation’s exact stdout in hex.

The run above stops on the first successful nonempty stdout delivery, before
the next guest instruction. Queued shell commands are still guest input at that
point. This first fragment alone establishes no shell or command execution.

## Checking the recorded events offline

If the reference report is missing, regenerate it from the pinned Wasm module
in a separate development process.

```sh
./scripts/uv run --locked --offline python scripts/verify_kernel_host_replay.py \
  artifacts/unkernel/minimal-build/output/kernel/vmlinux32.wasm \
  examples/unkernel/minimal/first-console-replay.json \
  --output artifacts/unkernel/host-replay/reference.json
```

Then compare the live trace to the independent evidence.

```sh
./scripts/uv run --locked --offline python scripts/verify_neural_unkernel_trace.py \
  artifacts/unkernel/driver/first.jsonl \
  --provenance artifacts/unkernel/full-model/compact.pt.provenance.json \
  --output artifacts/unkernel/driver/first-verified.json
```

The verifier checks the recording hash bound into the reference report, the
kernel and code-section pins, model identity, memory capacity, retained function
and IR instruction counts, and the complete ordered sequence through first stdout.
The 28 hashes cover initialization, input IRQ delivery and both sides of each
import. The verifier compares both mutable globals, import signatures and argument
bits, return values, exact external byte patches, guest transition counts and
console bytes. Host request buffers reside within the hashed RAM. The driver
does not extract all intermediate private frames or hash every individual guest
step. The offline tool compares recorded evidence and never feeds anything back
to the driver.

## Continuing the workspace

```sh
./scripts/uv run --locked --offline python scripts/run_neural_unkernel.py \
  artifacts/unkernel/full-model/compact.pt --device fused \
  --resume artifacts/unkernel/driver/first.pt \
  --max-steps 8000000 --chunk-size 500000 \
  --save artifacts/unkernel/driver/next.pt \
  --report artifacts/unkernel/driver/next.json
```

This additional budget took 151.29 seconds and brought the total to 9,436,463
guest transitions. The 1,925 cumulative console bytes and all 234 import names
in order matched the pinned conventional trace, including 24 task switches.
The last line was `VFS: Finished mounting rootfs on nullfs`. The driver
stopped at its step limit with eight parked tasks. The
[recorded evidence](../../examples/unkernel/minimal/neural-evidence.json)
includes the digest of the console prefix. Full RAM and argument checks cover
the first 13 calls only.

A repeat of the same continuation with `--trace` yielded an identical saved
workspace. The [conventional transition profile](008-transition-counts.md)
extends the comparison to every host boundary of the repeated run.

A driver checkpoint saves the boot phase, cumulative steps, completed import
count, pending initialization input, and the model-bound task and host workspace.
All private continuations, shared RAM/globals, FIFO, clocks, descriptors and
pending waits survive. Delivered console bytes are drained before saving. To
append new input on resume supply more `--command` lines. The runner is chosen
again on restore. The CLI accepts `cpu`, `cuda` or `fused` and each backend must
support the selected checkpoint. The driver format is
`neural-vm.unkernel-driver.v1`. A raw guest-session snapshot lacks the host
workspace and driver counters and cannot be passed directly to `--resume`.

A budget counts additional guest transitions. A host request reached on the last
allowed transition can complete its external transport. No next guest step runs
until the next budget. Poll waits and snapshot holds leave the same request
pending. The count advances once the request completes. Exit status 0 indicates
the requested console stop, an ordinary guest return or a clean process exit.
Status 2 indicates a step limit, 3 a poll wait and 4 a snapshot hold. Guest traps,
resource limits and unsuccessful exits return 1. The Python API exposes
`KernelDriver.runtime` for explicit hold decisions. Use separate trace paths for
resumed slices. The first-write verifier expects one complete prefix only.

To pause at an interactive prompt, pass `--stop-on-suffix 'neural-linux# '`.
This compares raw bytes after each nonempty write and returns status `console`
when the current invocation's stdout ends with the suffix. A match can span
multiple writes within that invocation. Prior saved output is never replayed.
The suffix is a convenience for timing a pause. A guest can print the same
text in ordinary command output, so a match alone cannot establish that a
command succeeded. Check its output and resulting workspace state separately.

## Focused checks

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./scripts/uv run --locked --offline \
  pytest -q tests/test_kernel_driver.py tests/test_kernel_driver_trace.py
```

The six live driver tests exercise interrupted initialization, input IRQ timing,
real task switches, waiting for stdin, split execution budgets, stdout delivery
across snapshot restoration, terminal and trap handling and CLI command input.
The 16 offline tests compare a tiny live guest to an independent Wasmtime capture,
then challenge the comparator with incomplete, duplicated and altered evidence.
