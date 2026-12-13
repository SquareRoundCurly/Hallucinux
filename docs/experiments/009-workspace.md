# Goal 009 | Resident neural Linux workspace

This check exercises forced console traffic on the saved [Goal 008 Linux
model](008-linux-workspace.md). The language model experiments separately
evaluate who chose the command and how the response affected the answer.

## Measurements on 2026-12-13

The frozen kernel fingerprint before and after the two commands was
`78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b`.
The original input-free `ready.pt` snapshot had file SHA-256
`3bc9ed702776271edc598b9126a1994f3b2f856bcda46ba5555af55d47a61588`.
Loading the kernel took 0.68 s, preparing the CPU execution plan took 1.72 s
and opening the clean shell took 1.64 s. The same runner and mutable shell
handled both commands in one process with one PyTorch CPU thread.

| Command supplied to the guest | Returned text | Guest steps | Imports | Seconds |
|---|---|---:|---:|---:|
| `cat /proc/sys/kernel/hostname` | `neural-linux` | 10,540,197 | 85 | 36.17 |
| `echo $((19 + 23))` | `42` | 4,842,818 | 50 | 17.98 |

Each call includes the model integrity checks, guest execution, host I/O and
response extraction. These single observations exclude the initial preparation,
waiting for the engine lock, language inference and saving the session. Reusing
the clean checkpoint avoids repeating the 11.23-minute input-free boot measured
in Goal 008. Each command still executes the neural guest from its current state.
No memoized response, host shell or guest Wasm executor supplies the answer.

## Repeat the forced check

Use the [compact model](008-full-module.md) and an [input-free prompt
checkpoint](008-linux-workspace.md#start-a-session-without-queued-commands).
The following paths refer to the original local artifacts. For a fresh build,
substitute the corresponding files. The process needs the same C++17 toolchain
as the [fused CPU runner](008-fused-cpu.md).

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python - <<'PY'
from neural_vm.graft_workspace import WorkspaceEngine
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint

kernel = load_kernel_model("artifacts/unkernel/full-model/compact.pt")
engine = WorkspaceEngine(kernel, "artifacts/unkernel/driver/ready.pt")
shell = engine.open()
for line in ["cat /proc/sys/kernel/hostname", "echo $((19 + 23))"]:
    result = engine.execute(shell, line)
    print(result)
    assert result.status == "console"
assert model_fingerprint(kernel) == engine.model_sha256
PY

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/pytest -q tests/test_graft_workspace.py
```

## Boundary and recovery

[WorkspaceEngine](../../src/neural_vm/graft_workspace.py) accepts the already
loaded CPU FP64 kernel. Construct it outside PyTorch inference mode to keep
tensor version checks available. All calls to the shared runner are serialized.
Each `engine.open()` loads its own mutable state from the starting checkpoint.
Persist a successful turn with `shell.save(path)`, then restore it with
`engine.open(path)`. The driver saves atomically and binds every workspace to
the model fingerprint. Use trusted snapshots. Empty host queues alone cannot
establish that a scripted boot left no input buffered inside the guest.

The pinned console writes the complete `neural-linux# ` prompt in a single
stdout iovec. The wrapper checks that live host frame, the successful return,
the original prompt bytes and the drained queues. It accepts a single printable
line and passes it unchanged with a trailing LF to the guest. Keep lines short
enough to avoid terminal wrapping. The `stdout` field carries every emitted byte.
The `text` field removes an optional leading terminal cursor query, the exact
line echo, the prompt and one final newline, normalizes CRLF and decodes UTF-8
with replacement. A guest printing prompt-like output can still imitate a
boundary. A `console` status describes framing only. A missing file, for
example, can return an error message followed by an ordinary prompt.

The default budget is 30 million additional transitions. Interrupted calls
return a diagnostic status such as `step_limit` and preserve partial raw output
in the result. A prompt with residual input or unexpected echo produces
`framing_error`. Only completed turns expose response text. After any failed
turn, discard the in-memory shell and reload the last good checkpoint. This
prevents issuing another command into a half-finished operation or saving
an interrupted state over the last good prompt.
