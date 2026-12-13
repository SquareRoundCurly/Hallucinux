# Goal 008: neural task continuations

Status (2026-12-12): **23 task integration tests passed** for tiny compiled Wasm
programs, with byte and packed memory layouts. These verify the actual frozen
neural call/return path and source-free model/workspace restoration. The real
kernel has not yet reached its first task switch through neural execution.
The separate conventional trace contains 244 switches and a maximum of 20
parked contexts; that is ABI evidence, not a neural boot result.

The implementation is [kernel_tasks.py](../../src/neural_vm/kernel_tasks.py);
tests are [test_kernel_tasks.py](../../tests/test_kernel_tasks.py). Its contract
comes from the pinned [host ABI experiment](008-host-abi.md), not a host Linux
scheduler or opcode interpreter. The complete Linux-to-weights goal and final
LLM graft/training objective remain unchanged.

## Runtime contract

`KernelTasks` extends the existing `KernelSession` interface. It owns one active
raw neural state, one live shared RAM/global image, and a bounded map of parked
task continuations. A continuation contains only control, operand stack, frames,
locals and a fresh-entry marker. It never contains an older RAM/global image.
The module's frozen table is shared model state.

```python
tasks = KernelTasks(model, state=paused_session.state)
result = tasks.switch(max_steps=1000)
```

The handoff clones an existing state without executing an instruction. Before
the first switch, the bootstrap identity can be unspecified; `prev` binds it.
Subsequent requests must name the active task as `prev`. The adapter accepts only
the exact `unkernel.wasm_switch_to(i64,i64,i32,i32)->i64` import. Task identities
are nonzero raw i64 bit patterns, including values above 2^53 or 2^63. Self
switches, duplicate active/parked identities, unknown existing tasks and invalid
contracts are rejected before state changes. Nonzero flags follow the pinned
host's truth-value behavior.

When `prevDead` is false, the manager saves the current private continuation.
Otherwise it discards it without running guest cleanup. With `isNew`, it drops
any previous parked `next` context and calls the actual defined
`ret_from_fork(prev,next)` export on a fresh neural stack. No task structure,
stack pointer or global is synthesized by the host. A normal return from that
export is a fatal workspace error and discards all parked contexts.

For an existing task, the manager restores its private tensors while attaching
the **current** globals and RAM. It feeds `prev` through the saved frozen
`HostReturn` circuit and runs the ordinary neural return path. Thus A's suspended
`switch(A,B)` returns C after `switch(C,A)`, not B. Any guest local saved before
suspension survives. The guest assembly itself restores its stack pointer and
current-task global after the import returns.

`switch(max_steps=0)` performs the explicit host continuation transition without
executing guest instructions. `resume()` then continues that exact state.
`resume_host()` handles other imports through the existing typed external-input
transport; using it to bypass the task-switch protocol is rejected. The separate
host runtime must implement console/polling/snapshot/termination imports and
decide trap handling. `stop(reason)` discards parked contexts and prevents any
further guest execution; `reset()` deliberately creates a new initialized
workspace. The raw last active state is retained for diagnosis after stop.

The default capacity is 128 parked tasks, configurable from 1 through 4,096.
Exceeding the bound fails atomically, before starting the selected task. This is
an explicit resource limit, not a claim that arbitrary Linux workloads fit it.
Task operations are serialized with a workspace lock, and the base session still
checks the frozen model fingerprint before execution.

## Workspace snapshots

`save_task_workspace(tasks, path)` and `load_task_workspace(model, path)` preserve
the model fingerprint, capacity, active identity, active/private tensors, parked
contexts, one shared globals/RAM image and terminal state. The format is
`neural-vm-kernel-tasks-v1`. The frozen model is saved separately by the existing
kernel checkpoint API; no source Wasm, reference interpreter or semantic builder
is needed to restore and resume.

Loading validates tensor bounds, word kinds, inactive zeros, immutable globals,
RAM headers/ranges, suspended import PCs/signatures, task identities, context
capacity and fresh-entry markers against actual root frames. A parked context
must be suspended in its own switch import, not an arbitrary instruction.
Snapshots cannot mix a task from another model. The
[minimal host runtime](008-host-runtime.md) now composes this payload with its
FIFO, clock/entropy state, file-descriptor transport and pending external events
in a complete workspace snapshot. The task-only file itself does not save those
transport objects. A supplied CPU/device runner controls budgeted execution and
can be passed again on load; it is not serialized.

Output is returned only by newly executed steps. Saving a paused state does not
save a pending output delivery to replay. A focused test emits A, saves, switches
to a task emitting B, saves again, then resumes the first task to emit C; no A or
B is replayed, and a discarded task's later D never runs. That test uses the
existing experimental IR `out` instruction to observe bytes; task imports and
frames originate from a real Wasm module. General external effects still require
the embedding application to acknowledge delivery before checkpointing; a
task snapshot alone cannot make arbitrary external services transactional.

## Verified behavior and remaining work

The tests cover three real neural task contexts A→B→C→A, live memory/global
sharing, exact high-bit i64 identities, guest restoration of a saved SP local,
new and replaced task stacks, dead tasks, stopping/resetting, capacity errors,
invalid import/export signatures and identities, and model-bound snapshots.
Both memory layouts preserve every observed byte. Checkpoint tests forbid the
Wasm compiler, reference execution, Wasmtime and semantic circuit builders after
saving, then resume old contexts and start new contexts from restored weights.
Corrupted context IDs, PCs/status, shapes and fresh markers are rejected.

Validation: `pytest -q tests/test_kernel_tasks.py tests/test_kernel_host_execution.py`
passed **37 tests** in 3.18 seconds on the measured host with one Torch thread;
Ruff check and formatting passed. The host-import tests account for 14 of these.
Timing is a small-test observation, not a kernel execution benchmark.

Next integration requires the complete minimal host transport, a neural run that
reaches the real kernel's first switch, and comparison against the recorded
conventional lifecycle. This component does not implement Linux scheduling or
replace any part of the complete module with a toy kernel.
