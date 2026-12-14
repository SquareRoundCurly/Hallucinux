# Hallucinux lab manual

[Back to Hallucinux](../README.md)

Run these commands from the repository root. Start with [local setup](#local-setup).
The early CPU experiments need only the project environment. The Linux models
also need a compiled guest, a clean shell snapshot and the chosen language model.

| What to run | Instructions |
|---|---|
| Qwen2.5 with neural Linux | [Restore the model](../models/goal-012/README.md) · [Chat on the experiment laptop](#try-the-reasoning-workspace) · [Train and evaluate](experiments/012-training.md) |
| SmolLM2 with neural Linux | [Goal 011](#try-the-conversational-workspace) · [Goal 010](#try-the-goal-010-adapter) · [Goal 009, the CLI default](#try-the-trained-model) |
| The original byte CPU | [Adder and CPU](#run-the-first-experiments) · [Program in weights](#embed-a-program-in-weights) |
| WebAssembly | [Functions and stdout](#run-real-wasm-with-functions-and-stdout) · [Memory](#use-arrays-buffers-and-strings) · [Sessions](#keep-a-persistent-workspace) |
| Linux without a language model | [Feasibility](#investigate-a-real-linux-target) · [Compile the kernel](experiments/008-full-module.md#reproduction) · [Boot to a shell](experiments/008-linux-workspace.md#start-a-session-without-queued-commands) |

Jump to the [research notebook](#goals-and-research-notes) for the goal records.

## Local setup

The project pins Python 3.14.4 in `.python-version`. It uses CPU PyTorch on
Linux and Windows and the PyPI build on macOS. We verified these examples on
Linux x86-64. The [Linux build](experiments/008-minimal-kernel-target.md)
has additional toolchain requirements.

```bash
./scripts/uv sync --locked
./scripts/uv run --locked neural-vm doctor
./scripts/uv run --locked ruff check .
./scripts/uv run --locked ruff format --check .
```

`scripts/uv` uses an existing `uv` or bootstraps uv 0.13.14 with `python3 -m pip` into
`.tools/uv`. Its default caches and downloaded Python interpreters stay inside the
repository. Dependencies are installed into `.venv`. Initial setup requires network
access. Git ignores the generated tools, environments and caches. Commit `uv.lock`
alongside `pyproject.toml` to retain the resolved dependency versions.

If uv is already configured on your machine, the equivalent commands are
`uv sync --locked` and `uv run --locked neural-vm doctor`.

The doctor command checks real CPU matrix multiplication with explicitly selected
`torch.float64` tensors, prints environment information as JSON, and exits nonzero
on failure. It reports CUDA availability for the installed PyTorch build and session.
The experiment commands below test the actual circuits.

## Run the first experiments

```bash
./scripts/uv run --locked neural-vm verify-adder
./scripts/uv run --locked neural-vm run-sum --n 10
./scripts/uv run --locked neural-vm verify-cpu --report artifacts/cpu.json
./scripts/uv run --locked pytest
```

The optional exhaustive audit of the CPU's separately compiled `ADD` and
`SUB` circuits took about a minute in the recorded run.

```bash
./scripts/uv run --locked python scripts/verify_cpu_arithmetic.py
```

`run-sum` outputs `55` after computing `1 + ... + 10` through neural execution.
`verify-adder` checks all 65,536 operand pairs, including overflow carry.
`verify-cpu` constructs one model, checks seven summation inputs and 100 seeded
programs against an independent interpreter, then compares every state bit during
10,000 active instructions of a memory-mutating loop. It writes optional JSON evidence
and reports failures with a nonzero exit code. Smaller exploratory runs can use
`--programs` and `--steps`. The report distinguishes them from the milestone targets.

The CPU has 8-bit values, a 16-byte stack, 16 bytes of mutable memory, and up to 256
program tokens. It uses a fixed-size recurrent state. This early CPU runs
independently of the later Wasm, Linux and language model experiments.
See the [adder derivation](experiments/001-adder.md) and
[CPU specification and evidence](experiments/002-neural-cpu.md).

## Embed a program in weights

```bash
./scripts/uv run --locked neural-vm compile-sum --checkpoint artifacts/sum.pt
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 10
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 255
./scripts/uv run --locked neural-vm verify-specialization \
  --checkpoint artifacts/sum.pt --report artifacts/specialization.json
```

The two executions use the same checkpoint and output `55` and `128`. Input `N`
lives in initial memory cell 1. The program is already in frozen model weights.
Loading restores the compiled tensors without invoking either compiler. The runner
feeds back raw neural state and does not receive a program-token matrix.

`verify-specialization` compiles and reloads one model, then compares every state bit
for all 256 byte inputs against both the original neural CPU and the independent
integer interpreter. It measures 557,440 active transitions per model and reports
checkpoint size, coefficients, and explicitly labeled batched CPU throughput.
See the [construction and evidence](experiments/003-program-specialization.md).

## Run real Wasm with functions and stdout

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/stdout.wasm \
  --checkpoint artifacts/wasm/stdout.pt
./scripts/uv run --locked neural-vm run-wasm \
  --checkpoint artifacts/wasm/stdout.pt --args 6 7 --stdout
./scripts/uv run --locked neural-vm verify-wasm \
  --artifacts artifacts/wasm --report artifacts/wasm-verification.json
```

The saved model computes `6 * 7`, converts the result to two decimal digits in guest
functions, prints `r=42`, and returns `42`. This example formats products in `0..99`.
Omit `--stdout` to see the JSON report and return value. Use `--report PATH` to save
that report. The same checkpoint accepts different arguments without recompilation.

The frontend reads actual `.wasm` binaries and implements its own validation and
lowering. The supported profile includes i32 add/subtract/multiply, comparisons,
bitwise operators, locals, branches/loops, and nonrecursive direct calls. Calls are
inlined. `env.putchar(i32) -> ()` emits a byte computed by the model. The host only
transports it. Limits are 16 operand words, 32 local words and 1,024 lowered
instructions. Unsupported features are rejected explicitly.

Readable `.wat` fixtures accompany the binaries. Wasmtime is a development-only
assembler and independent oracle. The neural compiler and runner work independently.
Rebuild examples with `./scripts/uv run --locked python scripts/assemble_wasm_examples.py`.
See the [Wasm profile, architecture and evidence](experiments/004-wasm-functions-stdout.md).

## Use arrays, buffers and strings

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/memory_string.wasm \
  --checkpoint artifacts/memory/string.pt
./scripts/uv run --locked neural-vm run-wasm \
  --checkpoint artifacts/memory/string.pt --args 0 72 --stdout
./scripts/uv run --locked neural-vm verify-memory \
  --artifacts artifacts/memory --report artifacts/memory-verification.json
```

The guest changes a string in memory and prints `Hello` followed by a newline.
Other examples sum and modify i32 arrays and copy overlapping buffers. The same
checkpoint accepts different runtime data with repeatable `--memory-input OFFSET:PATH`
arguments. `--memory-output PATH` saves the entire final page, including effects
preserved before a trap. Each invocation starts from the saved initial image.

Memory modules declare `(memory 1 1)`. Neural circuitry performs full-width and
narrow loads/stores, signed extension, address calculation and bounds checks.
Active data segments initialize the page. A trapped store cannot partially write it.
`memory.size` and fixed-maximum `memory.grow` are supported. See the
[memory contract, implementation and evidence](experiments/005-wasm-linear-memory.md).

## Keep a persistent workspace

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/workspace.wasm \
  --checkpoint artifacts/sessions/workspace.pt
./scripts/uv run --locked neural-vm session-reset \
  --checkpoint artifacts/sessions/workspace.pt --session artifacts/sessions/workspace.session
./scripts/uv run --locked neural-vm session-call \
  --checkpoint artifacts/sessions/workspace.pt --session artifacts/sessions/workspace.session \
  --command 'write hello'
./scripts/uv run --locked neural-vm session-call \
  --checkpoint artifacts/sessions/workspace.pt --session artifacts/sessions/workspace.session \
  --command 'append  world'
./scripts/uv run --locked neural-vm session-call \
  --checkpoint artifacts/sessions/workspace.pt --session artifacts/sessions/workspace.session \
  --command read --stdout
./scripts/uv run --locked neural-vm verify-sessions \
  --artifacts artifacts/sessions --report artifacts/session-verification.json
```

The final call prints `hello world` without a newline. All command parsing, byte
copies, length arithmetic and stdout generation execute in the neural guest.
`--command` transports UTF-8 bytes. `--command-file PATH` transports raw bytes.
The fixture accepts exact `read` and `clear`, and `write ` / `append ` followed
by length-delimited payloads. Storage holds 1,024 bytes. The entire command must
fit a separate 1,024-byte input buffer, including the command prefix. Large
payloads require a higher instruction budget, such as `--max-steps 100000`.

`session-call` creates a fresh session if the snapshot is absent, otherwise loads
it, executes one call, and atomically saves the resulting memory. A trap or step
limit returns a nonzero process status and still saves completed writes. The next
call starts at the entry point with fresh arguments, locals, stack and output.
Only memory persists across calls. `session-reset` restores the original
image. Saved sessions are bound to their exact model weights and metadata.

For other saved memory models, pass `--args` and optional repeatable
`--memory-input OFFSET:PATH` instead of a workspace command. Python's
`WasmSession.call()` retains the live memory tensor directly across invocations.
CLI snapshots encode the page as bytes between processes. See the
[session contract and evidence](experiments/006-persistent-workspace-sessions.md).

## Investigate a real Linux target

[Goal 007](goals/007-unkernel-feasibility.md) audits a pinned unkernel release,
boots it conventionally as a baseline, extracts an unchanged compiled Linux
routine for neural execution, and measures compact neural access prototypes.
The conventional kernel run and the isolated neural routine are separate evidence.

```bash
./scripts/uv run --locked python scripts/fetch_unkernel.py
./scripts/uv run --locked python scripts/audit_wasm.py \
  artifacts/unkernel/unkernel-up.wasm --validate --report artifacts/unkernel/audit.json
./scripts/uv run --locked python scripts/benchmark_unkernel.py
./scripts/uv run --locked python scripts/verify_unkernel_routine.py \
  --kernel artifacts/unkernel/unkernel-up.wasm
./scripts/uv run --locked python scripts/benchmark_scaling.py --report artifacts/scaling.json
```

Fetching requires network access. The boot baseline requires Node with JSPI
(validated with Node 24.21.0). The baseline runs one CPU with 48 MiB guest RAM,
JIT and networking disabled, and no host directory mounts. Large upstream files
remain under ignored `artifacts/`. The retained tiny function has provenance and
license attribution under `examples/unkernel/`. See the
[feasibility evidence and limits](experiments/007-unkernel-feasibility.md).

Goal 008 compiles all 4,864 Linux module functions and 17 host imports into
frozen weights. CPU and GPU initialization both matched the 16 MiB memory
image. The [fused CPU runner](experiments/008-fused-cpu.md) reached the
[BusyBox shell](experiments/008-linux-workspace.md) after 218,584,917
guest transitions. It ran seven commands and shut down cleanly at 284,026,934.
All 1,544 host calls and 3,375 console bytes matched independent execution.
In a separate input-free boot, the shell retained a file, working directory
and variable across process restarts. A clean copy stayed isolated.
See the [full-module evidence](experiments/008-full-module.md),
[host ABI](experiments/008-host-abi.md), and
[task continuations](experiments/008-task-continuations.md).

## Try the reasoning workspace

The [Goal 012 Qwen model](experiments/012-results.md) can read a
multiline list, find an item, change the file and verify the edit. The
model passed the original 11-turn conversation and 12 new live turns.
It still misses some positions counted from the end and lost ground on
earlier arithmetic and conditional tasks. Use a disposable guest. The
older models and CLI default are unchanged.

On the experiment laptop, run the following from the repository root.
For a fresh checkout, [restore the trained weights](../models/goal-012/README.md)
first and use the restored bundle path in that guide.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/chat_graft.py \
  --device cpu --bundle artifacts/goal012/gated3/linux-0.5b.nvm \
  --session artifacts/goal012/playground.pt
```

Try “Create a shopping list containing milk, bread and eggs.” and
“Add butter to my shopping list.” Ask for the second item from the end,
then say “remove the line break”. Use `/clear` to drop the chat history
and ask “How many items are on my shopping list?” Use `/quit` to exit.

## Try the conversational workspace

The [Goal 011 model](experiments/011-results.md) shares one pretrained
backbone across ordinary conversation, recall and a workspace adapter.
The CPU version passed all 85 live turns in the original ten workflows.
Keep this experiment in a disposable guest. The same model dropped a
directory from a destination during offline GPU decoding. The small
pretrained model also gives unreliable factual answers.

In a new checkout, [restore either trained model](../models/goal-011/README.md)
without retraining. Git contains the learned weights for both versions.
The full bundles and private Linux sessions stay local. For the original
experiment, see [training and packaging](experiments/011-routing.md).

On the experiment laptop, run from the repository root.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
model=artifacts/goal011/candidates/expert4/linux-135m.nvm
session=artifacts/goal011/my-list.pt
"$py" scripts/chat_graft.py --device cpu --bundle "$model" --session "$session" \
  --ask 'Create a shopping list containing milk, bread and eggs.' \
  --ask 'What is the capital of Hungary?' \
  --ask 'Add butter to my shopping list.' \
  --ask "What's on the list now?"
"$py" scripts/chat_graft.py --device cpu --bundle "$model" --session "$session" \
  --ask 'Read the shopping list.'
```

The second process restores the Linux guest with an empty chat. Both
reads in the [verified demonstration](experiments/011-shopping-list.md)
returned `milk bread eggs` and `butter` on separate lines. Omit the
`--ask` arguments for interactive chat. For the separate path-copying follow-up, use
`artifacts/goal011/candidates/expert5/linux-135m.nvm` with a separate
session file. It passed the missed GPU rename and ten new live workflows.
The original CLI default stays available below.

## Try the trained model

With the [local model and clean shell snapshot](experiments/009-grafted-linux.md#reproduce-the-experiment)
prepared, run this from the repository root on the experiment laptop.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/chat_graft.py \
  --session artifacts/graft/demo.pt
```

Try `Save 12345 in /tmp/orbit`, then `Read it back.` Use `/clear` and ask
`Tell me the contents of /tmp/orbit` to test the guest without the chat.
`/quit` exits. Run the same command again to restore the saved guest.
On the experiment laptop, [paired measurements](experiments/010-results.md)
with this same model gave median warm turns of 8.54 seconds for a write and
12.30 seconds for a blind read. A fresh process also pays setup and save costs.
The prototype focuses on short numeric files under BusyBox `/bin/sh`.
It can emit incorrect commands and answers. Use disposable guest data.

### Try the Goal 010 adapter

The [separate experimental bundle](experiments/010-results.md) can
read a file, choose the next command from the observed value, then report
the result. After copying a file, an edit can target the wrong path. In
[three paired checks](experiments/010-results.md#changing-only-the-chat-in-a-live-workspace)
clearing the chat before naming the file again helped. Use `/clear` and
verify both files.

With the new bundle on this laptop, try two independent processes.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
model=artifacts/goal010/selected/linux-135m.nvm
session=artifacts/goal010/my-demo.pt
"$py" scripts/chat_graft.py --bundle "$model" --session "$session" \
  --ask 'Save 31764 in /tmp/orbit'
"$py" scripts/chat_graft.py --bundle "$model" --session "$session" \
  --ask 'Read /tmp/orbit and add 29 in the shell.'
```

With a fresh session the second process read `31764`, issued
`expr 31764 + 29` and answered `31793`. Omit `--ask` to chat interactively.
For a new checkout, follow the [training](experiments/010-training-data.md)
and [packaging](experiments/010-skills.md) instructions first.

## Development approach

- Start with explicit FP64 tensors and leave PyTorch’s global defaults alone.
- Construct VM weights analytically. Train the language adapters and router separately.
- Use ordinary attention and handwritten bytecode for the first CPU.
- Check outputs and internal state against an independently implemented reference.
- Keep exhaustive arithmetic and differential CPU tests under `tests/`. The ordinary
  runtime uses the frozen circuits. Verification runs the reference interpreter separately.
- Store full bundles, sessions, traces and large reports under the ignored `artifacts/`
  directory. Selected adapters and their manifests live under `models/`.
- Format commits as `emoji commit_msg` according to [AGENTS.md](../AGENTS.md).

The Python package lives under `src/neural_vm/`, local tooling under `scripts/`,
and research plans under `docs/`. PyTorch and NumPy are runtime dependencies.
pytest, Ruff and Wasmtime are development tools. `execution.py` runs the byte model.
`verification.py` independently compares results and records evidence.
`specialization.py` compiles and restores program-specific models.
`specialization_verification.py` checks the saved-model experiment.
The `wasm_*` modules implement the binary frontend, bounded i32 backend, saved-model
runner and independent verification without changing the earlier byte experiments.

## Goals and research notes

- [Project setup](goals/001-project-setup.md)
- [Weight-encoded CPU milestone](goals/002-weight-encoded-cpu.md)
- [Program specialization milestone](goals/003-program-specialization.md)
- [Real Wasm arithmetic, functions and stdout](goals/004-wasm-functions-stdout.md)
- [Wasm linear memory, arrays and strings](goals/005-wasm-linear-memory.md)
- [Persistent neural workspace sessions](goals/006-persistent-workspace-sessions.md)
- [Unkernel compatibility and scaling feasibility](goals/007-unkernel-feasibility.md)
- [Complete minimal unkernel compilation into model weights](goals/008-unkernel-model-weights.md)
- [Grafted Linux language model](goals/009-grafted-linux-language-model.md)
- [Faster Linux turns and multi-turn language training](goals/010-neural-linux-latency.md)
- [Reliable conversational workspace](goals/011-reliable-conversational-workspace.md)
- [Reasoning-capable embedded workspace](goals/012-reasoning-capable-embedded-workspace.md)
- [Initial idea and research context](initial%20idea.md)

See the [live runs and language controls](experiments/009-grafted-linux.md)
for the results and limits of the first trained model.
