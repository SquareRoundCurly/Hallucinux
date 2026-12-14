# neural-vm

This project grew from an 8-bit CPU in transformer weights into a
[small language model with an embedded Linux workspace](docs/experiments/009-grafted-linux.md).
We trained SmolLM2-135M-Instruct to choose a command, send it to the frozen
neural VM, then answer from the guest console. A file can outlive the chat.

## Try the reasoning workspace

The [Goal 012 Qwen model](docs/experiments/012-results.md) can read a
multiline list, find an item, change the file and verify the edit. The
model passed the original 11-turn conversation and 12 new live turns.
It still misses some positions counted from the end and lost ground on
earlier arithmetic and conditional tasks. Use a disposable guest. The
older models and CLI default are unchanged.

On the experiment laptop, run the following from the repository root.
For a fresh checkout, [restore the trained weights](models/goal-012/README.md)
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

The [Goal 011 model](docs/experiments/011-results.md) shares one pretrained
backbone across ordinary conversation, recall and a workspace adapter.
The CPU version passed all 85 live turns in the original ten workflows.
Keep this experiment in a disposable guest. The same model dropped a
directory from a destination during offline GPU decoding. The small
pretrained model also gives unreliable factual answers.

In a new checkout, [restore either trained model](models/goal-011/README.md)
without retraining. Git contains the learned weights for both versions.
The full bundles and private Linux sessions stay local. For the original
experiment, see [training and packaging](docs/experiments/011-routing.md).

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
reads in the [verified demonstration](docs/experiments/011-shopping-list.md)
returned `milk bread eggs` and `butter` on separate lines. Omit the
`--ask` arguments for interactive chat. For the separate path-copying follow-up, use
`artifacts/goal011/candidates/expert5/linux-135m.nvm` with a separate
session file. It passed the missed GPU rename and ten new live workflows.
The original CLI default stays available below.

## Try the trained model

With the [local model and clean shell snapshot](docs/experiments/009-grafted-linux.md#reproduce-the-experiment)
prepared, run this from the repository root on the experiment laptop.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/chat_graft.py \
  --session artifacts/graft/demo.pt
```

Try `Save 12345 in /tmp/orbit`, then `Read it back.` Use `/clear` and ask
`Tell me the contents of /tmp/orbit` to test the guest without the chat.
`/quit` exits. Run the same command again to restore the saved guest.
On the experiment laptop, [paired measurements](docs/experiments/010-results.md)
with this same model gave median warm turns of 8.54 seconds for a write and
12.30 seconds for a blind read. A fresh process also pays setup and save costs.
The prototype focuses on short numeric files under BusyBox `/bin/sh`.
It can emit incorrect commands and answers. Use disposable guest data.

### Try the Goal 010 adapter

The [separate experimental bundle](docs/experiments/010-results.md) can
read a file, choose the next command from the observed value, then report
the result. After copying a file, an edit can target the wrong path. In
[three paired checks](docs/experiments/010-results.md#changing-only-the-chat-in-a-live-workspace)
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
For a new checkout, follow the [training](docs/experiments/010-training-data.md)
and [packaging](docs/experiments/010-skills.md) instructions first.

## How the project started

We implement the VM, reference interpreter, network, and weight construction ourselves
using PyTorch. Research projects such as Percepta are reading material, not implementation
dependencies. The first milestone now implements an analytically constructed 8-bit
adder and a bounded recurrent transformer-style stack CPU. The model executes guest
instructions through softmax attention and fixed affine/ReLU circuits, with no training.
Program specialization now moves a fixed guest program into the attention weights,
so the saved model accepts only machine state and runtime input data.
The Wasm experiment implements a restricted real Wasm frontend and an i32 neural
backend with direct functions, structured control flow and byte stdout.
It now supports one full 64 KiB linear-memory page for arrays, buffers and strings.
Persistent sessions retain that page across calls, execute guest buffer commands,
and save workspace state separately from the frozen weights.

## Run the first experiments

```bash
./scripts/uv run --locked neural-vm verify-adder
./scripts/uv run --locked neural-vm run-sum --n 10
./scripts/uv run --locked neural-vm verify-cpu --report artifacts/cpu.json
./scripts/uv run --locked pytest
```

For an optional exhaustive audit of the CPU's separately compiled `ADD` and `SUB`
circuits (about one minute in the recorded run):

```bash
./scripts/uv run --locked python scripts/verify_cpu_arithmetic.py
```

`run-sum` outputs `55` after computing `1 + ... + 10` through neural execution.
`verify-adder` checks all 65,536 operand pairs, including overflow carry.
`verify-cpu` constructs one model, checks seven summation inputs and 100 seeded
programs against an independent interpreter, then compares every state bit during
10,000 active instructions of a memory-mutating loop. It writes optional JSON evidence
and reports failures with a nonzero exit code. Smaller exploratory runs can use
`--programs` and `--steps`; the report distinguishes them from the milestone targets.

The CPU has 8-bit values, a 16-byte stack, 16 bytes of mutable memory, and up to 256
program tokens. It uses a fixed-size recurrent state, not an appended execution-token
history. It is not a pretrained language model, a complete WASM implementation, or Linux.
See the [adder derivation](docs/experiments/001-adder.md) and
[CPU specification and evidence](docs/experiments/002-neural-cpu.md).

## Embed a program in weights

```bash
./scripts/uv run --locked neural-vm compile-sum --checkpoint artifacts/sum.pt
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 10
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 255
./scripts/uv run --locked neural-vm verify-specialization \
  --checkpoint artifacts/sum.pt --report artifacts/specialization.json
```

The two executions use the same checkpoint and output `55` and `128`. Input `N`
lives in initial memory cell 1; the program is already in frozen model weights.
Loading restores the compiled tensors without invoking either compiler. The runner
feeds back raw neural state and does not receive a program-token matrix.

`verify-specialization` compiles and reloads one model, then compares every state bit
for all 256 byte inputs against both the original neural CPU and the independent
integer interpreter. It measures 557,440 active transitions per model and reports
checkpoint size, coefficients, and explicitly labeled batched CPU throughput.
See the [construction and evidence](docs/experiments/003-program-specialization.md).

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
Omit `--stdout` to see the JSON report and return value; use `--report PATH` to save
that report. The same checkpoint accepts different arguments without recompilation.

The frontend reads actual `.wasm` binaries and implements its own validation and
lowering. The supported profile includes i32 add/subtract/multiply, comparisons,
bitwise operators, locals, branches/loops, and nonrecursive direct calls. Calls are
inlined. `env.putchar(i32) -> ()` emits a byte computed by the model; the host only
transports it. Limits are 16 operand words, 32 local words and 1,024 lowered
instructions. Unsupported features are rejected explicitly.

Readable `.wat` fixtures accompany the binaries. Wasmtime is a development-only
assembler and independent oracle; it is not used by the neural compiler or runner.
Rebuild examples with `./scripts/uv run --locked python scripts/assemble_wasm_examples.py`.
See the [Wasm profile, architecture and evidence](docs/experiments/004-wasm-functions-stdout.md).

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
Active data segments initialize the page; a trapped store cannot partially write it.
`memory.size` and fixed-maximum `memory.grow` are supported. See the
[memory contract, implementation and evidence](docs/experiments/005-wasm-linear-memory.md).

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
`--command` transports UTF-8 bytes; `--command-file PATH` transports raw bytes.
The fixture accepts exact `read` and `clear`, and `write ` / `append ` followed
by length-delimited payloads. Storage holds 1,024 bytes. The entire command must
fit a separate 1,024-byte input buffer, including the command prefix. Large
payloads require a higher instruction budget, such as `--max-steps 100000`.

`session-call` creates a fresh session if the snapshot is absent, otherwise loads
it, executes one call, and atomically saves the resulting memory. A trap or step
limit returns a nonzero process status and still saves completed writes. The next
call starts at the entry point with fresh arguments, locals, stack and output;
it retains memory, not an unfinished call. `session-reset` restores the original
image. Saved sessions are bound to their exact model weights and metadata.

For other saved memory models, pass `--args` and optional repeatable
`--memory-input OFFSET:PATH` instead of a workspace command. Python's
`WasmSession.call()` retains the live memory tensor directly across invocations;
CLI snapshots encode the page as bytes between processes. See the
[session contract and evidence](docs/experiments/006-persistent-workspace-sessions.md).

## Investigate a real Linux target

[Goal 007](docs/goals/007-unkernel-feasibility.md) audits a pinned unkernel release,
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

Fetching requires network access; the boot baseline requires Node with JSPI
(validated with Node 24.21.0). The baseline runs one CPU with 48 MiB guest RAM,
JIT and networking disabled, and no host directory mounts. Large upstream files
remain under ignored `artifacts/`; the retained tiny function has provenance and
license attribution under `examples/unkernel/`. See the
[feasibility evidence and limits](docs/experiments/007-unkernel-feasibility.md).

Goal 008 compiles all 4,864 Linux module functions and 17 host imports into
frozen weights. CPU and GPU initialization both matched the 16 MiB memory
image. The [fused CPU runner](docs/experiments/008-fused-cpu.md) reached the
[BusyBox shell](docs/experiments/008-linux-workspace.md) after 218,584,917
guest transitions. It ran seven commands and shut down cleanly at 284,026,934.
All 1,544 host calls and 3,375 console bytes matched independent execution.
In a separate input-free boot, the shell retained a file, working directory
and variable across process restarts. A clean copy stayed isolated.
See the [full-module evidence](docs/experiments/008-full-module.md),
[host ABI](docs/experiments/008-host-abi.md), and
[task continuations](docs/experiments/008-task-continuations.md).

## Local setup

The initial environment targets Python 3.14, with 3.14.4 pinned in `.python-version`.
It uses CPU PyTorch on Linux and Windows; macOS uses the PyPI build. Only the local
Linux x86-64 setup is validated at this stage.

From the repository root:

```bash
./scripts/uv sync --locked
./scripts/uv run --locked neural-vm doctor
./scripts/uv run --locked ruff check .
./scripts/uv run --locked ruff format --check .
```

`scripts/uv` uses an existing `uv` or bootstraps uv 0.13.14 with `python3 -m pip` into
`.tools/uv`. Its default caches and downloaded Python interpreters stay inside the
repository. Dependencies are installed into `.venv`. Initial setup requires network
access; generated tools, environments, and caches are ignored by Git. Commit `uv.lock`
alongside `pyproject.toml` to retain the resolved dependency versions.

If uv is already configured on your machine, the equivalent commands are
`uv sync --locked` and `uv run --locked neural-vm doctor`.

The doctor command checks real CPU matrix multiplication with explicitly selected
`torch.float64` tensors, prints environment information as JSON, and exits nonzero
on failure. It does not test a VM or establish the correctness of a future circuit.
It reports CUDA availability for the installed build/session, not the physical
presence or health of a GPU. The initial CPU build is sufficient for setup.

## Development approach

- Start with explicit FP64 tensors; do not change PyTorch's global defaults on import.
- Construct weights analytically. Training and lower-precision execution are later experiments.
- Use ordinary attention and handwritten bytecode for the first CPU.
- Check outputs and internal state against an independently implemented reference.
- Keep exhaustive arithmetic and differential CPU tests under `tests/`. The ordinary
  runtime does not call the reference interpreter; only verification uses the oracle.
- Store generated models, traces, and benchmark reports under the ignored `artifacts/`
  directory. Keep small explanatory results in the documentation.
- Format commits as `emoji commit_msg` according to [AGENTS.md](AGENTS.md).

The Python package lives under `src/neural_vm/`, local tooling under `scripts/`,
and research plans under `docs/`. PyTorch and NumPy are runtime dependencies;
pytest, Ruff and Wasmtime are development tools. `execution.py` runs the byte model;
`verification.py` independently compares results and records evidence.
`specialization.py` compiles and restores program-specific models;
`specialization_verification.py` checks the saved-model experiment.
The `wasm_*` modules implement the binary frontend, bounded i32 backend, saved-model
runner and independent verification without changing the earlier byte experiments.

## Goals and research notes

- [Project setup](docs/goals/001-project-setup.md)
- [Weight-encoded CPU milestone](docs/goals/002-weight-encoded-cpu.md)
- [Program specialization milestone](docs/goals/003-program-specialization.md)
- [Real Wasm arithmetic, functions and stdout](docs/goals/004-wasm-functions-stdout.md)
- [Wasm linear memory, arrays and strings](docs/goals/005-wasm-linear-memory.md)
- [Persistent neural workspace sessions](docs/goals/006-persistent-workspace-sessions.md)
- [Unkernel compatibility and scaling feasibility](docs/goals/007-unkernel-feasibility.md)
- [Complete minimal unkernel compilation into model weights](docs/goals/008-unkernel-model-weights.md)
- [Grafted Linux language model](docs/goals/009-grafted-linux-language-model.md)
- [Faster Linux turns and multi-turn language training](docs/goals/010-neural-linux-latency.md)
- [Reliable conversational workspace](docs/goals/011-reliable-conversational-workspace.md)
- [Reasoning-capable embedded workspace](docs/goals/012-reasoning-capable-embedded-workspace.md)
- [Initial idea and research context](docs/initial%20idea.md)

See the [live runs and language controls](docs/experiments/009-grafted-linux.md)
for the results and limits of the first trained model.
