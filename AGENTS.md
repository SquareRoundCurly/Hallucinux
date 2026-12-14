# Repository instructions

## Commit messages

Always format commit messages as:

```text
<emoji> <commit_msg>
```

Use the actual emoji character, followed by a space and a concise description of the change. Choose the emoji according to the user's [gitmoji table](https://gist.github.com/SquareRoundCurly/53aeb87d03a852716a8d87095ba425bf), which is the authoritative mapping for this repository.

Examples:

- `📚 Record the initial research idea` — project documentation.
- `🤖 Record commit message conventions` — agent instructions.
- `✨ Add the WASM-like CPU prototype` — a new feature.
- `🐛 Fix branch instruction execution` — a bug fix.

## Research approach

The final experiment is a neural Linux VM grafted into a small language model,
with training that teaches the LLM to invoke its embedded persistent VM as a
Bash-like tool workspace. A separate conventional Linux process or external
Bash tool is not that endpoint. Preserve this objective when choosing milestones.

Build the VM, reference interpreter, network, and analytic weight construction ourselves using PyTorch. Percepta's work is research background, not an implementation dependency or source to copy. Start with CPU execution and explicit FP64 tensors; keep reference computation separate from neural execution.

Track setup in [Goal 001](docs/goals/001-project-setup.md), the staged weight-encoded CPU milestone in [Goal 002](docs/goals/002-weight-encoded-cpu.md), and program specialization in [Goal 003](docs/goals/003-program-specialization.md). Update evidence and status when work is actually verified; distinguish environment checks, arithmetic circuits, transformer CPU results, and program specialization.

[Goal 004](docs/goals/004-wasm-functions-stdout.md) extends execution to a restricted real Wasm profile with i32 arithmetic, functions and stdout. Wasmtime is a development-only assembler and independent oracle; it must never execute instructions on the neural runtime path. Preserve the earlier byte-CPU experiments separately.

[Goal 005](docs/goals/005-wasm-linear-memory.md) tracks bounded Wasm linear memory, arrays and strings. Preserve actual full-page memory semantics within its declared profile, and keep neural guest memory operations separate from host initialization and output transport.

[Goal 006](docs/goals/006-persistent-workspace-sessions.md) tracks persistent sessions, guest commands and model-bound snapshots. Preserve raw memory tensors across calls; keep command parsing in the neural guest, and document call reset, trap and step-budget behavior explicitly.

[Goal 007](docs/goals/007-unkernel-feasibility.md) tracks a pinned unkernel audit, conventional boot baseline, authentic neural routine and access-scaling prototypes. Distinguish conventional Linux execution, isolated neural routines, component benchmarks and full neural boot; preserve exact artifact provenance and report unresolved runtime requirements.

[Goal 008](docs/goals/008-unkernel-model-weights.md) verifies a complete minimal unkernel Wasm module compiled into frozen neural weights. Preserve [the Linux workspace checks](docs/experiments/008-linux-workspace.md), including exact host boundaries through shutdown and persistence across independent restores. Track full retained-module coverage and actual neural execution separately. Keep the conventional oracle and its trace out of the neural runtime.

[Goal 009](docs/goals/009-grafted-linux-language-model.md) grafts the frozen
Goal 008 VM into a small pretrained decoder. Keep language training isolated
from the exact FP64 kernel. Distinguish forced calls and synthetic training
examples from autonomous live guest runs. Never infer the command from user
text outside the decoder or invent console results.

[Goal 010](docs/goals/010-neural-linux-latency.md) compares the original
Goal 009 bundle against commit `2d690a9` on identical prompts and complete
workspace states. Keep performance measurements separate from language
training. Choose adapters on development results before opening the test
split. Preserve the original bundle, snapshots and independent Linux checks.

[Goal 011](docs/goals/011-reliable-conversational-workspace.md) measures
ordinary conversation and persistent guest use together. Keep routing
learned, compare full histories with fresh restores, verify the files
independently and report wrong-file writes and false success claims.

[Goal 012](docs/goals/012-reasoning-capable-embedded-workspace.md) tests
multiline interpretation, corrections and verified edits in the embedded
guest. Preserve the 135M baselines and keep the original shopping conversation
out of training. Distinguish offline predictions from autonomous live results.

[Goal 013](docs/goals/013-autonomous-internal-computation.md) tests up to
sixteen internal Linux calls per Qwen turn. Preserve the selected weights,
keep command traces opt-in and separate forced setup from model decisions.
Compare matched prompts with and without execution. Report fully specified
arithmetic separately from questions that require hidden guest data.

[Goal 014](docs/goals/014-python-inside-hallucinux.md) embeds the same
MicroPython executable under `micropython` and `python` in the guest.
Keep its kernel and snapshots separate from earlier models. Python generated
by Qwen must execute inside neural Linux. Distinguish direct guest probes
from autonomous turns and keep previous models reproducible.

[Goal 015](docs/goals/015-browser-demo.md) runs Goal 014 on GitHub Pages.
Keep inference in the browser worker, preserve the clean boot snapshot
and check the Wasm runtime against native tensor and token results.
Report shell probes, autonomous chat and public deployment tests separately.
