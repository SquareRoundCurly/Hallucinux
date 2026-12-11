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

Build the VM, reference interpreter, network, and analytic weight construction ourselves using PyTorch. Percepta's work is research background, not an implementation dependency or source to copy. Start with CPU execution and explicit FP64 tensors; keep reference computation separate from neural execution.

Track setup in [Goal 001](docs/goals/001-project-setup.md), the staged weight-encoded CPU milestone in [Goal 002](docs/goals/002-weight-encoded-cpu.md), and program specialization in [Goal 003](docs/goals/003-program-specialization.md). Update evidence and status when work is actually verified; distinguish environment checks, arithmetic circuits, transformer CPU results, and program specialization.
