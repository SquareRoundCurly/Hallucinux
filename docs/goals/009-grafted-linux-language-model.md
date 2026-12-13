# Goal 009 — Teach a small language model to use its embedded Linux workspace

Created 2026-12-13. **Completed 2026-12-13 for the first trained workspace.** Builds on [Goal 008](008-unkernel-model-weights.md).

## Research question

Can a pretrained decoder decide when to run a shell command, emit the command,
and use the result of its own frozen Linux computation across several turns?
Can a modest laptop run this experiment with a useful level of persistence?

## Architecture and method

Start with the 135M-parameter SmolLM2-Instruct decoder and the exact Goal 008
Linux checkpoint. Register both in one PyTorch model. Preserve the FP64 guest
and its frozen weights on the CPU. Train small language-side adapters and
measure memory on the laptop GPU. Keep command generation and final answers
in the learned decoder. The model may emit a reserved frame to pause text
generation, transfer a line to the guest, and condition the next generation
on the returned console bytes. A parser can validate framing. It must never
translate user intent to shell commands, repair the model's choices or supply
the answer. The host cannot run guest commands.

Keep writable memory, task continuations and I/O state per conversation.
Use the clean shell checkpoint to avoid a roughly 11-minute startup per
session. Measure the warm path separately. Goal 008 took tens of seconds
for simple commands. Train on offline examples to keep training affordable.
Reserve actual neural execution for integration tests and live evaluation.
Record the distinction between synthetic supervision and measured outcomes.

## Acceptance

- [x] Pin the pretrained base and tokenizer, reproduce the setup and verify
      that a fresh adapter preserves the base decoder.
- [x] Register the frozen VM and decoder in one model and save and reload
      the graft. Test forced invocation, prompt framing, interruption and
      isolation, including an actual command from a clean Linux snapshot.
- [x] Train adapters to choose between text and invocation, produce command
      tokens and answer from returned observations. Check that the VM and
      base weights remain unchanged.
- [x] Evaluate autonomous multi-turn writes and reads, persistence through a
      saved session, and a clean control. Use held-out paths and fresh values.
      Include identical questions with different hidden workspace contents.
- [x] Report task success, invocation errors, output copying, ordinary language
      behavior, time, memory, training limits and a reproducible demo.

The evidence must distinguish forced routing, teacher-forced scores, generated
commands and closed-loop live results. Neither a fixed command macro nor a
replayed transcript demonstrates this goal. Record failures alongside successes.

## Evidence

The [experiment report and demo](../experiments/009-grafted-linux.md)
and [measurements](../../examples/graft/goal-009.json) cover the following
checks on the experiment laptop.

- The [pinned SmolLM2 base](../experiments/009-base-model.md) and 15,049,135
  frozen Linux coefficients retained their identities. The fresh and trained
  grafts produced byte-identical complete snapshots after a forced `pwd`.
- Training the rank-16 adapters on 4,800 synthetic conversations took 12.45
  seconds on the RTX 5070 Laptop GPU. Only 1,228,800 parameters were trainable.
- The trained model passed all seven live checks. It generated six commands
  and one direct answer. After restoring two saved workspaces and opening a
  clean one, the same question with no chat history elicited `63685`, `67696`
  and `Missing.` A separate CLI run persisted `12345` across processes.
- The offline model matched 30 of 30 command targets and 12 of 12 observation
  targets. It made no calls on eight ordinary questions and matched five
  answers after normalization. Mental arithmetic regressed on one example.
- Restoring the [workspace](../experiments/009-workspace.md) avoids an
  11.23-minute clean boot. Live write turns took about 22 seconds and
  read turns about 38–39 seconds. Command latency and reliability beyond
  simple files remain open problems.
- All 1,456 tests passed across the regression batches and the two new
  routing and language test files. The 53 graft tests use small fixtures.
  The live evaluations load the actual model separately.
