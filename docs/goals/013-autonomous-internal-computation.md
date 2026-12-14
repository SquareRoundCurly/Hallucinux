# Goal 013 — Autonomous internal computation

**Experiment complete · 2026-12-14 · opt-in Qwen bundle**

The [selected Qwen](../../models/goal-013/README.md) completed 20/20 live
workflows, including a sixteen-call chain. On the twelve questions with
all inputs supplied it scored 12/12 with Linux, 3/12 when instructed to
answer directly without execution and 7/12 with the unadapted decoder.
The [results](../experiments/013-results.md) explain the scoring correction,
the guest interference test and two conversational regressions. See the
[recipe](../experiments/013-training.md) and
[recorded evidence](../../examples/graft/goal-013.json).

Can the [Goal 012 Qwen](../../models/goal-012/README.md) solve a problem
by repeatedly consulting its own computer, deciding what to do next
from each reply, then giving the user just the answer?

## Experiment

- Keep Qwen2.5-0.5B-Instruct, the frozen Linux weights and the clean
  boot checkpoint. Train the workspace adapter and the learned gate.
  Preserve previous bundles and private sessions.
- Allow zero to sixteen internal invocations per turn, followed by a
  final answer. Keep the token and per-invocation step limits. Make the
  command and console trace opt-in. The model generates each command.
  The runtime transports actual console output and enforces limits.
- Restore arithmetic and file-existence conditionals. Train varying
  lengths, comparison branches, missing-file recovery, chains of file
  references, and writes followed by independent reads. Mix earlier
  skills with new combinations. Reserve whole compositions for transfer.
- Check feedback with identical prompts and different hidden guest states.
  Require a different next operation when the observation changes.
  Exercise the full budget on a sixteen-read chain with no paths supplied
  in the prompt beyond the starting point.

## How to measure it

Select on development data and record the chosen weights before opening
the test results. Keep synthetic training, predictions from supplied
prefixes and live autonomous execution separate. Start each live case
from a clean guest. Count model calls separately from fixture setup
and external verification. Report exact traces, answers, persisted
changes, errors and latency, including failed cases.

Compare matched prompts with and without the computer. Disable execution
on the same trained weights and also give Qwen a chance to answer directly
without requesting a tool. Separate fully specified arithmetic from
problems whose inputs live in guest files. Report the paired change in
answer accuracy, even if it is zero or negative. Score actions separately
so a lucky answer cannot pass a workflow. Check previous arithmetic,
conditional, conversational and shopping behavior for regressions.

A successful experiment needs actual guest evidence of adaptive branching,
recovery, arithmetic, readback and sustained execution, plus a reproducible
comparison. General-purpose shell use and a positive accuracy gain are
hypotheses to test.
