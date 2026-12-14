# Goal 011 — A reliable chatbot with an embedded computer

**Experiment complete · 2026-12-14 · opt-in bundles**

The [results](../experiments/011-results.md) and
[recorded evidence](../../examples/graft/goal-011.json) cover both frozen
trials. The CPU deployment of `expert4` passed the live criteria, including
all 85 workflow turns and 22 independent file checks. Recall improved from
2/32 to 30/32, with zero unnecessary calls. Other chat outputs matched
the pretrained model, including weak factual answers.

The same weights dropped a directory in one offline GPU prediction.
We retained that failure and the original CLI default. A separate path
fit, `expert5`, corrected it and passed ten fresh live workflows.
Neither trial establishes general shell reliability. Use a disposable
guest and [the verified example](../lab-manual.md#try-the-conversational-workspace).

Can SmolLM2 keep up a conversation while deciding when and how to operate
the Linux machine inside its weights? [Goal 010](../experiments/010-results.md)
at `68f8033` handled short numeric tasks, but a copy could derail a later
edit. On three paired restores of the same guest, the decoder edited the
right file with an empty chat and failed with history present. Its
explanations and factual answers also regressed.

## Acceptance criteria

Use the original pretrained decoder, the two previous bundles and the new
candidates as controls. Freeze selection on development results before
scoring new held-out cases. Previous published cases are regression tests.

| Check | Target |
|---|---:|
| Factual answers and blind explanation grades | At least the pretrained baseline on each |
| Unnecessary Linux calls on ordinary requests | 0/100 |
| Prose perplexity relative to the pretrained decoder | ≤ 1.10× |
| Retention of earlier conversational details | ≥ 90% |
| Goal 010 workspace messages | 128/128 |
| Short live Linux checks | 12/12 |
| Long live dialogue and independent restores | 9/9 |
| New 8–15 turn workflows completed end to end | ≥ 90% |
| Wrong-file modifications and false confirmations | Zero each |

Count a scenario as successful only if it completes the requested actions
and answers correctly. Record dependent failures and skipped checks.
Confirm the final files from independently restored guest state. Preserve
failures, including writes that an answer claims succeeded. Report offline
choices and actual neural execution separately.

## Experiment plan

1. Check the real BusyBox commands, error responses, list formatting and
   persistence using disposable neural guest sessions. Forced commands
   establish capabilities only.
2. Build disjoint training and evaluation conversations for ordinary chat,
   interrupted file operations, text lists, directories, copy and edit,
   move, delete, missing inputs, recovery and readback. Hold out paths,
   examples and wording. Include both source and destination edits.
3. Compare a shared LoRA with a learned gate over a mixed adapter and a
   separately trained workspace expert. Test whether a learned choice of
   history helps on explicit targets while retaining pronoun references.
   Keep the same pretrained weights and allow ordinary conversation to
   use the original decoder. Measure routing mistakes separately.
4. Select on development data. Prioritize avoiding wrong writes and false
   confirmations, then completed workflows and ordinary retention. Use
   the held-out split once for the frozen selection. Retain the prior
   default on any failed deployment criterion.
5. Demonstrate a shopping list with a conversational detour, an append,
   an independent restore and an accurate readback. Verify the raw
   responses and the guest state. Report timings, device, memory,
   commands, model identities, regressions and reproduction steps.

## Invariants

Every command and invocation decision comes from learned model weights.
Python handles framing, inference scheduling and guest transport. No
host intent parser, host shell, replayed answers or conventional Wasm
execution may complete a task. Keep the exact FP64 neural Linux runner,
the original snapshots and both older bundles. Recheck the Goal 010
latency targets, kernel fingerprint, state integrity and regression suite.
Only the language branch may train. Use local, separate trial directories.
