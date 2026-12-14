# Goal 012 — A reasoning-capable embedded workspace

**Experiment complete · 2026-12-14 · opt-in Qwen bundle**

The [selected model](../../models/goal-012/README.md) passed 11/11
regression turns and 12/12 new live turns. All eight independent guest
file checks passed. In paired trials it retained the original answer
when the list was unchanged and revised it when an unseen append changed
the second-to-last item. The original CLI default stays in place. The
new model missed eight reverse-position probes and scored 84/128 on the
earlier workspace suite. See the [results and limitations](../experiments/012-results.md),
[training recipe](../experiments/012-training.md) and
[recorded evidence](../../examples/graft/goal-012.json).

Can a stronger small language model interpret what its embedded Linux
workspace returned, edit the right file and check the result before it
claims success?

The [Goal 011 follow-up](../../models/goal-011/README.md) could create a
list, answer an unrelated question and resume the task. In an unscripted
conversation it sometimes dropped the second line of a read and responded
to edit requests with more reads. Keep both 135M checkpoints at
`c42a608` as controls. Retain the original CLI default during the experiment.

## Plan

1. Reproduce the [eleven user turns](../../examples/graft/goal-012-shopping.json)
   from a clean guest. Keep the prompts in order, including the greeting,
   interruptions, challenge, spelling and repeated request. Preserve the
   original observations separately from expected behavior. Keep the
   conversation out of training.
2. Try a stronger instruction model in the 0.5–1.5B range. Start with
   [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
   on the laptop. Pin the inputs, check the decoder, measure GPU memory
   and compare the unadapted and trained model on identical inputs.
3. Generate training conversations with multiline tool results, individual
   items, positions from either end, counts and full contents. Include
   conflicting history, missing data, changed observations, corrections
   and ordinary conversation. Compare identical prompts with different
   guest observations.
4. Train on read–modify–write–verify operations. The model must inspect
   current contents, generate the edit, read the result and condition its
   answer on what actually happened. Include no-ops and failed edits.
5. Freeze selection on development results. Run the permanent regression
   and new, held-out workflows through the embedded guest. Report per-turn
   answers and calls, independent file checks, failures, latency and memory.

## Evidence required

| Check | Target |
|---|---|
| Original conversation | All 11 turns pass in order in one live session |
| Ordinary turns | Natural greeting and correct capitals with no guest calls |
| Reading and corrections | Preserve both lines and identify `eggs` as second from the end. Recheck a challenged result. Test counting separately on a new list |
| Editing | Verify `milk bread eggs butter` on one line. A repeated request preserves the file without another write |
| Transfer | Answer new item, position, count and content questions. Follow changed guest evidence and verify edits on unseen examples |
| Integrity | Zero wrong-file writes or false success claims. Check saved guest state independently and preserve frozen model fingerprints |

Count the second-to-last item across whitespace-separated words. A shell
file may retain its final newline. The requested edit concerns the internal
line break. Score semantic correctness separately from exact phrasing.

## Boundaries

Keep the Goal 008 FP64 Linux weights embedded and frozen. All routing,
commands, interpretation and answers must come from the language model.
Python may frame messages, schedule inference and transport observations.
Keep reference answers, forced setup and independent verification outside
the inference path. No host Bash, conventional Linux fallback or replay.
Use disposable sessions and keep the original private workspace untouched.
