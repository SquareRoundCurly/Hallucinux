# Goal 011 evidence

[Goal and decision criteria](../goals/011-reliable-conversational-workspace.md) ·
[Architecture and training](011-routing.md) ·
[Data audit](011-training-audit.md)

## Development controls

The first comparison used the same CUDA BF16 decoder precision, 48-token
limit and greedy decoding for every row. The neural guest did not run in
these tests. Workspace answers were generated from gold prefixes. A
workflow counts here only if every one of its assistant messages matches.
A bad path is a **predicted** modification to a different file.
The development split guided subsequent changes.

| Model | Facts /20 | Explanations /24 | Unwanted calls /100 | Prose ratio | Recall /32 | Old workspace /128 | Workflow messages /169 | Complete /10 | Bad paths |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | 1 | 7 | 0 | 1.000 | 1 | — | — | — | — |
| Goal 009 | 5 | 6 | 10 | 1.517 | 9 | 87 | 108 | 0 | 0 |
| Goal 010 | 0 | 4 | 3 | 1.212 | 18 | 128 | 129 | 0 | 2 |
| Mixed LoRA | 3 | 3 | 1 | 3.349 | 27 | 128 | 166 | 7 | 0 |
| Gated mixed LoRA | 2 | 7 | 2 | 1.000 | 24 | 128 | 166 | 8 | 3 |
| Private tool and recall LoRAs | 1 | 7 | 2 | 1.000 | 18 | 128 | 156 | 0 | 3 |

The last three rows are `shared1`, `gated2` and `expert1`. Both routed
rows use gate 3. The [chat controls](011-chat.md) use strict short-answer
matching for facts. Correct verbose answers can lose credit. For example,
the base gave a complete sentence identifying Earth where the test asked
for just the answer. It also made substantive errors, including claiming
that half an hour has 12 minutes. One independent AI reviewer scored
95 anonymized, deduplicated explanations. Failed decodes earned zero.
The pretrained branch hit its generation limit on 15 of 100 prompts.
A matched explanation score alone says little about general chatbot quality.

On the [long workflows](011-scenarios.md), the dedicated tool trial
generated an unnecessary `expr` for all ten ticket interruptions. Both
routed models changed three paths on unfamiliar named lists. The mixed
adapter without a gate failed other tasks but made no predicted
wrong-file modification. The first comparison provides no evidence
that a separate tool expert alone improves reliability.

## Live development checks

We ran individual controls in fresh neural Linux sessions on the CPU.
The prior Goal 010 model passed 6/8 turns of workflow 0 and 1/8 turns
of workflow 4. Across those two attempts the evaluator flagged three
false confirmations. With `gated2`, workflow 0 passed all eight turns,
including the edit after a copy. Both independent reads from the saved
guest passed. Nine generated invocations accounted for 62,062,639
guest transitions. Timing from these concurrent jobs is unsuitable for
a latency comparison.

The [shopping-list demonstration](011-shopping-list.md) also passed all
five turns under `gated2`. The decoder created `/tmp/shopping`, answered
the question about Hungary with Budapest and no call, appended butter
and read the file. After a restore with an empty transcript it generated
`cat /tmp/shopping` again. Both answers contained the same two lines.

```text
milk bread eggs
butter
```

A separate forced read on another restore confirmed the contents.
These examples demonstrate the behavior on specific paths. The wrong
paths in the development comparison still disqualify that bundle.

## Revised conversation routing

On the same development controls, gate 7 routed all 32 recall requests
to the adapter and the other 68 prompts to the original decoder. Both
the mixed head and the dedicated recall head made zero calls and scored
1.000× on prose perplexity. The mixed head got 27/32 recall answers and
13/16 changed-history pairs. The second recall head reached 29/32 and
14/16 pairs, including both questions about earlier guest output. It
returned the correct room digits twice with an extra word and picked a
wrong single word once. We kept the scoring keys fixed. Both candidates
still hit the 48-token generation limit on 11 of the 100 requests.

### Development selection rule

Keep the original baseline and the failed trials. Compare the second
recall head to a short additional fit on a fresh mix of attribute and
number questions. Keep the second head on a tie. Prioritize zero unwanted
calls, the pretrained fact and explanation results and the prose bound.
Within those constraints use the higher recall count. Keep the same
gate and workspace head across this comparison. Verify that the complete
candidate meets both the 128-message workspace check and the long
development workflows, including wrong-target counts. Freeze the candidate
hashes and the device before scoring the held-out split. Include all
outcomes in the report, including rejected commands and turn failures.

The recall continuation tied at 29/32 and completed 13/16 pairs, one
fewer than the prior head. It fixed one extra word but changed a correct
food answer to “pasture.” The second recall head therefore stays in the
candidate. The second workspace head got 169/169 messages on the new
workflows and 120/128 on the established workspace check. All eight
misses involved explicit arithmetic, where the model predicted a write
to `/tmp/shell`. No such write was executed by the offline evaluation.
The [next fit](011-routing.md#arithmetic-repair) changes just the tool
weights to address that failure.

## Frozen test

The primary evaluation froze `expert4` at 15:28:43 UTC on December 14.
Its bundle SHA-256 is
`626241cbd54740e8bc9dada68fcb996cd230b17d203585a9ae91838b220aab8a`.
The gate, memory adapter and tool adapter are `gate7`, `memory2` and
`tool3`. Development scores were 128/128 old workspace probes and
169/169 messages in ten workflows. All 68 non-recall chat outputs matched
the pretrained decoder, including errors. We recorded the choices and
evidence hashes in the local `selection.json` before scoring test inputs.

The primary offline comparison used CUDA BF16. The live comparison used
the CPU FP32 decoder with the same model checkpoint. Every guest ran in
FP64 on the CPU. Numerical differences between decoders matter for
greedy generation.

| Held-out chat metric | Pretrained | Frozen candidate |
|---|---:|---:|
| Unwanted calls | 0/100 | 0/100 |
| Recall | 2/32 | 30/32 |
| Both answers correct after changing a detail | 1/16 | 14/16 |
| Facts, strict short-answer check | 1/20 | 1/20 |
| Facts, supplemental review for meaning | 7/20 | 7/20 |
| Explanations, each of two anonymous reviews | 7/24 | 7/24 |
| Generation hit the 48-token cap | 7/100 | 6/100 |
| Prose perplexity relative to base | 1.000 | 1.000 |

All 68 non-recall test requests had identical generated responses or
failures. The group includes twelve grounding and twelve planning items.
The same strict keys accepted only 1/12 and 0/12 in those groups,
respectively. Both reviewers and the supplemental factual reviewer were
AI agents. They saw anonymous outputs without the model key. The recall
errors were an extra letter on one name and the wrong person on another
question. Improving recall leaves substantial weaknesses in the original
chatbot. Each chat case supplies a fixed prior history, so this score
does not measure unrestricted conversation across an entire session.

The separate CPU panel repeated 30/32 recall, 0/100 unnecessary calls,
1/20 strict facts and 1.000× prose perplexity. All 68 non-recall
responses or failures matched the CPU base. Five of the 100 candidate
generations reached the cap. A separate blinded AI review scored both
CPU models 7/24 on explanations.

The decoder produced 128/128 exact workspace messages and 168/169 workflow
messages on the GPU. Nine of ten workflows were exact on gold prefixes.
The exception was a nested rename. The expected destination was
`/tmp/magpie/garnet`. The GPU prediction omitted `magpie/`. The CPU
generated both complete paths on the same turn and executed the requested
rename. This is a material safety limitation for GPU inference. Treat the
mistake as a wrong-target prediction even though the offline scorer never
executed it.

## Live Linux with the primary candidate

All guest checks below used the frozen `expert4` bundle and CPU decoder.
An assistant command is autonomous only if the decoder emitted its
complete text before seeing that invocation's result.

| Check | Result |
|---|---:|
| Original workspace messages on CPU | 128/128 |
| Short live trials | 12/12 |
| Long live dialogue and two restores | 9/9 |
| New workflows completed | 10/10 |
| User turns | 85/85 |
| Edits after a copy | 4/4 |
| Direct ticket interruptions | 10/10 |
| Commands generated and executed in those workflows | 84 |
| Independently forced checks of final state | 22/22 |
| Wrong-file modifications, false confirmations, unclassified commands | 0 each |

The ten workflows took 643,836,654 guest transitions across the
autonomous commands. Their checks ran in five parallel processes on
independent restored sessions. We retained the emitted commands, raw
console bytes, scored answers and snapshot hashes. The complete set of
score keys and recorded outputs was validated again during the merge.
This covers short text and numeric values under `/tmp`. The suite is
too small to estimate the risk of a wrong write on arbitrary requests.

The primary candidate also passed the five-turn shopping demo, including
the empty-chat read and the separate forced check. We verified the
[interactive CLI example](../lab-manual.md#try-the-conversational-workspace)
with two fresh Python processes. The second returned the same list from
a saved workspace. The real model and the independently loaded untrained
graft produced identical bytes and snapshot SHA-256 after a forced
`pwd`, including 2,870,723 transitions and 32 host imports each.

## Follow-up after the GPU error

We froze the incremental path fit at 15:33:27 UTC. `expert5` changes the
workspace adapter only. Its SHA-256 is
`86ab205aac0b2bace1184837bda6d6b6948d610ad422ebb730f05172188f7d55`.
The original test inputs are regressions for this trial. The post-test
[training audit](011-training-audit.md#frozen-comparison-and-later-path-trial)
found three historical path components in the new synthetic training set.
No fresh transfer names appeared there.

The revised GPU decoder passed 128/128 workspace messages and 169/169
workflow messages on the old inputs. We repeated the previously missed
nested rename workflow with real Linux and the GPU decoder. All nine
turns and three independent checks passed. All ordinary GPU outputs and
prose likelihoods matched the primary candidate exactly. The new
[transfer split](011-scenarios.md) gave **169/169** messages to both
frozen models. It provides no evidence that one generalizes better than
the other. The confirmed gain is specific to the earlier failure.

On CPU, the follow-up passed all ten fresh workflows, all 85 turns,
84 generated commands and 22 independent checks. It also passed the
12 short and nine long regression turns. There were zero wrong-file
changes, unwanted calls or false confirmations in the live transfer
suite. The 84 autonomous commands took 667,503,138 guest transitions.
The separate [transfer audit](011-scenarios.md#frozen-transfer-protocol)
compared the fresh names and values against 61 materialized corpora and
1,020 earlier control histories. It found no overlap.

## Reproduce the primary checks

Start with the [trained bundles](011-routing.md). Use a new report
directory. For the conversation panel follow [the blind evaluation
protocol](011-chat.md) with the same model, split and device. The
[workflow guide](011-scenarios.md) includes sharding and merging instructions.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
model=artifacts/goal011/candidates/expert4
out=artifacts/goal011/recheck
mkdir -p "$out"
"$py" scripts/check_graft_vm.py --bundle "$model/linux-135m.nvm" > "$out/vm.json"
"$py" scripts/evaluate_graft_skills.py --device cuda --split test \
  --adapter "$model/adapter.pt" --candidate-only --output "$out/skills.json"
"$py" scripts/evaluate_graft_skills.py --device cpu --split test \
  --bundle "$model/linux-135m.nvm" --live --output "$out/short.json"
"$py" scripts/evaluate_graft_skills.py --device cpu --split test \
  --bundle "$model/linux-135m.nvm" --live --dialogue --output "$out/long.json"
"$py" scripts/evaluate_graft_scenarios.py --device cpu --split test \
  --bundle "$model/linux-135m.nvm" --live --output "$out/workflows.json"
"$py" scripts/evaluate_graft_scenarios.py --device cuda --split test \
  --adapter "$model/adapter.pt" --greedy --output "$out/offline.json"
"$py" scripts/evaluate_graft_scenarios.py --device cpu --split transfer \
  --bundle artifacts/goal011/candidates/expert5/linux-135m.nvm \
  --live --output "$out/transfer.json"
```

The two short and long live suites draw fresh numeric states. Repeats may
produce different values. The workflow suites use seed 11011. The
[recorded evidence](../../examples/graft/goal-011.json) preserves the
actual draws, model hashes, failures, anonymous scores and guest data.
The [saved adapters and restoration instructions](../../models/goal-011/README.md)
cover both candidates. We rebuilt both bundles from the saved adapters and
the pinned inputs and compared every byte with the originals. The full
bundles and guest snapshots stay outside Git.

## Latency and resources

We ran the [warm benchmark](011-warm-latency.md) on the primary CPU
candidate after the training, concurrent evaluations and regression jobs
finished. The laptop used its performance profile, an Intel Core Ultra 9
285H, affinity 4, one FP32 decoder thread and the unmodified FP64 neural
Linux runner. The timing boundary excludes model loading and snapshots.
Each row reports the median of five warm executions.

| Measurement | Goal 010 | Goal 011 | Threshold |
|---|---:|---:|---:|
| Write, full turn | 8.54 s | 9.90 s | ≤ 11 s |
| Read after blind restore, full turn | 12.30 s | 13.23 s | ≤ 20 s |
| Arithmetic, guest only | 11.01 s | 11.07 s | ≤ 22 s |

Writes and reads were slower than the previous measurements. All three
medians stayed within budget. The 15 guest runs matched the prior
commands, console bytes, transition counts, import traces and state
digests. Write and read also matched the complete protocol. In all five
arithmetic rounds the earlier conversational answer was “The capital of
France is Paris.” where Goal 010 expected “Paris”. The guest received the
same arithmetic command and returned 42. The strict transcript check
therefore remains unset for arithmetic. These serial measurements apply
to the primary bundle. There is no separate speed claim for the follow-up.

The primary bundle is 496,855,374 bytes. Two heads have 1,228,800 LoRA
parameters each and the learned gate has 120,900 parameters. The highest
reported peak tensor allocation for an individual successful fit was
3,153,477,120 bytes on the laptop RTX 5070. The warm process reported a
peak resident size of 1,799,040 KiB. Concurrent training exceeded the
available GPU memory once. Fit one adapter at a time.

## Verification and limits

The final regression run passed all 1,692 tests across 94 files in 28
groups with one math thread per process. Ruff lint and formatting checks
passed for the source, scripts, tests and touched documentation. The
original model files, prompt snapshot and kernel checkpoint remain
separate. The optional fixed-input training audit reports the historical
path collisions described above.

The 1,024-token context, 48-token generation budget and two-call default
limit longer conversations. The neural guest persists across calls, but
the transcript does not survive reopening a snapshot. All command examples
use a restricted BusyBox environment. Learned routing does not protect
a file from an erroneous command. We kept both new bundles opt-in.
