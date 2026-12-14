# Did the embedded computer help?

**Yes, on these twelve arithmetic problems.** With the computer,
Qwen solved 12/12. The same trained weights prompted to answer directly
solved 3/12. The original Qwen2.5-0.5B-Instruct decoder solved 7/12.
All twelve problems supplied every operand in the question. Neither a
file nor an explicit request to use Linux was necessary.

This [experiment](../goals/013-autonomous-internal-computation.md)
measures a small, deliberately structured set of tasks. It gives evidence
for learning to use the computer on familiar operations. It cannot
establish an improvement in general reasoning.

## Matched answers

Each condition received the same user prompts. All used greedy FP32
decoding on CPU. The [paired records](../../examples/graft/goal-013.json)
contain the actual answers, failed generations, guest commands, console
bytes, scores, training identities and timing.

| Condition | All operands supplied | Requires guest files | Total |
| --- | ---: | ---: | ---: |
| Selected Qwen, Linux enabled | 12/12 | 8/8 | 20/20 |
| Same weights and instructions, execution disabled | 0/12 | 0/8 | 0/20 |
| Same weights, instructed to solve directly | 3/12 | 0/8 | 3/20 |
| Original Qwen, instructed to solve directly | 7/12 | 0/8 | 7/20 |

With execution disabled the model made the same first request on 20/20
prompts. The control stopped there, without inventing a console response.
That zero measures dependence on the tool protocol. The direct-answer
controls give the two decoders a chance to solve the problems without it.

The original decoder got all six additions and subtractions, one of three
two-operation calculations and none of three products. The live model
gained five correct answers and lost none, a **41.7 percentage point**
difference. Against its own trained direct-answer control the gain was
nine answers, or **75 points**. That control still asked to use Linux on
three arithmetic problems. Access to hidden files is a different advantage.
It supplies missing inputs, so the eight file tasks are reported separately.

### A scoring problem we found

The planned scorer accepted a bare number and a few short answer forms.
Both direct controls scored 0/12 under that rule. Reading the responses
revealed correct equations such as `925 - 639 = 286`. The table therefore
uses a **post-hoc final-integer score** across all conditions. Equations,
sentences and boxed answers count if their final integer is correct.
Tool requests and incomplete generations receive no credit. The evidence
keeps both scores and every raw completion that terminated.

The original 48-token limit cut off two pretrained replies and one trained
direct reply. Repeating the controls with 192 tokens let all three finish.
They gave incorrect numbers. Neither arithmetic score changed. The live
model has a larger total compute budget because each invocation earns
another decode and runs a real computation.

## What happened inside Linux

The [selected bundle](../../models/goal-013/README.md) completed 20/20
workflows with exact command sequences, actual console results and exact
answers. Its 54 calls executed 502,619,077 guest transitions. The evaluator
made 29 setup calls in fresh guests and three independent checks from
restored snapshots. All three checks passed. There were no wrong-file
writes or false confirmations on this panel.

- **Branching.** The same request asked whether a file held more than
  735. With 632 in the file, the guest comparison returned 0 and Qwen
  read the file containing 3921. With 781 it returned 1 and Qwen read
  the other file, containing 8219.
- **Recovery.** With the primary file present, Qwen stopped after one
  read. With it missing, the BusyBox error led to a second read of the
  backup. No host code chose a branch.
- **Transfer.** Both reserved combinations worked. Qwen found a number
  through a fallback or file reference, added a supplied amount, wrote
  the result, reread it and returned it. Independent reads found 1125
  and 823 at the intended destinations.
- **Depth.** Given only `/tmp/plazamap`, Qwen discovered the next fifteen
  paths in guest responses. Call sixteen read `/tmp/mirrorbus`, returned
  8179 and ended the chain. The model answered `8179` in 227.2 seconds,
  excluding setup. Shorter paths also occurred in training. The test
  holds out the paths and their order.

### Did it actually check the write?

We repeated the same request in two fresh guests. The model read 48563,
asked Linux to add 9306 and wrote 57869. In the second run, a separate
test writer changed the last digit **after** the write. Only Qwen's own
readback exposed that change.

| Guest | Last read | Qwen reply |
| --- | --- | --- |
| Unchanged | `57869` | `57869` |
| Hidden overwrite | `57868` | `Verification failed.` |

This [additional live test](../../scripts/evaluate_graft_interference.py)
reuses one of the offline verification pairs. It is separate from the
twenty matched tasks. It demonstrates detection of this discrepancy.
Automatic repair of an unexpected overwrite remains untested.

## Retention and limits

- The [original shopping conversation](../../examples/graft/goal-012-shopping.json)
  passed 11/11 turns with four independent file checks. The earlier live
  file and arithmetic suite passed 12/12, including the same add request
  on two snapshots, failed reads, copies and conditional creation.
- On CUDA with supplied histories, the previous bundle passed 1/20
  development workflows. The new bundle passed 20/20 on development and
  20/20 on test, including all 74 test messages. It passed the earlier
  128/128 workspace probes, up from 84/128, and 12/12 Goal 012 reasoning
  turns. It passed both members of six verification and six stop-or-continue
  test pairs. These scores measure decoding with correct prior messages.
- **Conversation regressed.** On 100 ordinary CUDA chat prompts, 98 replies
  matched unadapted Qwen. Twice the model tried `cat /tmp/spices` when
  asked what was last on a list supplied in chat. The previous bundle had
  zero unwanted calls on this panel. The chat test records requested
  commands without executing them. Prose perplexity was 1.39 times the
  base value.
- **Prior turns can change the plan.** We tried saving 768 in
  `/tmp/amount` and asking Qwen to add 157, write the result and verify it.
  It wrote 925 and answered `Saved.` without reading it back. A separate
  user request confirmed 925. Repeating the same sequence with `/clear`
  after the initial save kept the file, and Qwen now verified and returned
  925 on its own. Both transcripts are in the evidence under `cli`.
- **Latency is still high.** Guest invocations took a median 13.5 seconds
  and ranged from 7.3 to 23.3 seconds. The median full turn was 29.8 seconds.
  Six benchmark workers shared the laptop with other checks, so these
  timings describe this run. They are unsuitable for precise speed comparisons.

The [training and evaluation instructions](013-training.md) explain the
limits, model selection, independent guest checks and reproduction steps.

## Reproducibility checks

The CPU test suite passed 1,797 tests across 106 files in 28 groups.
We reran both groups affected by changes to the evaluation tests.
The final focused run passed all 360 graft tests, including recomputation
of both comparisons from the archived records. Ruff checks passed.
Restoring from the saved adapter and pinned inputs reproduced the
1,220,917,657-byte bundle byte for byte.
