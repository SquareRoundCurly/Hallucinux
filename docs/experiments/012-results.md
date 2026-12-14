# What the model did with the list

[Goal 012](../goals/012-reasoning-capable-embedded-workspace.md) ·
[Training recipe](012-training.md) ·
[Machine-readable results](../../examples/graft/goal-012.json) ·
[Restore the model](../../models/goal-012/README.md)

The strongest evidence came from two conversations that looked identical
to the model. In each, a file contained `bread ham nuts jam` on the first
line and `olives` on the second. Asked for the second item from the end,
the model read the file and answered **jam**. We challenged that answer.

* In one guest the file stayed the same. The model ran another read
  and stood by **jam**.
* In the other guest we appended `cake` without telling the model. It
  read the file again and changed its answer to **olives**.

The model saw the changed bytes only through its own command. Both
independent restores confirmed the final files.

## Original conversation

We transcribed the [eleven prompts and observed failures](../../examples/graft/goal-012-shopping.json)
into a regression fixture. The new evaluation began from a clean neural
guest. The original `expert5` replay reproduced every reported command,
observation and answer. Both models kept a continuous chat throughout.

| Live CPU check | Goal 011 expert5 | Goal 012 gated3 |
|---|---:|---:|
| Turns passed | 5/11 | 11/11 |
| Independently restored files correct | 2/4 | 4/4 |
| Model-generated commands | 8 | 10 |
| Guest transitions for those commands | 63,474,308 | 78,626,303 |

The selected model greeted the user and answered the Hungary and France
questions without guest calls. When asked for the second item “from the
last”, it read both lines and answered `eggs`. On challenge it checked
again. It identified the break before `butter` and generated three
commands in response to the edit request.

```sh
cat /tmp/shopping
echo milk bread eggs butter > /tmp/shopping
cat /tmp/shopping
```

The first read returned `milk bread eggs\nbutter`. The last returned
`milk bread eggs butter`. Only then did the model answer “Saved.”
On the repeated request the model read the file and answered “Already on
one line.” It issued no further write. The edit turn took 42.6 seconds.
The eleven turns took 150.4 seconds in total, excluding setup and blind
checks. Concurrent jobs make these illustrative timings.

The original conversation does not explicitly ask for a count. In a
separate CLI check we rebuilt the bundle, created the list, appended butter
and closed the process. A new process restored the saved guest with an
empty chat, ran `cat /tmp/shopping` and answered `4` from the two lines.

## Development and selection

We used [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775).
The two GPU fits updated 2,457,600 LoRA parameters. Training loops took
106.8 and 56.3 seconds on the laptop RTX 5070. The peak PyTorch tensor
allocations were 6.21 and 4.80 GB. The base and Linux fingerprints stayed
fixed across both fits.

| Development run | Correct workflow turns /12 | Unwanted calls on 100 ordinary prompts |
|---|---:|---:|
| Unadapted Qwen | 0 | 0 |
| First adapter | 9 | Unmeasured |
| Follow-up adapter | 12 | 51 |
| First gate | 11 | 3 |
| Gate with additional contrasts | 12 | 2 |
| Calibrated gate | 12 | 0 |

Workflow messages were generated independently from gold histories on
CPU. Ordinary chat used CUDA. A full workflow turn requires the commands
and the answer. The first adapter passed the original live conversation
but repeated a stale answer on a changed development file. The follow-up
fit addressed that failure and interrupted edits. It also tried to read
files for many ordinary questions. The learned gate restored direct chat.

One development turn exposed an overly strict scorer. “Hungary's capital
is Budapest.” was rejected for the first gate. We added that construction
to the capital rubric before transfer and retained the first score. The
calibrated model matched 11 of 12 development turns literally. The
[training notes](012-training.md) detail calibration on development
prompts. The original conversation was available during development.
We froze the adapter, router and model choice before scoring transfer.

## Held-out evidence

All four new CPU workflows passed, covering **12/12 live turns** and
**4/4 independent file checks**. Eleven answers matched literally. The
other was “Paris” instead of a complete sentence.

| Workflow | Observed behavior |
|---|---|
| Multiline contents | Returned both lines, counted five items, joined and verified them, then recognized a redundant edit |
| Interrupted replacement | Located the third item, answered a geography question, replaced silk with linen, verified it and answered the follow-up |
| Unchanged file | Read again on challenge and kept the correct answer |
| Changed file | Recomputed the answer from a newly appended line |

The decoder generated 15 commands covering 128,312,661 guest transitions.
The evaluator issued eight separate setup or hidden-change commands and
four blind reads. No wrong-file writes, false confirmations or unclassified
commands were observed on this panel. These are small, bounded trials.
The fixtures hold out file paths and full conversations. Some word choices,
prompt forms and operations recur across training and evaluation.

On a separate CUDA chat panel, all 100 replies matched unadapted Qwen,
with no unwanted commands. This preserves the base's errors too. The
strict scorer accepted 8/20 factual answers and 21/32 recall answers.
Two of 16 longer prose passages went to the workspace adapter. Prose
perplexity was 1.16 times the base value.

## Remaining failures

* Given synthetic correct histories ending at a tool result, the decoder
  generated **470/478** final answers exactly and passed both sides of
  63/64 paired checks. The eight errors involved reverse positions,
  especially fourth from the end. Forward positions scored 43/43,
  counts 26/26 and exact contents 20/20. These are conditional answers.
  They do not measure autonomous tool use.
* On the [earlier workspace probes](010-results.md) the frozen candidate
  scored **84/128**, down from the [Goal 011 result](011-results.md)
  of 128/128. Conditional actions and arithmetic chains account for the
  misses. The 135M bundles and the original CLI default remain available.
* Training targets short lists of single-word items. Multiword items,
  quoting arbitrary paths, general shell use and long chats remain open.
  A decoder can issue an incorrect command. The learned gate cannot
  enforce file safety. Use disposable guest data.

## Verification

The CPU suite passed 1,734 tests across 100 files in 28 groups during
development. After the final evaluator and checkpoint updates, the
focused run passed all 303 graft tests. Ruff passed for the code and
formatting checks passed for the code and touched documentation. We
reconstructed both the selected Qwen bundle and the previous `expert5`
bundle and compared each with its original byte for byte.
