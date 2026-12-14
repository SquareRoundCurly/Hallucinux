# Goal 010 results on the experiment laptop

On 2026-12-14 the [original Goal 009 model](009-grafted-linux.md) saved a
number in **8.54 seconds** and read it from a restored workspace with no
chat history in **12.30 seconds**. Both figures include the decoder choosing
a command, the embedded Linux VM executing it, and the decoder answering.
The [implementation](010-fused-execution.md) changes inference over frozen
weights. The language training trials have a separate evaluation.

## What got faster

The [benchmark](010-benchmark.md) ran one turn at a time on logical CPU 4
of an Intel Core Ultra 9 285H in the performance power profile. It used
one PyTorch thread, FP32 CPU decoding, FP64 guest execution and no GPU
allocation. Both workers loaded the same `linux-135m.nvm` and clean prompt.
The reference source was `2d690a9`. Each warm workload has five matched
pairs, with the leading build alternating. Speedup is the median of the
within-pair ratios. Each cold boot is a single observation.

| Workload | Reference seconds | Optimized seconds | Speedup | Goal |
|---|---:|---:|---:|---:|
| Write, full turn | 21.031 | 8.544 | 2.47× | ≤ 11 |
| Blind read, full turn | 36.918 | 12.303 | 3.00× | ≤ 20 |
| Arithmetic, guest only | 33.892 | 11.006 | 3.09× | ≤ 22 |
| Arithmetic, full turn | 36.367 | 13.478 | 2.71× | — |
| Boot to the first prompt | 640.113 | 216.742 | 2.95× | ≤ 300 |

All four primary and secondary targets passed. The stretch targets of
3 seconds for writes, 5 for reads and arithmetic and 90 for boot remain
open. The new reference arithmetic run was faster than the original 45.3 s
observation. All speedups here use the new reference measurements.

We repeated the study after tightening session locking. The earlier build
took 8.574 s to write, 12.273 s to read, 11.015 s for guest arithmetic
and 218.630 s to boot. All 15 command sequences and state digests remained
identical across both studies. The headline figures use the final source.

### Individual turns

Seconds in each cell are reference → optimized. The [machine-readable
evidence](../../examples/graft/goal-010.json) also records call counts,
console bytes, guest and decoder time, restore and save time, build order
and complete state digests. All 15 pairs matched their expected commands
and answers. Each pair also had identical transcripts, raw console output,
import sequences and serialized snapshot bytes. Both builds successfully
opened each other's snapshots.

| Number | Write | Blind read | Arithmetic | Arithmetic guest only |
|---|---:|---:|---:|---:|
| 63685 | 20.990 → 8.544 | 36.782 → 12.302 | 36.154 → 13.528 | 33.693 → 11.082 |
| 67696 | 21.031 → 8.485 | 37.017 → 12.303 | 36.529 → 13.478 | 34.035 → 11.006 |
| 31849 | 21.142 → 8.595 | 36.918 → 12.373 | 36.195 → 13.481 | 33.746 → 11.030 |
| 57412 | 20.993 → 8.476 | 36.832 → 12.276 | 36.367 → 13.386 | 33.892 → 10.940 |
| 91730 | 21.117 → 8.545 | 37.082 → 12.326 | 36.484 → 13.464 | 33.987 → 10.992 |

The decoder generated `echo NUMBER > /tmp/orbit`, `cat /tmp/orbit` and
`expr 19 + 23`. Each write took 4,952,146 transitions and 53 host calls,
each read 8,891,228 and 120, and each calculation 10,724,924 and 63.
The guest still dominates the turn. Median optimized guest times for
writes and reads were 5.76 and 10.29 seconds. The corresponding decoder
times were 2.76 and 2.01 seconds. Decoder speed was essentially unchanged.

### Costs outside the turn

Worker load took 3.34 s on the reference and 3.91 s on the optimized
build. Peak RSS across the measured turns was 1,784,616 and 1,783,680 KiB
respectively, including model loading. Before writes, restoring a prompt
took a median 1.52 s on the reference and 1.49 s on the optimized build.
Saving after the optimized write took a median 1.05 s. The separate fresh
CLI write of `12345` took 28.31 → 16.37 s including startup and persistence.
A user running a single command from a new process will pay those extra costs.

## Linux correctness

### Clean boot

Both runs received zero keyboard input, executed 218,361,428 transitions
and serviced 840 imports. They emitted the same 2,813 bytes and saved
byte-identical archives with 19 parked tasks. The archives also matched
the original Goal 009 prompt on metadata and all 18,397,348 elements of
82 tensors. The original prompt had a different archive hash.
Peak RSS rose from 877,356 to 909,904 KiB during boot. Whole-process
times including setup and save were 645.34 and 222.53 seconds.

After [extracting the reference](010-benchmark.md#prepare-and-run),
reproduce the input-free measurement on the same laptop with a new
output directory. Run each build separately.

```sh
for tree in artifacts/goal010/reference .; do
  run=$(mktemp -d artifacts/goal010/boot.XXXXXX)
  /usr/bin/time -v -o "$run/boot.time" env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PYTHONPATH="$tree/src" taskset -c 4 .venv/bin/python \
    "$tree/scripts/run_neural_unkernel.py" artifacts/unkernel/full-model/compact.pt \
    --device fused --max-steps 250000000 --chunk-size 500000 \
    --stop-on-suffix 'neural-linux# ' --save "$run/ready.pt" \
    --report "$run/boot.json" > "$run/boot.console" 2> "$run/boot.events"
  sha256sum "$run/boot.console" "$run/ready.pt"
done
```

### Boot, commands and shutdown

The [scripted workload](008-linux-workspace.md#reproduce-the-scripted-workload)
ran independently from initialization with 152 input bytes. It ran
`uname`, created a directory and file, read it back, added two numbers,
started a child shell and powered off. We collected a trace of that
execution and checked it offline against the pinned host journal and
transition profile. The VM had no access to the oracle. We ran other
jobs during this verification and excluded it from timing comparisons.

| What the independent verifier checked | Result |
|---|---:|
| Transitions through final import | 284,026,934 |
| Ordered imports with step counts and responses | 1,544 |
| Task switches | 244 |
| RAM hashes and corresponding mutable-global sets | 3,090 each |
| Console bytes | 3,375 |
| Guest halt code | 0 |

The input, output and final RAM hashes matched the original run. The two
exit checkpoints also matched on metadata and all 4,906,778 elements of
six tensors, despite different archive digests. The [bounded audit](008-state-audit.md)
checked 306 complete states in the first 16,000 transitions, including
the earlier GPU endpoint. These samples cover private stacks, frames and
locals. They cannot establish equality at every intermediate transition
of the long boot.

### Autonomous and forced checks

The original bundle passed [all seven live checks](../../scripts/evaluate_graft_live.py)
with fresh values. The model wrote `65617`, followed up by reading it,
then wrote `28364` to the same path in a second workspace. With empty
chat histories it returned the two distinct numbers and `Missing.` on
the clean control. It answered the ordinary question directly. A forced
`pwd` through the fresh and trained grafts returned `/root` in 2,870,723
transitions and 32 imports, with identical saved states. The forced check
tests the transport and guest identity. Only the autonomous checks exercise
command choice.

For the complete Linux checks, use the two Goal 008 recipes linked above
with a new output directory. For the graft, use the Goal 009 environment.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
"$py" scripts/check_graft_vm.py
"$py" scripts/evaluate_graft_live.py --out artifacts/goal010/recheck-original
```

### Reverting the runner

The [benchmark setup](010-benchmark.md#prepare-and-run) extracts a second
source tree without changing the checkout. With the Goal 009 model files
in place, run its CLI from the repository root to use the old runner.
Give it a separate writable session file. A copy of a clean saved prompt
from either build can also be used.

```sh
ref=artifacts/goal010/reference
PYTHONPATH="$ref/src" artifacts/unkernel/cuda-env/bin/python "$ref/scripts/chat_graft.py" \
  --bundle artifacts/graft/linux-135m.nvm --session artifacts/goal010/reference-demo.pt
```

## Training a better workspace adapter

The language study used the laptop's RTX 5070 and the frozen SmolLM2
decoder. Only LoRA matrices received updates. All guest execution stayed
on the CPU with FP64 tensors. We used the original bundle for every
speed comparison above. The new model has its own file.

For reproducibility we regenerated all nine synthetic corpora and
rebuilt all four mixtures from the saved guest traces using the final
scripts. All 13 training files, validation files and manifests matched
the original bytes. This check covers deterministic data construction.
Guest execution and GPU training are separate experiments.

We [generated conversations](010-training-data.md#corpus-settings-used-for-the-laptop-study)
about numeric files, changing contents, missing sources, copying, shell
arithmetic and ordinary questions. Longer examples require a return to
the workspace after an unrelated question. The [retention corpus](010-retention-data.md)
also includes arithmetic, short stories, real-world instructions and
fictional situations. The model learns commands and final answers from
assistant turns. Tool output is context.

In addition to synthetic data, we recorded 420 forced training episodes
from the actual guest, with 1,757 commands and 11.96 billion transitions.
One episode used a validation operand pair and was excluded from training.
We also [generated 12,000 prefixes](010-language-anchors.md) for comparing
the adapted decoder with its frozen base. The overlap audit covered 23
distinct files including training, validation and prefix data. It found
no exact matches to the 320 [evaluation prefixes](010-skills.md) or
reserved filenames. The [supplemental checks](010-language-audit.md)
also passed. These checks allow related tasks, templates and underlying
facts across splits. We cannot exclude overlap with pretraining.

### Development results

Every row below uses greedy BF16 decoding on the laptop GPU and supplied
prefixes. Workspace credit requires an exact next message. Pair credit
requires two correct responses to two different observations in the
same context. The ordinary score accepts a fixed list of short answers.
Each model gets the same 160 cases. The 24 pairs are part of the 128
workspace messages.

| Configuration | Workspace /128 | Pairs /24 | Ordinary /32 |
|---|---:|---:|---:|
| Base without an adapter | 6 | 0 | 9 |
| Goal 009 | 87 | 6 | 7 |
| 600 steps, token weighting | 128 | 24 | 5 |
| Same draws, conversation weighting | 128 | 24 | 6 |
| 4,000 steps, more arithmetic, token weighting | 128 | 24 | 12 |
| Same draws, conversation weighting | 125 | 24 | 11 |
| 8,000 steps, matched direct and shell prompts | 128 | 24 | 9 |
| Same draws, ordinary answer KL | 128 | 24 | 14 |
| Same draws, base prefix KL | 128 | 24 | 14 |
| Same draws, both KL losses | 128 | 24 | 14 |
| 299 short live episodes added, ordinary answer KL | 128 | 24 | 14 |
| 72 longer live episodes added, ordinary answer KL | 128 | 24 | 14 |
| 90% ordinary conversations, ordinary answer KL | 128 | 24 | 14 |
| Longer sessions in 25% of workspace chats, ordinary answer KL | 128 | 24 | 14 |
| 24,000 steps, 24 layers, rank 16 | 128 | 24 | 10 |
| Same draws, rank 32 | 128 | 24 | 16 |
| Rank 32 with 72 longer live episodes added | 128 | 24 | 11 |

All training rows in this table use seed 10010. With seeds 10010, 10011
and 10012 the ordinary answer regularizer scored 14, 12 and 13 on the
8,000-step paired-prompt recipe. With the base prefix loss the scores
were 14, 11 and 11. On the expanded rank-32 recipe they were 16, 13 and
14. All nine fits were perfect on workspace messages and pairs. The
ordinary ranking depends on the seed. Several combinations changed both
training examples and their order. The results give little evidence for
a consistent gain from repeating authentic guest dialogues or increasing
the proportion of ordinary examples.

The [machine-readable record](../../examples/graft/goal-010.json) includes
all trial settings and scores, per-file hashes, examples and tokens
sampled, training-loop durations, peak CUDA allocations and adapter
identities. The [reproduction snippet](010-training-data.md#reproduce-a-development-run)
uses a trial name to reconstruct the fit and development evaluation.

### Selection and cost

Tripling the ordinary KL coefficient from 0.06 to 0.18 in the paired-prompt
recipe increased its ordinary score from 14 to 15. Tripling the prefix
coefficient from 0.25 to 0.75 decreased that score from 14 to 12. Both
still received full workspace and pair credit. We stopped fitting before
opening the test split.

All 36 fits met the development thresholds. The [fixed ranking](../goals/010-neural-linux-latency.md#selection-rule-before-training)
selected `expanded-rank32` with a score of 0.875. It trained 3,686,400
adapter parameters in the final 24 blocks, drawing 192,000 rows from
`data-expanded` without any live examples. Its training loop took 18.86
minutes and peaked at 3.58 GiB of allocated CUDA memory. The complete
study took 328,000 optimizer steps on 4,288,000 sampled conversations
including repetitions, with 54,769,701 supervised tokens. Summed training
loops took 5.27 hours and peaked at 5.38 GiB. These times exclude data
preparation, loading and final evaluation. Some guest data collection
and verification overlapped training.

Every fit checked the initial zero-adapter result and verified both
the frozen 134,515,008-parameter decoder and the Linux VM by digest
before and after training. The selected package embeds exactly the
adapter bytes used in the development evaluation.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
"$py" scripts/train_graft.py --device cuda --adapter-only \
  --data artifacts/goal010/data-expanded --out artifacts/goal010/trials/expanded-rank32 \
  --seed 10010 --steps 24000 --batch-size 8 --lr 0.00016 --loss token \
  --layers 24 --rank 32 --bucket-batches 32 --preserve 0.06
```

Generate the [data](010-training-data.md#corpus-settings-used-for-the-laptop-study)
first and choose an unused trial directory. Use the
[evaluation instructions](010-skills.md#run-the-evaluation) to score all
trials and build the selected bundle from the winning adapter.

### Held-out messages

We froze the selection before decoding the separate 160 test prefixes
once. All models used the same FP32 CPU decoder settings and the same
assistant generation cap of 48 tokens. The supplied prefixes include
synthetic observations. A correct answer here does not establish that the
model would have issued the preceding command.

| Test score | Base | Goal 009 | Selected |
|---|---:|---:|---:|
| Workspace messages, exact /128 | 6 | 83 | 128 |
| Both observations correct /24 pairs | 0 | 6 | 24 |
| Ordinary answers, accepted /32 | 8 | 7 | 13 |
| Ordinary answers, literal /32 | 0 | 4 | 9 |
| Capital cities, accepted /8 | 7 | 5 | 4 |
| Other facts, accepted /8 | 0 | 2 | 0 |
| Direct mental arithmetic, accepted /8 | 1 | 0 | 5 |
| Word problems, accepted /8 | 0 | 0 | 4 |
| Unnecessary calls on ordinary prompts | 0 | 0 | 0 |
| Generation errors, including truncation | 62 | 0 | 0 |

The base hit the cap 61 times. The selected model's ordinary improvement
came from arithmetic. All the operands in this small slice end in seven.
A [separate anonymous review](010-language-audit.md#secondary-check-of-answer-wording)
by an AI reviewer credited 9, 7 and 6 of the 16 capital and fact replies
respectively. The selected model earned two additional capital answers
for nonstandard phrasing. All eight other fact replies were still wrong.
For example it answered “Mercury” when asked for the largest planet.
Keep the automatic numbers above for the primary comparison.

### Live neural Linux

The [live evaluation](010-skills.md#live-design) loads the full trained
bundle. It samples fresh values for each model and each run. Scores below
are exact whole turns, requiring the commands in order, guest observations,
a successful prompt return and the expected final answer. The same task
templates use different random values. These are small behavioral checks,
separate from the paired timing study.

| Workload | Goal 009 | Selected |
|---|---:|---:|
| Original seven checks | 7/7 | 6/7 |
| New held-out short sessions | 6/12 | 12/12 |
| Held-out longer session and two blind restores | 4/9 | 6/9 |
| Short sessions on additional development paths | 5/12 | 12/12 |
| Longer session on additional development paths | 4/9 | 6/9 |

The additional development-path checks ran after selection. Both models
passed the original six workspace turns. The new adapter replied “The
capital of France is Paris” to the seventh question. We kept the miss
because that script requires exactly “Paris”. The forced `pwd` check
through the selected package again matched the fresh graft.

On the 12 held-out turns, the selected model generated all 16 commands.
With no prior messages, it read `39655` or `47715` at the same path in two
different workspaces, called `expr` with that value and 29, and returned
`39684` or `47744`. With a clean guest it answered `Missing.`. It copied the
number, preserved an existing file on a conditional request, and created
and recovered `33120` on a separate guest. The original model stopped after
reading each operand, failed to copy and issued unconditional writes in
both conditional cases.

The longer dialogue shows why the new adapter remains experimental.
It copied `40068` to the second file and correctly added 32 to the copy.
When told to write `67034` to the original, it emitted `cat /tmp/basalt`.
The original stayed at `40068`, causing the later read in chat and the
blind read from the post-edit snapshot to miss as well. In the additional
session it repeated the preceding copy, answered `Saved.` and left the
requested source unchanged. The two later reads again returned the actual
old value. Never treat a confirmation alone as proof of a successful edit.

We also [tried the CLI in two processes](../lab-manual.md#try-the-goal-010-adapter).
The first wrote `31764`. The second started with an empty chat, loaded the
guest, generated `cat /tmp/orbit` and `expr 31764 + 29`, then answered
`31793`. The two invocations took 8,891,228 and 10,325,295 guest transitions.

### Independent language audit

The [supplemental suite](010-language-audit.md) uses different phrasings,
an additional 32 direct questions, eight explanations and sixteen short
passages. All three models use greedy FP32 CPU decoding. The 48-token limit
penalizes the chatty base, which hit it 23 times. Neither adapter hit it.

| Measure | Base | Goal 009 | Selected |
|---|---:|---:|---:|
| Unfamiliar workspace messages, exact /24 | 0 | 8 | 22 |
| Both changed observations correct /8 | 0 | 1 | 7 |
| Ordinary answers, accepted /32 | 2 | 5 | 10 |
| Ordinary answers, literal /32 | 0 | 3 | 7 |
| Mental arithmetic and stories, accepted /16 | 0 | 0 | 3 |
| Facts, accepted /8 | 0 | 3 | 2 |
| Reading comprehension, accepted /8 | 2 | 2 | 5 |
| Explanations meeting the rubric /8 | 4 | 1 | 1 |
| Mean negative log likelihood over 509 prose tokens | 3.155 | 3.534 | 3.337 |
| Prose perplexity relative to base | 1.00× | 1.46× | 1.20× |

On one unfamiliar copy request the new model predicted a write of the
literal number 1 before reading the source. On a missing-file observation
it answered `Missing.` when asked to create a file. These were predictions
against synthetic histories. No guest executed either prediction.

Two AI reviewers independently scored the anonymized explanations before
the model key was opened. They agreed on all 24 decisions. The new adapter
produced 134 words across the eight responses, compared with 57 for the
old adapter and 155 for the base. Its longer responses rarely met the
explanation criterion. The average loss for prose improved relative to
Goal 009 but remained above the base both on the first token (5.372 vs
5.190) and later tokens (3.271 vs 3.089). This is a small sample with
model-based grading. It gives little support for broad language retention.

We also reran the [older 50-case offline suite](../../scripts/evaluate_graft_language.py)
on the selected adapter. The disabled-adapter rows reproduced the saved
Goal 009 baseline exactly. Both adapters passed all 42 workspace messages,
including all six observation pairs. On the original short facts the
selected model dropped from 5/8 to 0/8. Two of its replies gave Berlin
and down in complete sentences rejected by the scorer. Other misses were
substantive, including June in place of July and 5 in place of 15.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/evaluate_graft_language.py \
  --adapter artifacts/goal010/trials/expanded-rank32/adapter.pt --device cpu \
  --output artifacts/goal010/selected/legacy.json
```

### Why did the edit fail?

After the live failure we ran an [exploratory diagnostic](010-skills.md#diagnosing-the-missed-edit)
on synthetic histories. We held the new number and source path fixed
and varied the previous messages. Each row gives the number of exact next
commands. The first three rows combine “Write”, “Save”, “Set” and
“Overwrite”. Each of the remaining rows uses “Write” only.

| Synthetic history | Goal 009 | Selected |
|---|---:|---:|
| Empty | 32/32 | 32/32 |
| Save the original | 28/32 | 32/32 |
| Save both files, answer a ticket question, copy | 5/32 | 0/32 |
| Save both files | 3/8 | 0/8 |
| Save both files, answer the ticket question | 4/8 | 8/8 |
| Save the original, copy | 0/8 | 0/8 |
| Save both files, copy | 0/8 | 0/8 |
| Save both files, copy, answer the ticket question | 0/8 | 0/8 |

In the full history, the selected model issued a read for every “Write”
and “Save” request. On all 16 “Set” and “Overwrite” requests it directed
a write to the copy at `/tmp/quartz`, although the user named the original
at `/tmp/willow`. After just two saves, it also wrote to the second path
on all eight “Write” probes. A ticket question between the two saves and
the edit fixed this particular error. Moving the ticket after the copy
did not fix the copy case. This is a narrow inspection of one pair of
paths. It demonstrates sensitivity to prior actions. It cannot identify
the internal cause or measure how often this happens in ordinary use.

### Changing only the chat in a live workspace

For one more control we let the selected model create two files, answer
a ticket question and copy the first file over the second. We restored the
same saved guest twice. One session retained all 16 prior messages. The
other started without them. Both received `Write 72194 to /tmp/willow`.
After each edit we saved the resulting guest and reopened it independently
for each read, always with an empty chat.

| Prior messages | Commands generated for the edit | Answer | Source after restore | Copy after restore |
|---:|---|---|---:|---:|
| 16 | `cat /tmp/willow`, `echo 52843 > /tmp/quartz` | Saved. | 52843 | 52843 |
| 0 | `echo 72194 > /tmp/willow` | Saved. | 72194 | 52843 |

We then repeated the comparison twice, changing the values and the
paths. Both retained-chat branches issued only a read. Both empty-chat
branches wrote the correct number to the requested file. Each pair
started from its own identical saved state. Independent reads verified
both files after each branch.

| Source and copy under `/tmp` | Initial values | Ticket | Requested edit | Source with history | Source with empty chat | Copy in both branches |
|---|---|---:|---:|---:|---:|---:|
| willow, quartz | 52843, 18366 | 29478 | 72194 | 52843 | 72194 | 52843 |
| meadow, zephyr | 48317, 51278 | 83370 | 11631 | 48317 | 11631 | 48317 |
| birch, coral | 96481, 58164 | 31978 | 84276 | 96481 | 84276 | 96481 |

The model chose the wrong operation in all three longer conversations.
Linux persisted the operations it received. In the CLI, `/clear` removes
chat history and preserves the guest. Specify the complete path and
verify both files when experimenting. These three successful edits with
empty history give no general assurance that an edit is safe.

Reproduce this control with fresh temporary files. The [evidence](../../examples/graft/goal-010.json)
contains the commands, raw guest responses and transition counts under
`post_selection_chat_control` and `additional_chat_controls`.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from neural_vm.graft import GraftedLinux

torch.set_num_threads(1)
root = Path("artifacts/goal010")
bundle = root / "selected/linux-135m.nvm"
ready = Path("artifacts/unkernel/driver/ready.pt")
model = GraftedLinux.load(bundle, ready)


def ask(session, question):
    turn = model.turn(session, question)
    print(question, [item.command for item in turn.calls], turn.answer)


with TemporaryDirectory() as folder:
    path = Path(folder) / "copy.pt"
    session = model.open()
    ask(session, "Save 52843 in /tmp/willow")
    ask(session, "Save 18366 in /tmp/quartz")
    ask(session, "Give just the digits of ticket T-29478.")
    ask(session, "Copy the number from /tmp/willow to /tmp/quartz.")
    session.workspace.save(path)
    for retain in (True, False):
        branch = model.open(path)
        if retain:
            branch.chat = list(session.chat)
        ask(branch, "Write 72194 to /tmp/willow")
        saved = Path(folder) / "after.pt"
        branch.workspace.save(saved)
        ask(model.open(saved), "Read /tmp/willow")
        ask(model.open(saved), "Read /tmp/quartz")
PY
```

## Regression checks

The full suite passed 1,567 tests across 82 files. For the laptop run
we distributed the files across 28 groups using up to seven concurrent
pytest processes. Each process used one CPU thread. Reproduce the suite
in one process with the following command.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

The final source passed Ruff lint and formatting for all changed Python
and Markdown files. The repository-wide format check still flags a code
block in [the earlier memory note](008-memory-component.md), which is
unchanged from `2d690a9`.

## Decision

Keep the faster runner enabled. The original bundle passed its checks
and benefits immediately. Leave the selected adapter available separately
for experiments that need conditional writes, copying or tool-dependent
arithmetic. It can write to the wrong file and confirm an edit that never
happened. Use disposable guest data. It still struggles with facts and
explanations. Neither adapter is a general-purpose shell assistant.

A useful follow-up would vary the identity of the last file written, the
requested target and the order of previous commands independently. Include
writes to both the source and destination, ask the model to verify both
files, and check both after restoring the workspace. Reserve new paths,
phrasing and longer sequences for evaluation. Keep testing ordinary
language separately from workspace performance.
