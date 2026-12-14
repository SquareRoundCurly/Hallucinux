# Goal 010 language and live workspace evaluation

Use the [evaluation script](../../scripts/evaluate_graft_skills.py) to compare
the pretrained decoder, the [Goal 009 adapter](009-grafted-linux.md) and a
new adapter. The [probes](../../src/neural_vm/graft_probes.py) have separate
development and test partitions. Choose the candidate on development data.
Freeze its digest, model settings and scoring rules before running the test
partition. The test scripts are public, so separation depends on this protocol.

## Run the evaluation

From the repository root, use the [local readers](009-base-model.md) and
the [generated corpus](010-training-data.md). Score each adapter with
its own training file. This example starts with the short token-weighted
fit on the first synthetic dataset. Use fresh directories for a new study.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
root=artifacts/goal010
trial="$root/trials/synthetic-token"
data="$root/data"

"$py" scripts/evaluate_graft_skills.py --device cuda --split dev \
  --adapter "$trial/adapter.pt" --training "$data/train.jsonl" --output "$trial/dev.json"
```

By default the reference is `artifacts/graft/adapter.pt`. The report records
its digest and whether it matches the original Goal 009 adapter. Use
`--candidate-only` for repeated development comparisons against the same
saved baselines. Use `--device cuda` for BF16 decoder inference, or CPU for
FP32. Keep the same device throughout a comparison. The reference loader
disables its adapter to measure the pretrained base before enabling it for
the reference run. Candidate dimensions can differ.

After scoring every trial, freeze the [development ranking](../goals/010-neural-linux-latency.md#selection-rule-before-training).
The [selection script](../../scripts/select_graft.py) requires a fresh
package directory. It leaves `adapter.pt` in the winning trial and writes
`selection.json` and `linux-135m.nvm` together. Omitting `--out` displays
the ranking without creating files.

```sh
package="$root/selected"
"$py" scripts/select_graft.py "$root"/trials/* --out "$package"
winner=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"])' \
  "$package/selection.json")
trial="$root/trials/$winner"
data=$("$py" - "$root" "$trial" <<'PY'
import json, sys
from pathlib import Path
root, trial = map(Path, sys.argv[1:])
digest = json.loads((trial / "training.json").read_text())["corpus"]["train"]["sha256"]
print(next(p.parent for p in root.glob("data*/manifest.json")
           if json.loads(p.read_text())["train"]["sha256"] == digest))
PY
)
```

Now evaluate the test partition with both baselines and the complete trained
bundle. Check `original_goal009`, compare `adapter_sha256` in both reports
to the selection, and verify the live bundle and training file hashes.
The live test also requires the clean Goal 008 prompt snapshot.

```sh
"$py" scripts/evaluate_graft_skills.py --device cpu --split test \
  --adapter "$trial/adapter.pt" --training "$data/train.jsonl" --output "$trial/test.json"
"$py" scripts/evaluate_graft_skills.py --device cpu --split test --live \
  --bundle "$package/linux-135m.nvm" --ready artifacts/unkernel/driver/ready.pt \
  --output "$root/live-test.json"
"$py" scripts/evaluate_graft_skills.py --device cpu --split test --live \
  --bundle artifacts/graft/linux-135m.nvm --output "$root/live-test-original.json"
```

Each report uses `complete` to distinguish a finished evaluation from partial
progress. A live test with missed turns returns exit code 1 and preserves the
report. The offline script reports all scores without applying a selection
threshold. The following test uses small substitutes and no downloaded models.

```sh
.venv/bin/python -m pytest -q tests/test_graft_skills.py
```

## Offline design

Each split contains **160 unique prefixes**. The first assistant message
following the prefix is generated greedily with a 48-token limit. The earlier
messages, including commands and tool results, are synthetic. No guest runs
during this measurement. A correct second command here only shows what the
model does after receiving the given prefix. The live trials check whether
it produces the entire sequence itself.

| Targets per split | Messages |
|---|---:|
| Reads and writes with familiar wording and paraphrases | 24 |
| Overwrites and pronoun follow-ups | 12 |
| Observations contradicting earlier writes | 12 |
| Conditional read or create, including the first call | 18 |
| Read and add, including missing files and the final sum | 30 |
| Read and copy, including missing files | 24 |
| Explicit shell arithmetic | 8 |
| Capital cities and other short factual answers | 16 |
| Direct mental arithmetic and word problems | 16 |

Each split holds back six offline path names and two more for live runs.
Capital countries and pairs of unequal two-digit arithmetic operands ending
in seven are reserved from the new curriculum. Eight addition problems per
split use the same operands for both a direct question and an explicit shell
request. The arithmetic slice has a predictable last digit and covers only
a narrow set of combinations. Other factual questions can reuse concepts
from training.

On 2026-12-14 all 320 prefixes were distinct. The prefix audit found zero
exact matches and zero reserved paths across the 25,000 training and 256
validation rows in the [original corpus](010-training-data.md). Passing
`--training` checks the given JSONL file against every prefix of the selected
split and rejects any reserved filename from either split. This check covers
exact prefix overlap and filenames. Similar phrasing, pretrained knowledge
and the same underlying facts can still occur.

### Read the scores

The `cases` array contains prompts, targets and accepted answer variants.
Its digest identifies the suite. Each model's `rows` array uses the same order
and preserves the generated response or a generation error. Compare the
following quantities in each model's `summary`.

- `groups.workspace.exact` counts all 128 workspace targets literally.
  A valid command with the wrong path can score a routing hit while failing
  the exact command check.
- `both_exact` counts 24 pairs. In a pair only the last tool observation
  changes. Both predictions must match their distinct targets. Pairs cover
  stale chat, conditional branching, arithmetic operands and copied values.
- `groups.ordinary.correct` counts 32 direct short answers. The scorer
  accepts the target, “The answer is” followed by the target, and listed
  equivalents after normalizing case, whitespace, final periods and
  exclamation marks. It checks the entire response. `exact` keeps the
  literal score. Unlisted valid phrasings can still be missed.
- `unnecessary_calls` counts valid calls on the ordinary prompts.
  `errors` includes malformed output, empty replies, unexpected control
  tokens and generations that hit the cap. `truncated` counts the last
  category separately. Every error counts as a miss.

## Live design

The candidate bundle receives **12 turns** with 16 expected invocations
and a hard upper bound of 24. A system random source samples four distinct
five-digit values after loading the model. The two hidden-state arithmetic
requests share their wording with an absent-file control. Likewise, one
conditional prompt is used on both an absent and a populated destination.

1. Ask the model to write a number in session A, overwrite it, then read it
   back using a pronoun. Save the actual guest after the overwrite.
2. Ask it to write another number at the same path in a clean session B.
   Save this guest separately.
3. Restore A and B independently with empty chats and ask the same question
   about adding a fixed number to the file. The model must generate `cat`
   and then `expr` using the value received from the guest. Repeat against a
   fresh shell and expect a missing-file answer after `cat`.
4. Restore A, ask the model to copy the value into another file, then reopen
   that guest and read the destination with no chat history.
5. Ask for conditional creation on a clean shell and on the copy. The clean
   shell requires a second call to write the fallback. The copy requires a
   direct answer from the first observation. Restore the newly created file
   and check its contents with an independent read.

Only the question reaches the model. Expected commands, observations and
answers are scoring keys. The live evaluator never supplies command frames.
It blocks Python subprocess launches and `os.system` during these turns after
initial model setup. A pass requires the exact calls in order, actual guest
observations, completed console status, positive guest steps and host-call
counts, and the expected final answer. Equivalent command sequences can fail
this strict protocol. Each completed turn retains raw console bytes in hex.
If generation fails, the record preserves emitted lines and the error.
Dependent turns without a usable guest count as misses. Independent trials
continue. Temporary guest snapshots are discarded at the end of the run.

## Additional long session

The optional `--live --dialogue` run uses the first two reserved paths
from the split in a separate workspace. It has no role in model selection.

```sh
"$py" scripts/evaluate_graft_skills.py --device cpu --split test --live --dialogue \
  --bundle "$package/linux-135m.nvm" --output "$root/dialogue-test.json"
"$py" scripts/evaluate_graft_skills.py --device cpu --split test --live --dialogue \
  --bundle artifacts/graft/linux-135m.nvm --output "$root/dialogue-test-original.json"
```

In the first seven turns the model must save different numbers in two
files, answer an unrelated question about a ticket number, copy the first
value over the second, edit the original, calculate from the copy and read
the edited file. The last two turns ask the same question with empty chat
history on snapshots saved immediately before and after the edit. The
numbers come from a fresh random draw. The expected responses test whether
the model keeps the ticket number, old destination, copied value and edited
source separate. A perfect run takes ten live commands over nine turns.

## Diagnosing the missed edit

After seeing a missed write in the live test, we used
[`probe_graft_edits.py`](../../scripts/probe_graft_edits.py) to vary the
preceding conversation offline. This exploratory diagnostic has no role
in selection. It uses the two development filenames and eight independent
sets of four distinct numbers from seed 31010. Its observations come from
the expected development transcript. It scores the next command only.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
trial=artifacts/goal010/trials/expanded-rank32
package=artifacts/goal010/selected
"$py" scripts/probe_graft_edits.py --adapter "$trial/adapter.pt" \
  --output "$package/edit-probe.json"
"$py" scripts/probe_graft_edits.py --adapter "$trial/adapter.pt" \
  --history-controls --output "$package/edit-controls.json"
```

The first run produces 96 prefixes. Each value and filename is held fixed
across twelve conditions. Compare “Write”, “Save”, “Set” and “Overwrite”
with empty history, one previous save or two saves followed by a ticket
question and a copy. The response must match the complete write command.
A `cat` command counts separately as a mistaken read, even if a subsequent
message might have repaired it.

The second run keeps the wording “Write” fixed across five more histories.
Two stop after the second save or the ticket. Others copy immediately after
the first or second save. The last condition places the ticket after the
copy, using the same previous messages as the full history in a different
order. These 40 extra prompts test how sensitive the edit is to earlier
messages. All intended writes target the original file.
