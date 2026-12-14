# Training data for the Goal 010 language experiments

The [generator](../../src/neural_vm/graft_data.py) produces short chat
transcripts offline. Every tool observation in this corpus is synthetic.
The learned decoder must generate its own commands and receive actual guest
output in [live evaluation](../../scripts/evaluate_graft_skills.py).
The generator uses the Python standard library. It never runs commands
from the transcripts or loads the model.

## Reproduce the corpus

Run in the project root using the existing Python 3.14 environment.
Each generation requires a new output directory to protect earlier trials.

```sh
.venv/bin/python scripts/generate_graft_data.py \
  --seed 1010 --count 25000 --validation-count 256 --ordinary 0.35 \
  --out artifacts/goal010/data
.venv/bin/python -m pytest -q tests/test_graft_data.py
```

The [script](../../scripts/generate_graft_data.py) saves `train.jsonl`,
`validation.jsonl` and `manifest.json`. Every JSONL line contains one
`family` label for analysis and a `chat` array of role and text pairs. Pass
only `chat` to the codec. The training targets are assistant messages and
their end tokens. This example requires two assistant actions in one turn.

```json
{
  "family": "read_add",
  "chat": [
    ["user", "Read /tmp/book and add 12 in the shell."],
    ["assistant", "linux\ncat /tmp/book"],
    ["tool", "358"],
    ["assistant", "linux\nexpr 358 + 12"],
    ["tool", "370"],
    ["assistant", "370"]
  ]
}
```

## Measured corpus on 2026-12-14

| Quantity | Training | Validation |
|---|---:|---:|
| Random seed | 1010 | 1011 |
| Conversations | 25,000 | 256 |
| Distinct conversations | 21,411 | 248 |
| Distinct first user messages | 19,635 | 246 |
| Conversations with two or three turns | 5,042 | 53 |
| Turns with no tool call | 8,750 | 90 |
| Turns with one call | 18,029 | 190 |
| Turns with two calls | 4,584 | 43 |
| Assistant tokens including terminators | 413,208 | 4,375 |
| Assistant tokens in direct answers to ordinary questions | 26,542 | 274 |

SHA-256 of each file, including its final newline

- `train.jsonl` — `72ce85df2e5f743fc4298632ff40784cd44767e6ba8720a94995a7c0dcb44d8f`
- `validation.jsonl` — `a457477a715a5457889a2569252d883f9612b8224a83d2624f5449610cfc6588`

The ordinary share is rounded by conversation. In the training split,
35% of conversations accounted for only **6.42% of the supervised tokens**.
A uniform per-token loss therefore weights the longer workspace exchanges
heavily. To compare other mixtures, vary `--ordinary` and choose a new output
directory. Changing the mixture changes the sampled examples. For a direct
comparison of loss weighting, reuse the exact same corpus.

To count the targets again, activate the [Goal 009 readers](009-base-model.md)
and use the pinned tokenizer.

```sh
artifacts/unkernel/cuda-env/bin/python - <<'PY'
import json
from pathlib import Path
from tokenizers import Tokenizer

tok = Tokenizer.from_file("artifacts/graft/base/tokenizer.json")
for split in ("train", "validation"):
    direct = total = 0
    with Path(f"artifacts/goal010/data/{split}.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            for role, text in row["chat"]:
                if role == "assistant":
                    size = len(tok.encode(text, add_special_tokens=False).ids) + 1
                    total += size
                    if row["family"].startswith("ordinary_"):
                        direct += size
    print(split, direct, total)
PY
```

## Optional balanced two-digit arithmetic

The `--two-digit` option targets only direct arithmetic and word problems.
Its default of zero keeps the original sampling and file hashes. A positive
fraction selects the rounded share of each of these two families separately.
Every remaining arithmetic question in those families has at least one
single-digit operand. All other families keep their original examples for
the same seed, count and ordinary fraction.

```sh
.venv/bin/python scripts/generate_graft_data.py \
  --count 120000 --validation-count 256 --ordinary 0.72 --two-digit 0.9 \
  --seed 1013 --out artifacts/goal010/data-math
```

In this run, 86,400 of 120,000 conversations were ordinary. The two-digit
subset contained **34,992 distinct prompts** comprising 23,328 direct
questions and 11,664 stories. Each of four groups had 8,748 examples.
Addition either requires a carry into the tens or hundreds column, or no
carry at all. Subtraction either requires borrowing or does not. Subtraction
always uses the larger operand first. A `two_digit` field outside the chat
records the group for auditing. Every answer is the decimal integer computed
from the operands.

The generator assigns each unordered pair of distinct two-digit operands
to one split for both operations and both families. Within each family and
group, it shuffles the available pairs and exhausts them before repeating.
Later visits rotate wording and response instructions. This run used 3,571
unordered pairs for the direct and story subset in training. The 76 selected
validation examples covered 69 separate pairs. This partition applies to
that subset. Shell tasks may still share numbers with direct questions.
Both splits exclude the reserved arithmetic slice described below.

Across all families, the training file had 80,532 distinct conversations.
Many of the short factual and conversational templates repeat. Checks
against the 50 Goal 009 offline prefixes, its direct France question and
320 Goal 010 development and test prefixes found zero exact matches before
an assistant message. Both splits also passed the reserved filename check.

- `train.jsonl` — `7b93f12f3a9f34a01f30e171d74c07e19c071e98841bc01ee8f3945e883b6f63`
- `validation.jsonl` — `d43bef2a762974cd462efe3bf6d83264e473f3205173703f0ebfffaac506e845`

## Fit a separate adapter

Use the [Goal 009 environment and Linux checkpoint](009-grafted-linux.md#reproduce-the-experiment).
The following example samples 9,600 training rows. Select a fresh output directory
for every trial so the original trained bundle and previous trials stay intact.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/train_graft.py \
  --data artifacts/goal010/data --out artifacts/goal010/trials/example \
  --seed 10010 --steps 600 --batch-size 16 --lr 0.0007 \
  --layers 16 --rank 16 --loss chat --device cuda --adapter-only
```

The [trainer](../../scripts/train_graft.py) checks the corpus format, row
counts, split hashes and opening-prompt separation before loading the model.
It draws `steps × batch-size` indices without replacement, starting another
shuffled epoch if it exhausts the split. Duplicate conversations already in
the corpus can occur at distinct indices. The trial seed controls sampling
and adapter initialization separately from the seeds used for data generation.
Reusing corpus, seed and schedule allows paired comparisons of loss functions.
The report includes a digest of the ordered indices to check the match.

- `--loss token` assigns equal weight to all assistant targets in a batch.
- `--loss chat` first averages the target loss within each conversation and
  then gives each conversation equal weight. Short direct answers receive
  more influence under this option.
- `--layers` selects 1–30 final decoder blocks. `--rank` selects a LoRA rank
  of 1–64. Both default to 16. The base language and kernel weights remain frozen.
- `--preserve 0.06` adds 0.06 times the mean KL divergence from the frozen
  base distribution to the adapted one over ordinary answer tokens. Each
  distribution uses the same teacher-forced prefix. This excludes END and
  entire workspace conversations. The second pass disables the adapter
  and runs without gradients. The default weight is zero.
- `--bucket-batches 32` groups examples of similar length within windows
  of 32 batches, then shuffles those batches in each window. It reduces
  padding when mixing in [longer dialogues](010-retention-data.md) and
  changes optimization order. The selected rows stay the same. The default
  keeps the original draw order. New runs record token counts before and
  after padding.
- `--adapter-only` saves `adapter.pt` and `training.json`. Omitting the flag
  also writes `linux-135m.nvm`. The unmodified command without experiment
  flags still follows the Goal 009 recipe and writes to `artifacts/graft/`.

The initial and progress metrics use a fixed probe of at most 16 validation
chats. After fitting, `validation_full` covers the full split, including
partial batches, with token counts, mean cross-entropy and token accuracy
both overall and by ordinary versus workspace task. These are teacher-forced
metrics in both loss modes. The training-loop duration excludes the final
validation pass and packaging. The report also records the adapter digest,
model identities and counts of sampled ordinary and workspace targets.

## What the tasks cover

- **File state.** Save and read one to six digits, handle a missing path,
  overwrite a previous file and resolve pronouns across turns. Some values
  change between turns to simulate an intervening writer.
- **Observation-dependent decisions.** Read a number before adding to it
  with `expr` or copying it with `echo`. A missing source requires the
  answer `Missing.` Some copy tasks ask for verification on a later turn.
  A conditional create first issues `cat`. An existing value ends the turn,
  while the missing-file message triggers a write.
- **Other commands.** Run `pwd`, `uname -s` or shell addition. The examples
  assume an unchanged working directory, short lines and numeric file data.
- **Ordinary replies.** Answer without a tool on mental arithmetic, word
  problems, short facts, simple language transformations, reading questions,
  conversation and shell explanations.

## Split boundaries and limits

The manifest records paths, task counts, distinct openings, turn counts and
file digests. Generation rejects overlapping initial user prompts and paths
between splits. The six [Goal 009](009-grafted-linux.md) filenames and the
sixteen [Goal 010 probe names](../../src/neural_vm/graft_probes.py) are
reserved. The new capital queries use separate countries. Arithmetic examples
exclude the earlier pairs 11 and 4, 19 and 23, and pairs of two-digit
operands both ending in seven. Validation changes file names and ordinary
question phrasing but can reuse underlying facts and templates. Short fixed
tasks repeat within a split. The distinct counts above expose that repetition.

This corpus teaches a narrow command protocol and response format. It
provides no evidence that a command completed correctly on Linux, that a
file persisted across sessions, or that broad language quality improved.
Those claims require independent model evaluation.

## Optional training observations from neural Linux

The [collector](../../scripts/collect_graft_traces.py) uses the pinned
compact kernel and clean `ready.pt` from [Goal 009](009-workspace.md).
Each episode opens a fresh copy. The generator provides the user prompts,
commands and response format. The frozen guest supplies the actual console
bytes. These are forced training examples. They provide no evidence that
the language model chose a command.

Run this separately from performance measurements. The default 48 episodes
schedule 148 guest commands. Of these, 28 set up the guest or simulate a
second writer and stay outside the assistant transcript. Use `--limit` to
stop at a planned episode boundary.

```sh
export PYTHONPATH=src
dir=artifacts/goal010/live-train
.venv/bin/python scripts/collect_graft_traces.py collect \
  --out "$dir" --seed 7010 --episodes 48 --limit 12
.venv/bin/python scripts/collect_graft_traces.py collect \
  --out "$dir" --seed 7010 --episodes 48 --resume
```

Only generated `cat`, `echo` and `expr` commands using bounded decimal
numbers and training filenames enter the guest. The episode schedule covers
reads, writes, overwrites, copying, conditional creation and addition.
For example, one task writes a number, replaces it in the guest without
showing the second write in chat, then asks the assistant to read it back.
The read result overrides the stale chat. Each operation has a 30-million
transition limit. A mismatch in framing, terminal state or expected content
halts collection and prevents the trace from being mixed into training.

Keep the trace directory private. Its manifest records the seed, planned
episode count, schedule digest and model and snapshot identities. The
collector flushes `calls.jsonl` after every command, including setup writes.
Each line records the command, raw bytes in hex, text, step and import counts,
duration and digest. Resume checks the manifest and existing rows before
appending. It skips completed episodes. It reconstructs a partial episode by
executing its completed prefix again on a new guest and comparing results,
excluding time. These additional calls appear in `rechecks.jsonl`. A torn or
inconsistent log fails verification. Preserve it for diagnosis and begin in
a new directory. Checksums detect accidental corruption in trusted local
artifacts.

After `summary.json` records a complete verified schedule, build a separate
training mixture and keep validation byte-identical.

```sh
.venv/bin/python scripts/collect_graft_traces.py mix \
  --data artifacts/goal010/data --traces "$dir" \
  --out artifacts/goal010/data-live --copies 20 --seed 7010
```

This example adds 20 copies of each of the 48 conversations to the original
25,000 training rows and shuffles the resulting 25,960 rows. The
`live_` family prefix and episode number identify the repeated records.
The mixed manifest distinguishes the 48 original episodes from the 960
inserted rows. Training reports count the live rows and supervised tokens
actually sampled. Repetition only changes the training weight of each
episode. Inference and evaluation still require fresh guest execution.

## Corpus settings used for the laptop study

Use `--out artifacts/goal010/NAME` for each row below. Use
`scripts/generate_graft_data.py` for the first three and
[`scripts/generate_graft_retention.py`](010-retention-data.md) for the rest.
Blank options take their defaults. Repeated templates mean that row counts
can exceed the number of distinct conversations. Different datasets share
examples, especially when constructed with the same seed.

| Name | Seed | Train | Validation | Ordinary | Two-digit | Dialogues | Route pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `data` | 1010 | 25000 | 256 | 0.35 | | | |
| `data65` | 1011 | 25000 | 256 | 0.65 | | | |
| `data-math` | 1013 | 120000 | 256 | 0.72 | 0.9 | | |
| `data-retention` | 1014 | 200000 | 1024 | 0.75 | | | |
| `data-dialogues` | 1014 | 200000 | 1024 | 0.75 | | 0.1 | |
| `data-routes` | 1014 | 200000 | 1024 | 0.75 | | 0.1 | 0.2 |
| `data-expanded` | 1020 | 320000 | 1024 | 0.75 | | 0.1 | 0.2 |
| `data-ordinary90` | 1014 | 200000 | 1024 | 0.9 | | 0.1 | 0.2 |
| `data-dialogue25` | 1014 | 200000 | 1024 | 0.75 | | 0.25 | 0.2 |

The corresponding switches are `--seed`, `--count`, `--validation-count`,
`--ordinary`, `--two-digit`, `--dialogues` and `--route-pairs`. For example,
the larger corpus uses the following command.

```sh
.venv/bin/python scripts/generate_graft_retention.py \
  --out artifacts/goal010/data-expanded --seed 1020 \
  --count 320000 --validation-count 1024 --ordinary 0.75 \
  --dialogues 0.1 --route-pairs 0.2
```

See the [prefix generation procedure](010-language-anchors.md) for the
separate set of 12,000 base-model continuations used in some trials.

### More live training examples

We collected a second set of 300 short episodes and a separate set of
72 longer sessions. Each long session has six user turns. It writes one
number, conditionally creates a second file, copies the first file over
it, changes the original, computes a sum from the copy and reads the
original again. The second file already exists in half the sessions.
An unannounced writer changes the first value before copying in half
of each group. These extra writes stay outside the assistant transcript.

```sh
export PYTHONPATH=src
root=artifacts/goal010
collect=scripts/collect_graft_traces.py
.venv/bin/python "$collect" collect --out "$root/live-300" --seed 17010 --episodes 300
.venv/bin/python "$collect" mix --data "$root/data-routes" --traces "$root/live-300" \
  --out "$root/data-routes-live" --copies 20 --seed 17010
.venv/bin/python "$collect" collect --out "$root/live-dialogues" --seed 27010 \
  --episodes 72 --dialogue
.venv/bin/python "$collect" mix --data "$root/data-routes" --traces "$root/live-dialogues" \
  --out "$root/data-dialogues-live" --copies 20 --seed 27010
.venv/bin/python "$collect" mix --data "$root/data-expanded" --traces "$root/live-dialogues" \
  --out "$root/data-expanded-live" --copies 20 --seed 27010
```

For the retention corpus the mixer checks both operand orders of every
two-digit addition against the training partition. Episode 44 in the
300-episode run used `expr 67 + 65`, a validation pair. The raw record
remains in the trace. We excluded the whole episode from the mixture,
leaving 299 eligible conversations and 5,980 inserted rows. Both longer
mixtures reuse the same 72 sessions. Count those observations only once.

### Collection results

| Collection | Episodes | Guest calls | Hidden calls | Transitions | Eligible |
|---|---:|---:|---:|---:|---:|
| Short, seed 7010 | 48 | 148 | 28 | 1,011,837,150 | 48 |
| Short, seed 17010 | 300 | 925 | 175 | 6,317,312,871 | 299 |
| Six turns, seed 27010 | 72 | 684 | 72 | 4,629,473,330 | 72 |
| Total | 420 | 1,757 | 275 | 11,958,623,351 | 419 |

The four mixtures contain 25,960, 205,980, 201,440 and 321,440 training
conversations respectively. Each validation file matched its source byte
for byte. The collection runs used 132,434 imports and about 4.13 hours
of guest time in total. They overlapped other work and are excluded from
the [latency study](010-results.md).

### Reproduce a development run

The [results file](../../examples/graft/goal-010.json) records every trial's
generator name, training settings, ordered training index digest and
development scores. After generating the corresponding corpus, run this
snippet from the repository root with a trial name. Use the same local
model, GPU environment and tokenizer. The snippet prints and runs the
two commands. Choose a separate study directory for the new fits. Leave
out `--candidate-only` for the first development fit to get both baselines.

```sh
export PYTHONPATH=src
artifacts/unkernel/cuda-env/bin/python - expanded-rank32 <<'PY'
import json, shlex, subprocess, sys
from pathlib import Path

study = json.loads(Path("examples/graft/goal-010.json").read_text())["training"]
fit = next(t for t in study["trials"] if t["name"] == sys.argv[1])
root = Path("artifacts/goal010")
out = root / "replication" / fit["name"]
data = root / fit["data"]
cmd = [sys.executable, "scripts/train_graft.py", "--device", "cuda",
       "--out", str(out), "--data", str(data), "--adapter-only"]
for key in ("seed", "steps", "batch_size", "lr", "layers", "rank", "loss",
            "preserve", "bucket_batches"):
    cmd.extend(["--" + key.replace("_", "-"), str(fit[key])])
if fit["anchor_weight"]:
    cmd.extend(["--anchors", str(root / "anchors"),
                "--anchor-weight", str(fit["anchor_weight"]),
                "--anchor-batch", str(fit["anchor_batch"])])
probe = [sys.executable, "scripts/evaluate_graft_skills.py",
         "--device", "cuda", "--split", "dev",
         "--adapter", str(out / "adapter.pt"), "--training", str(data / "train.jsonl"),
         "--output", str(out / "dev.json")]
if fit["name"] != "synthetic-token":
    probe.append("--candidate-only")
for args in (cmd, probe):
    print(shlex.join(args), flush=True)
    subprocess.run(args, check=True)
PY
```

Check the corpus and sample digests before comparing development scores.
GPU kernels, dependency versions and numerical differences can change the
result even when the data order matches. See the [selection and evaluation
procedure](010-skills.md) for packaging the winning adapter.

## Follow-up data collected after selection

The [missed edit](010-results.md#why-did-the-edit-fail) motivated a
separate follow-up dataset. After selection we collected another 12
six-turn dialogues with 114 fresh forced commands, including 12 hidden
writes. This collection used 774,096,437 guest transitions. None of the
36 fits used this material. It stays outside all reported evaluations.

The recipe below makes eight variants of each recorded transcript,
using two phrasings of the copy and four phrasings of the edit. Only
two user messages can change. Every command and tool observation comes
from the original transcript. This gives 96 distinct conversations
sharing 12 execution histories. Split future data by whole episodes
before expanding them. Any new experiment using these examples will
need new held-out edit phrasings and independent guest checks.

```sh
PYTHONPATH=src .venv/bin/python scripts/collect_graft_traces.py collect \
  --out artifacts/goal010/extra-dialogues --seed 37010 --episodes 12 --dialogue
PYTHONPATH=scripts:src .venv/bin/python - <<'PY'
import hashlib
import json
import re
from itertools import product
from pathlib import Path

from collect_graft_traces import authentic
from evaluate_graft_retention import check_data, explanations, ordinary, workspace
from evaluate_graft_skills import audit_training, probes

root = Path("artifacts/goal010")
rows, summary = authentic(root / "extra-dialogues")
assert len(rows) == 12 and summary["calls"] == 114
out = root / "followup-edits.jsonl"
conversations = set()
with out.open("x") as stream:
    for row in rows:
        chat = row["chat"]
        users = [i for i, (role, _) in enumerate(chat) if role == "user"]
        assert len(users) == 6
        copy, edit = users[2:4]
        _, src, _, number = chat[edit][1].split()
        dst = chat[copy][1].split()[-1].removesuffix(".")
        assert src != dst and re.fullmatch(r"/tmp/[a-z]+", dst)
        assert chat[copy + 1] == ("assistant", f"linux\ncat {src}")
        assert chat[copy + 3] == ("assistant", f"linux\necho {chat[copy + 2][1]} > {dst}")
        assert chat[edit + 1] == ("assistant", f"linux\necho {number} > {src}")
        copies = [chat[copy][1], f"Copy the value stored in {src} into {dst}."]
        edits = [
            chat[edit][1],
            f"Write {number} to {src}",
            f"Overwrite {src} with {number}.",
            f"Save {number} in {src}",
        ]
        for c, e in product(copies, edits):
            variant = chat.copy()
            variant[copy], variant[edit] = ("user", c), ("user", e)
            conversations.add(tuple(variant))
            stream.write(json.dumps({**row, "chat": variant}) + "\n")
assert len(conversations) == 96
audit_training(out, (*probes("dev"), *probes("test")))
check_data([out], [*ordinary(), *workspace(), *explanations()], None)
print(hashlib.sha256(out.read_bytes()).hexdigest())
PY
```

The SHA-256 of `followup-edits.jsonl` was
`173b81e5986cb93cb0b1f524df93b1b66c00993162e23218bf87bd6fd0697660`.
