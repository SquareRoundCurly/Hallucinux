# Goal 011 training data audit

Run this check after generating data and again after the last fit. It
reads JSONL and metadata, rebuilds the gate samples on CPU and checks
the pinned tokenizer. It never loads decoder weights or runs a guest.
Use the language environment from [Goal 009](009-base-model.md) for
the trainer imports and tokenizer. Supply a new report path each time.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONPATH=src \
  artifacts/unkernel/cuda-env/bin/python scripts/audit_graft_training.py \
  --output artifacts/goal011/audit-training-final.json

.venv/bin/python -m pytest -q tests/test_audit_graft_training.py
```

By default the input root is `artifacts` and the scenario seed is
`11011`. Use `--root` and `--seed` to match a different run. The script
expects the tool, shared, context and workflow datasets from Goal 011,
plus the expanded, live-expanded and anchor datasets from Goal 010. It
discovers additional train and validation files under `goal011`.
Each file must match its manifest's SHA-256 and row count. The report
links available fitting records to those same manifests and split hashes.

## What counts as a match

* A **full history** is every ordered role and message up to an assistant
  prediction, including prior tool results. The audit checks all assistant
  positions, including commands and replies following observations.
* A **shortened history** matches when removing earlier turns from an
  evaluation history leaves an exact input seen during fitting. This
  matters when the router selects only the current turn. The audit also
  checks whole prose continuations and components of explicit `/tmp/`
  paths in any message.
* **Validation histories** count training inputs shared with the same
  corpus's validation split or with another corpus's validation split.
  Related training mixtures intentionally reuse training examples.
* The **final utterance** count describes reuse of a user request
  anywhere in a training dialogue, regardless of earlier messages. A
  pronoun follow-up can have different targets after different histories.
* A **gate input** consists of the tokenized latest user request plus
  the two bits indicating earlier history and earlier tool use. The gate
  has no separate input for chat details or previous command text.
  The audit rebuilds sampled requests, optional contrasts and history
  pairs from each record's seed and source hashes. It follows the
  training record even when it points to an alternative context corpus.
  It verifies the recorded training
  digest and label counts. The original trainer records only a validation
  count, so the script checks that count and saves a reconstructed digest.

Digest or metadata failures abort the audit. On an exact history, passage,
path or train/validation collision, the script saves a report and exits
with an error. Reuse of a final utterance or a gate input is reported
separately. Such overlap limits claims of generalization to new routing
requests. The check cannot rule out semantic similarity or prior exposure
during pretraining. It covers fixed offline inputs and reserved workspace
names. Autonomous conversations can diverge from their scoring keys.

## Observed snapshot

`artifacts/goal011/audit-training-2.json` covered the two expanded
corpora, anchors, context, context2 and its two small checks, shared,
tool, workflows and the workflow smoke set. It included completed
training records for memory1 and shared1 and gate records 1 through 3.
Later fits require another run.

| Check | Result |
|---|---:|
| Train, validation and anchor files | 21 |
| Chats including reused rows | 1,176,896 |
| Assistant inputs checked | 3,130,564 |
| Full or shortened history matches | 0 |
| Matching prose answers or reserved paths | 0 |
| Training inputs shared with validation | 0 |

The 1,020 evaluation positions comprised 200 ordinary chats, 32 prose
prompts, 338 scenario predictions, 320 Goal 010 skills probes, 80
supplementary probes and 50 Goal 009 probes. Both development and test
splits were included. The report contains counts and digests only for
these held-out inputs.

The first two gate fits used the same 91,316 rows. The third used
113,816 after adding contrasts. Each training set included **two shared
gate inputs** from generic follow-ups. They accounted for 900 sampled
rows labeled `workspace` in each fit. They matched 10 of 169 scenario
assistant positions per split, 18 of 160 Goal 010 skills positions per
split, and 12 of 50 Goal 009 positions. No ordinary Goal 011 chat or
prose gate input matched. None of the 3,686 validation gate rows matched
any of the fixed evaluation inputs. Each follow-up can produce multiple
assistant predictions, so these counts do not represent unique requests.

The report SHA-256 was
`e8dc3e0a9d4c4155b5b1b3083880e81d80e83237fbdcde00330bdc9759e1b4a2`.

## Frozen comparison and later path trial

The primary run used the first 29 files, including the arithmetic repair.
Its audit found 1,474,880 rows and 4,271,814 assistant inputs, counting
repeated draws, training and validation. No exact full or turn-only
evaluation histories, prose answers, reserved paths or validation inputs
collided. The check ran before fitting the separate path follow-up.

The final audit additionally includes the two `tool4` files and the
fresh transfer split. It examined 4,310,030 assistant inputs in 1,491,520
rows against 1,189 evaluation positions. There were still zero identical
full histories, shortened histories, prose answers or validation collisions.
The path check **exited with an error**. Three combinations of synthetic
syllables had formed historical reserved names in `tool4/train.jsonl`.

| Component | Hits | Earlier evaluation |
|---|---:|---|
| `finch` | 12 | Development scenario |
| `larch` | 8 | Test scenario and prior workspace |
| `merlin` | 10 | Prior workspace |

The 20 scenario hits and 18 old workspace hits intersect on `larch`.
None occurred in the primary fit. The old cases count only as regressions
for the follow-up, which was trained after seeing the GPU path failure.
No transfer path appeared in the training files. The all-stage audit
retains these collisions and its nonzero exit status. To reproduce the
clean primary audit, run the command before generating the optional
path trial. Do not mix the two training populations when interpreting it.

The selected gate learned from 253,516 labeled rows. Two generic
follow-ups also appeared in evaluation. They account for ten assistant
positions in each original scenario split, eight in transfer, eighteen
in each prior workspace split and twelve legacy positions. No ordinary
chat or prose gate input matched training. Folder names, list contents
and the actual histories are distinct from an isolated gate input.
