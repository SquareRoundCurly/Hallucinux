# Goal 011 conversational recall data

The first memory trial made several kinds of mistakes on development
conversations. It sometimes gave another person's answer or a number
mentioned later in the chat. For both previous-output prompts it repeated
the assistant's acknowledgement instead of quoting the tool result.
The second curriculum tests whether a wider set of references and
supervision on the final reply help the decoder retrieve earlier details.

## Reproduce the two sets

Run the [context generator](../../scripts/generate_graft_context.py) in
the project environment with unused output directories. The first command
reproduces the original curriculum. The second enables the broader trial.

```sh
PYTHONPATH=src .venv/bin/python scripts/generate_graft_context.py \
  --out artifacts/goal011/context --count 64000 --validation-count 512 --seed 1103
PYTHONPATH=src .venv/bin/python scripts/generate_graft_context.py \
  --memory2 --out artifacts/goal011/context2 --count 128000 \
  --validation-count 1024 --seed 1105
.venv/bin/python -m pytest -q tests/test_graft_context.py
sha256sum artifacts/goal011/context2/*.jsonl
```

Each directory contains `train.jsonl`, `validation.jsonl` and a manifest
in the existing `neural-vm.graft-data.v1` format. Each conversation has a
family label and a `chat` array of role and text pairs. Use
`--data artifacts/goal011/context2 --last-reply` in the
[trainer](../../scripts/train_graft.py) for the second trial. This keeps
all messages visible and applies the loss only to the final assistant
answer and its END token. Earlier acknowledgements, example commands and
tool outputs provide context. The new flag and different data change the
training objective together, so a change in performance cannot isolate
the effect of either one.

## What changed in the second curriculum

Each training family has 6,400 chats. The final request always asks for
a direct answer grounded in earlier text. Conversations have two to five
user turns. The generator inserts up to two brief digressions before the
last question. Some add unrelated numbers to the context.

| Families | Examples of the distinction being taught |
|---|---|
| Duties, owners, possessions, name, personal | Which person owns an object, which object someone chose, and whose preference the user asks about |
| Opinion, suggestion, assistant choice | An earlier suggestion from the assistant compared with the user's own choice |
| Prices, identifiers, date, code | Numbers or short strings associated with different objects, people and events |
| Correction, reassignment | An initial value, its replacement and another entry that stayed the same |
| Ordinal, sequence | An entry at a chosen position among three or four, sometimes given over multiple turns |
| Command, output, two outputs, calculation | A command name in prose or a specific earlier result when the assistant only acknowledged receipt |

Tool histories are synthetic. For example, an earlier `cat` call can
return a number followed by an acknowledgement that omits it. The model
must later retrieve the number from the tool message. No training chat
executes commands or loads a guest. Here `ordinary_chats` counts chats
whose **final request** needs no command, including prior tool histories.
Use [the workflow corpus](011-workflows.md) for active file operations.

## Split checks and measured counts

The validation seed is one greater than the training seed. The new splits
use different people, items, task names, word pools and code prefixes.
Sampled identifiers use three to five digits starting with 1–7 for
training and 8–9 for validation. This restriction does not extend to
calculated sums, small offsets, days of the week or incidental numbers.
Shared phrasing and repeated openings within a split are allowed.

After sampling, the writer rejects shared train and validation openings.
It checks each final target occurs in an earlier message, every assistant
history against 232 held-out histories and every user message against
282 distinct held-out user messages after ignoring case, punctuation
and whitespace. The references come from both splits of the
[ordinary and prose probes](../../src/neural_vm/graft_chat_probes.py).
These checks do not prove semantic separation. The development cases
informed the choice of skills to practice.

| Second curriculum | Training | Validation |
|---|---:|---:|
| Conversations | 128,000 | 1,024 |
| Distinct conversations | 125,207 | 1,021 |
| Distinct first user messages | 64,398 | 765 |
| Assistant histories checked | 434,044 | 3,449 |
| Historical synthetic tool calls | 25,600 | 204 |
| Detected overlaps with held-out data | 0 | 0 |

SHA-256 digests of the second curriculum's JSONL files

- `train.jsonl` — `4aef874f5fafb6fe07098d843d5874f7002b475f10370204362374481bd9e414`
- `validation.jsonl` — `8297df2e399497859310a56adb671dff618d5c190904700640640b0ca9744b83`

## Optional Memory3 continuation

The [third generator](../../scripts/generate_graft_recall_extra.py) is a
small robustness trial for a continued adapter. Some development replies
identified the right category but gave the wrong word or included a
label when the user requested digits. The new dialogues ask about parts
of names, tags and phrases, the positions of short unfamiliar words, and
the distinction between a location label and its number. Other examples
ask about a name before or after a correction, the assistant's first or
second suggestion, or two different observations from the same file.
The historical observations are synthetic. All final requests can be
answered directly from earlier messages.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/generate_graft_recall_extra.py \
  --out artifacts/goal011/context3 --seed 1113 --count 24000 --validation-count 512
.venv/bin/python -m pytest -q tests/test_graft_recall_extra.py
sha256sum artifacts/goal011/context3/*.jsonl
```

Use even split sizes. Half the training rows are sampled again from
Memory2 with a fresh seed, 600 per family. The other half use 12 additional
families with 1,000 examples each. Separate random streams control the
two draws and the final shuffle. Validation uses the same proportions
with seed 1114. Continue to apply `--last-reply` so earlier model
suggestions and commands remain visible as context.

| Memory3 corpus | Training | Validation |
|---|---:|---:|
| Conversations | 24,000 | 512 |
| Distinct conversations | 23,978 | 512 |
| Rows identical to a Memory2 training line | 406 | 0 |
| Assistant histories checked | 85,401 | 1,799 |
| Held-out overlaps detected by the Memory2 audit | 0 | 0 |

SHA-256 digests of the third curriculum's JSONL files

- `train.jsonl` — `a777cb731e2cbe8f453c860766557ab631790fbba53a42f40cd164ca81c3f827`
- `validation.jsonl` — `6860b750ba4c442a1d8b44e7deafe3186a5ccb1d0f9693759ba83e47b2ca198a`

The additional examples and any further optimization steps both affect
performance. Use independent held-out results to assess generalization
beyond the development conversations that motivated this trial.
