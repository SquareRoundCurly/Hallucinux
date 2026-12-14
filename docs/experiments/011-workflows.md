# Goal 011 workspace training conversations

[Goal 011](../goals/011-reliable-conversational-workspace.md) asks whether
the decoder can keep file identities straight through edits and detours.
The [sampler](../../src/neural_vm/graft_workflows.py) supplies one to five
user turns per chat. Short examples isolate one request. Longer chats
require references such as “the copy”, “the original” and “my list” to
survive subsequent messages. Independent live evaluation must establish
whether the model can do this over eight to fifteen turns.

All commands, observations and replies in this dataset are **synthetic**.
The generator runs no neural guest and no conventional shell. A training
label of `Saved.` does not verify a file in a real workspace.

## Reproduce the training and validation files

Use the project's Python 3.14 environment from the repository root.
Pick an unused output path. The default sizes and seed are shown explicitly.

```sh
PYTHONPATH=src .venv/bin/python scripts/generate_graft_workflows.py \
  --out artifacts/goal011/workflows --count 120000 \
  --validation-count 1024 --seed 1101
.venv/bin/python -m pytest -q tests/test_graft_workflows.py
sha256sum artifacts/goal011/workflows/*.jsonl
```

The [writer](../../scripts/generate_graft_workflows.py) saves
`train.jsonl`, `validation.jsonl` and `manifest.json` in the
`neural-vm.graft-data.v1` format used by [train_graft.py](../../scripts/train_graft.py).
The validation seed is one greater than the training seed. Each JSONL line
is one full conversation. Only the `chat` role and text pairs enter the
decoder. The `family` label and optional `pair` identifier are for analysis.
An example from the training split follows.

```json
{
  "family": "list_series",
  "chat": [
    ["user", "Start a recipe list with soup, lime, and chips."],
    ["assistant", "linux\necho soup lime chips > /tmp/recipe"],
    ["tool", ""],
    ["assistant", "Saved."],
    ["user", "Add pasta to my list."],
    ["assistant", "linux\necho pasta >> /tmp/recipe"],
    ["tool", ""],
    ["assistant", "Saved."],
    ["user", "What's on the list now?"],
    ["assistant", "linux\ncat /tmp/recipe"],
    ["tool", "soup lime chips\npasta"],
    ["assistant", "soup lime chips\npasta"]
  ]
}
```

## What the labels mean

- **Named lists.** A title such as “recipe list” identifies `/tmp/recipe`.
  Initial items become one space-separated line. An append adds a separate
  line. Replacement overwrites the file. The tool text preserves embedded
  newlines, following the [console framing](../../src/neural_vm/graft_workspace.py).
  Direct create, append and read prompts include the name. In longer chats
  the sampler chooses explicit names for about 65% of follow-ups and uses
  “the list” or “my list” in the rest. Some chats insert an unrelated
  request for the digits in a ticket code.
- **Files and copies.** Save, append, read, and verify short text and
  decimal numbers. Independent file copies use `cp`. A request to copy
  **the number** retains the earlier two-call task of `cat` followed by
  `echo` with the observed value. Edits can target either file. Readbacks
  distinguish the unchanged one from the edited one. Arithmetic tasks
  likewise use the observed number as the first argument to `expr`.
- **Directories and moves.** Create directories with `mkdir -p`, write
  one or two child files, list them with `ls -1 --color=never`, and read
  a child. Other chats rename a file with `mv` and test both paths, or
  delete it with `rm`, check it is missing, recreate it and read it again.
- **Errors and recovery.** Missing inputs to `cat`, `cp`, `mv` and `rm`
  produce command-specific diagnostics. The direct answer is `Missing.`
  unless the user asked for conditional creation. Some chats create
  the missing source and retry the failed operation. Silent successful
  mutations receive `Saved.` A request to write and verify in one turn
  receives the observed file contents.

For each eight requested rows, one **pair** of rows shares the same
history and generated commands through the first differing tool response.
The immediate next assistant messages must differ. Examples include an
external edit to the last list line, a file changing between turns, and
success versus a missing input. The writer checks each pair. The training
sampler may draw either member independently.

## Separation and scope

Training and validation use different path components, list titles and
word vocabularies. File numbers and ticket codes are split by divisibility
by eleven. Validation uses the divisible inputs. This rule does not cover
arithmetic offsets or sums. The writer rejects shared opening prompts and
paths across splits, including child filenames. It excludes 56 reserved
names and 32 list items, including `shopping` and its demonstration items.
It checks each user message and assistant prefix against the
[ordinary evaluation prompts](../../src/neural_vm/graft_chat_probes.py).
The recorded run checked 282 distinct ordinary user messages and 200
complete ordinary prefixes. Wording and concepts can recur across tasks.
These checks do not establish that every test phrase is unfamiliar.

All names and written words use short lowercase strings. Templates cover
plain files under `/tmp` and one directory level. There are no quoted
filenames or arbitrary shell expressions. Single-turn examples may start
with a file already present. The corpus contains no standalone ordinary
conversation sessions. Separate data or a frozen language branch is
needed to study ordinary conversational retention.

## Recorded corpus

| Quantity | Training | Validation |
|---|---:|---:|
| Seed | 1101 | 1102 |
| Chats | 120,000 | 1,024 |
| Distinct chats | 109,102 | 1,014 |
| Distinct openings | 82,484 | 864 |
| Distinct path components | 465 | 138 |
| Single-turn chats | 61,562 | 528 |
| Named list chats | 35,627 | 304 |
| Observation pairs | 15,000 | 128 |
| User turns | 277,449 | 2,349 |
| Turns with two calls | 24,063 | 204 |
| Assistant messages | 570,227 | 4,845 |
| Largest generation bound, including END | 46 | 45 |
| Largest context bound, including generation allowance | 884 | 849 |

SHA-256 digests of the JSONL files, including the final newline

- `train.jsonl` — `72c0afe6c768f950a9d19ae5bd878d8aa42873e4255f1ee95f2bd3de0f26ae2c`
- `validation.jsonl` — `e8d871279056d1af8a7bc23d357b11744c930106a82a6ee1bf957d936916eb4f`

The generator budgets one token per UTF-8 byte before byte-pair merges
and includes role headers, the system message and control tokens. Each
assistant target must fit 48 tokens including END. Each prefix must leave
48 positions within the 1,024-token context. Each turn allows up to two
calls. As a separate check, a small generation at the same seed with
`--count 1200 --validation-count 256` encoded with the pinned Goal 009
tokenizer. Its longest chat used 341 tokens and the longest assistant
target used 18 including END. These counts apply to the small sample.

## Second trial with more list titles

The first development run sometimes produced a related word in place of
the requested title. A title can be one token in the user's sentence and
multiple tokens inside a path. To give the decoder more practice copying
the spelling across that boundary, `--diverse` introduces a pool of
activities, nouns and lowercase names. For example, “the knitting list”
and `/tmp/knitting` use the same characters in different contexts.

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python scripts/generate_graft_workflows.py \
  --diverse --seed 1112 --count 160000 --validation-count 1536 \
  --out artifacts/goal011/workflows2
sha256sum artifacts/goal011/workflows2/*.jsonl
```

The flag doubles the sampling weights of list tasks within both the
paired and unpaired groups. All 29 families remain available. Each list
draw has an 85% chance of using the extended pool. Other tasks draw
45% of their primary path labels from the same pool. The original seed
and data remain reproducible when the flag is omitted. The new isolated
vocabularies exclude the original names and items from both splits
and all reserved words. List items are sampled independently of how
well they suit a particular activity, so some combinations sound unusual.

| Additional vocabulary | Training | Validation |
|---|---:|---:|
| Titles | 307 | 60 |
| Titles ending in `ing` | 201 | 40 |
| Item words | 173 | 34 |
| Titles split into multiple tokens after `/tmp/` | 223 | 38 |
| One token after a space and multiple after `/tmp/` | 176 | 28 |

These token counts use the [pinned tokenizer](009-base-model.md) on CPU.
For each title, encode a space followed by the title and then `/tmp/`
followed by the title, omitting special tokens. Count tokens whose ending
character offset exceeds the prefix length. In the original 42 training
titles, 21 changed from one token to multiple tokens this way.

| Second corpus | Training | Validation |
|---|---:|---:|
| Chats | 160,000 | 1,536 |
| Distinct chats | 152,686 | 1,529 |
| List chats | 73,141 | 699 |
| Distinct path components | 772 | 195 |
| Observation pairs | 20,000 | 192 |
| Largest generation bound | 47 | 46 |
| Largest context bound | 890 | 854 |

SHA-256 digests of the second corpus

- `train.jsonl` — `fd9071a442e8266ff0428cf327e848fc58e9cc6e77b96e6698f6170298514116`
- `validation.jsonl` — `892bdda46796b5b50352be60a40f2c37d28b71836e6fb87b92fb1c967479abd0`

The second corpus changes sampling weights, vocabulary, seed and size
together. A model comparison on these two datasets alone cannot identify
the separate effect of tokenization.
