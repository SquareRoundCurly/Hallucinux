# An optional language retention corpus for Goal 010

The [retention generator](../../scripts/generate_graft_retention.py) tests
whether a broader mix of ordinary conversations helps the decoder keep its
language skills while learning when to invoke Linux. It writes the same
JSONL format accepted by [train_graft.py](../../scripts/train_graft.py)
with `--data`. The [original generator](010-training-data.md) remains
available for reproducing earlier trials.

## Generate a trial

Choose a fresh output directory. This example requests 150,000 ordinary
chats and 50,000 synthetic workspace chats, plus a separate validation set.
Use `--ordinary 1` for direct answers only. Shares refer to conversations.
Longer answers and tool calls can change the fraction of target tokens.

```sh
.venv/bin/python scripts/generate_graft_retention.py \
  --out artifacts/goal010/data-retention --seed 1014 \
  --count 200000 --validation-count 1024 --ordinary 0.75
```

The [sampler](../../src/neural_vm/graft_retention.py) uses a local seeded
random generator, short hand-written templates, fictional context and
integer arithmetic. All workspace commands and observations are synthetic.
Generation runs no model or guest. Both splits are built and checked in
memory before the output directory is created.

| Ordinary chats per 100 | Exercise |
|---:|---|
| 20 | Add or subtract two two-digit numbers in varied phrasings. |
| 10 | Apply one of these operations to a short story. |
| 10 | Choose the operation, form an expression or give a place value, then answer a follow-up asking for the full result. |
| 10 | Copy references, preserve or change letter case, and extract or reverse digits. |
| 8 | Sort, rotate, reverse, deduplicate or combine words. |
| 12 | Track people and objects after one object changes location. |
| 10 | Apply a fictional entry rule, then explain the decision in one sentence. |
| 10 | Track the colors people chose after a correction, swap or confirmation. |
| 10 | Turn statements into questions, change tense, combine clauses, or write a reminder or thank-you. |

Questions about facts draw on the supplied scenario. Each direct opening
is unique within a split. The templates and some follow-up questions
recur. Each arithmetic family rotates evenly through addition with and
without a carry and subtraction with and without borrowing. The sampler
draws without replacement within each group until it has used all the
pairs, then reshuffles and varies the wording. Train and validation share
arithmetic templates and some story nouns. The new non-arithmetic tasks
use separate names, items and places for each split.

## Optional longer sessions

```sh
.venv/bin/python scripts/generate_graft_retention.py \
  --out artifacts/goal010/data-dialogues --seed 1014 \
  --count 200000 --validation-count 1024 --ordinary 0.75 --dialogues 0.1
```

`--dialogues` replaces a fraction of workspace chats, rounded separately
for each split. The command above requests 5,000 mixed training sessions
and 26 mixed validation sessions. A separate random generator preserves
every other row and its position for the same seed. The default is zero.

Each mixed session has five to eight user turns and two distinct paths.
It combines a save, an optional overwrite, a conditional read or create,
a copy and a read followed by `expr`. A question about digits in an
unrelated label interrupts the workspace conversation. Some sessions
include a readback or a return to the original source. External changes
can make the old value stale before copying or adding. The next command
uses the latest tool observation. Every turn has at most two calls.

The trainer counts these whole sessions as workspace examples, including
the direct interruption. With the small verification run below and
`--dialogues 0.1`, 10 training and two validation rows changed. Those 12
sessions encoded to 399–555 tokens each with the pinned Goal 009 tokenizer.
Longer histories increase padding and memory use in mixed batches.

## Paired arithmetic requests

The first 8,000-step fit on the short retention corpus missed six explicit
shell additions on development. Five predictions contained the right number
without calling Linux. To test whether matching the operands between routes
helps, generate another training split.

```sh
.venv/bin/python scripts/generate_graft_retention.py \
  --out artifacts/goal010/data-routes --seed 1014 --count 200000 \
  --validation-count 1024 --ordinary 0.75 --dialogues 0.1 --route-pairs 0.2
```

In this corpus each of 9,000 pairs has exactly the same addition, with a
change in how the user asks for it. One prompt asks for a direct answer.
The other requires an `expr` call, the synthetic observation and then an
answer. The generator replaces 20% of the 45,000 short workspace rows and
the same number of direct additions. All 5,000 longer dialogues stay intact.
The paired rows are shuffled individually. A run sampling only part of
the corpus can see just one member of a pair.

## Separation checks

The script loads evaluation references only after sampling. Before writing,
it rejects any of these conditions.

- A repeated first message, filename or unordered two-digit arithmetic
  pair across training and validation. The pair split includes shell
  expressions with two two-digit operands, in both operand orders.
- Either old arithmetic pair (4 and 11, 19 and 23) or two two-digit
  operands both ending in 7.
- A reserved filename under `/tmp`. The manifest lists all 30 reserved
  names, including eight for supplementary evaluation.
- Any exact match between the history preceding an assistant message
  and the 371 distinct histories from the 50 Goal 009 offline probes,
  the initial France question and the 160 Goal 010 probes in each of
  development and test.
- A blocked benchmark topic or a word from a nonnumeric single-turn
  evaluation answer in any ordinary message. This check ignores case.

Lexical checks cannot prove semantic separation. Numeric answers can
coincide when the questions differ. The 371 histories exclude supplemental
prompts, which need their own overlap check. This templated corpus measures
data coverage only. Compare model behavior separately on held-out
questions and actual live guest turns.

## Small verification run

```sh
.venv/bin/python scripts/generate_graft_retention.py \
  --out artifacts/goal010/retention-smoke --count 400 --validation-count 80
.venv/bin/python -m pytest -q tests/test_graft_retention.py
```

| Verified on 2026-12-14 | Training | Validation |
|---|---:|---:|
| Seed | 1014 | 1015 |
| Chats | 400 | 80 |
| Distinct ordinary first messages | 300 | 60 |
| Histories checked before assistant replies | 700 | 139 |
| Distinct two-digit arithmetic pairs | 124 | 22 |
| Evaluation matches or exclusions violated | 0 | 0 |

SHA-256 digests for the small run, including the final newline

- `train.jsonl` — `998d60417d8e99e94130b473506df7c3ea143b81938a77adca174e9e9e04e49b`
- `validation.jsonl` — `4b04659bf837cae0f5db96b8d2293a48657a9f1a41460408d9db52c48893dea0`
