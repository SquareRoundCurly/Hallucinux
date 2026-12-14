# Ordinary language prefixes for Goal 010

The [anchor generator](../../scripts/generate_graft_anchors.py) gives the
adapter a second training objective. While it learns commands from the
[supervised corpus](010-training-data.md), it can also practice matching
the frozen decoder's next-token probabilities in ordinary conversations.
This tests whether the adapter can learn to use Linux while retaining the
base model's response style.

## Generate a separate prefix set

Use the [pinned Goal 009 model and local tokenizer](009-base-model.md)
and choose a fresh directory.

```sh
PYTHONPATH=src artifacts/unkernel/cuda-env/bin/python scripts/generate_graft_anchors.py \
  --out artifacts/goal010/anchors --device cuda --count 12000 \
  --seed 1016 --batch-size 48 --max-tokens 32
```

This command requests 12,000 unique questions and one prefix per question.
The sampler combines 30 hand-written templates with names, hobbies, events,
objects, quotes and tones. Tasks include conversation, advice, rewriting,
comparisons, fictional scenes and planning. Prompt uniqueness ignores
punctuation, whitespace and case. Wording and structures can still recur.
The generator loads only the pretrained language model. It runs no Linux
guest, command or adapter training.

Generation uses the usual system message, disabled adapters, greedy decoding
and right padding. The model selects logits at the last actual input token
of each row. Each row stops at the first END or the token limit. After END,
the remaining positions in that batch row use padding. CUDA uses BF16
weights and CPU uses FP32. Device and batch size can affect greedy choices.
The manifest records both along with the seed, revision, input file hashes,
frozen parameter digest, model settings and the SHA-256 of `anchors.jsonl`.

The script checks normalized user prompts against Goal 009, Goal 010
development and test, and the supplemental suite including the paragraph
prompts. The references only serve as exclusions. Additional checks reject
topic terms, held-out replies, command markers, empty or nonprinting text,
control tokens and any response that changes token IDs after decoding and
re-encoding. Rejected continuations are replaced using fresh prompts.
The manifest records attempted and accepted counts, completion counts and
rejection reasons. The run fails if four attempts per requested row across
the whole run are insufficient. Lexical checks cannot establish complete
semantic separation.

On 2026-12-14 the laptop generated 13,654 continuations to retain 12,000.
Of the retained texts, 1,846 reached END and 10,154 reached the length
limit. Filtering removed 879 for reserved text, 574 for changes after
retokenization, 200 for commands or markers and one for invalid text.
The SHA-256 of `anchors.jsonl` was
`cd67bc07aadc8756706f70690a1c990221a69a1742c71acfe3f924d6ae7e7428`.

## How to use the result

Every line has family `anchor`, a `chat` containing a user prompt and an
assistant continuation, and a boolean `complete`. False means generation
reached the token cap before predicting END. Both kinds of continuation
are unverified and can be wrong or repetitive. Keep them separate from
supervised training labels.

The [trainer](../../scripts/train_graft.py) accepts `--anchors` alongside
`--data`, a positive `--anchor-weight` and an `--anchor-batch` size. It
checks the teacher identity and payload hash, then recomputes the frozen
and adapted next-token distributions at each assistant position. The
auxiliary loss is the forward KL divergence from teacher to student.
For truncated samples, the artificial trailing END is excluded. No sampled
token is used as a hard label in this loss.

With four prefixes per optimizer step and `--anchor-weight 0.25`, the
supervised gradient and one quarter of the mean prefix KL gradient
accumulate before clipping and optimization. Using two backward passes
limits peak memory. This option is separate from `--preserve`, which
computes its KL on ordinary supervised answers in the current training
batch. The two objectives can also be combined.

The following checks use a tiny synthetic decoder to exercise indexing,
early termination, truncation, prompt isolation, replacement and file
identity. They do not measure model quality.

```sh
.venv/bin/python -m pytest -q tests/test_graft_anchors.py
```
