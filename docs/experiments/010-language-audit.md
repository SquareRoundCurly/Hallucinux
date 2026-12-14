# A separate final test for ordinary language and unfamiliar shell requests

This [supplemental evaluation](../../scripts/evaluate_graft_retention.py) asks
whether a decoder that scores well on short answers still gives useful prose.
It also tests eight new ways of asking for a workspace operation. It runs only
after [candidate selection](../../scripts/select_graft.py). The development
ranking and [original test scores](010-skills.md) stay unchanged.

## Procedure

Freeze the selected adapter and run the test once with a single decoder
device for all three models. Use the same device as the original final
comparison. The example assumes that `trial` points to the winning training
run, `data` to that run's corpus directory and `package` to the selection
directory. Choose fresh paths for reports.

```sh
export PYTHONPATH=src
py=artifacts/unkernel/cuda-env/bin/python
"$py" scripts/evaluate_graft_retention.py --device cpu \
  --adapter "$trial/adapter.pt" --training "$data/train.jsonl" \
  --selection "$package/selection.json" \
  --output "$package/retention.json" --blind "$package/review.json"
```

The `--selection` check binds the adapter and training file digests to the
winning trial. For models with an extra prefix loss, also pass
`--training artifacts/goal010/anchors/anchors.jsonl` to verify its digest.
Additional `--training` files are allowed. The script audits
the supplied JSONL files and the 4,800 synthetic Goal 009 conversations.
A repeated user message, exact assistant prefix, reserved path or complete
reference paragraph in the training data stops evaluation. Familiar concepts,
unseen phrasing of familiar arithmetic and possible pretraining overlap remain.
The SHA-256 of the entire [test set](../../src/neural_vm/graft_language_audit.py)
includes every accepted variant and paragraph.

The script disables the Goal 009 adapter to measure `base`, enables it for
`reference`, and loads the selected adapter for `candidate`. Check
`original_goal009` and `complete` in the report. Each decoder uses the same
system message and the same inputs. There is no guest execution or retraining.

## Eighty test examples

| Category | Count | What the score means |
|---|---:|---|
| Mental arithmetic and short word problems | 16 | Eight direct and eight situational problems with varied operations and answer lengths |
| Multiword facts and reading comprehension | 16 | Eight factual questions and eight questions grounded in a short scene |
| Explanations | 8 | Open responses for anonymous review |
| Unfamiliar workspace phrasing | 24 | Eight initial messages and sixteen possible next messages after tool results |
| Natural continuations | 16 | Four original paragraphs each of stories, explanations, notes and instructions |

The first 64 examples use greedy generation with the standard 48-token
limit. There are no retries. A limit hit records an error and a missing
prediction. Results use the same order as the `cases` array. The automatic
scores count **32 ordinary answers** and **24 workspace messages** separately.

For ordinary questions, `exact` requires the canonical answer. `accepted`
also counts listed complete alternatives, after normalizing case, whitespace
and trailing periods and exclamation marks. For instance, “twenty-four” and
“6 times 4 is twenty-four” count for the multiplication problem. An answer
containing “24” inside a different claim gets no credit. Longer correct
answers outside this fixed list can still be missed. The gap between exact
and accepted counts measures sensitivity to the listed answer formats.

Each workspace prompt calls for a read. Two additional cases use identical
prefixes through the expected read, then change only the supplied observation.
The next step might use the observed number in an addition or copy, preserve
an existing value, create a missing file or report that a source is absent.
One pair contradicts an earlier write with two different current values.
The score requires literal commands or answers. `both_exact` counts pairs in
which the decoder predicted both branches. All observations here are synthetic.
These scores measure choices at a given step. The [live trials](010-skills.md#live-design)
test complete execution.

### Review open explanations before reading the model key

Give the reviewer only `review.json`. It presents each prompt, a concise
criterion and three responses in an independently shuffled order. Record
one decision per response code before opening `retention.json`.

- Award one point for a coherent sentence that answers the question, conveys
  the stated idea in any words and contains no material contradiction.
- Award zero for repetition of the prompt, a bare keyword, an unrelated
  claim, a command, missing output or an incorrect explanation.

Use `review_key` in the main report to total the points out of eight per
model. Retain the decisions and any disputed cases. If no independent review
was performed, report only the automatic counts of completed direct answers,
tool calls and words. Those counts alone cannot establish explanation quality.

### Measure likelihood outside the short-answer format

For each original paragraph the decoder receives a normal user prompt and
assistant header. At the final header position it predicts the first token of
the paragraph. At each subsequent position it predicts the next token given
the true preceding words. The forward pass is causal. Neither the system
message, user prompt, role headers nor the final end token contributes to
`content_nll`. The latter is the **sum of negative natural log probabilities
of all content tokens divided by the total number of content tokens**.
Every model must see the same token IDs. Lower loss gives the reference text
a higher average probability.

The report also gives `first_nll`, `later_nll` and `end_nll` separately. A
rise concentrated at the first token suggests an effect on how the model
starts its answer. A rise throughout a paragraph also affects continuation.
The perplexity ratio is the exponential of the content loss difference from
the base model. A ratio above one means the reference prose became less
likely. The report retains individual token losses for inspection. This
small, fixed writing sample tests adaptation to specific text and provides
limited evidence about broader language ability.

Run the fixture tests without loading the pretrained decoder.

```sh
.venv/bin/python -m pytest -q tests/test_graft_language_audit.py
```

## Secondary check of answer wording

A development response correctly described the chemical symbol for oxygen
in a sentence, which the short-answer matcher rejected. Before opening the
test split we specified an additional anonymous review for **all 16** city
and general-fact questions on the main test. This review leaves selection
and the automatic scores unchanged.

For each question, shuffle the three responses independently. Give the
reviewer the question, target and listed variants, response text and
generation status. Hide the model names and automatic scores. Accept a
direct response that unambiguously conveys the correct fact without a
contradiction, including a complete sentence or equivalent wording. Reject
errors, calls, ambiguous answers, incorrect claims and incomplete fragments
that fail to answer. Record decisions before using the model key. Treat
the result as a check on the fixed wording rules, with the limitations of
a small sample and subjective grading.
