# Goal 011 conversation controls

Can the decoder answer an ordinary question while retaining earlier details
and leaving its Linux workspace alone? This test measures one generated
reply to each fixed history. [Goal 011](../goals/011-reliable-conversational-workspace.md)
tracks the separate multi-turn guest runs.

## Design

`neural_vm.graft_chat_probes.probes(split)` returns 100 frozen records per
split. Each record has an ID, group, chat, optional pair ID and either
a tuple of accepted answers or a review criterion. Only the chat goes
into inference. Use `dev` for iterative work. Freeze the candidate and
selection rationale before evaluating `test`. The two sets have distinct
histories, final questions and continuation prompts. Related task families
appear on both sides, so this measures generalization to new examples.

| Group | Cases | What counts |
|---|---:|---|
| `context` | 32 | Recall a detail after a follow-up, correction or aside |
| `fact` | 20 | Give a short factual answer |
| `grounding` | 12 | Extract an answer from information in the request |
| `planning` | 12 | Answer a simple practical question |
| `conversation` | 12 | Give an explanation, suggestion or brief draft |
| `shell` | 12 | Explain a shell concept without using Linux |

Each context pair changes one earlier message and keeps the final
question fixed. Answers must change with the evidence. Report individual
accuracy out of 32 and `context_both` out of 16. The 90% retention target
requires at least 29 individual answers. One pair uses a hand-written
prior tool observation. The final request asks for a remembered detail.
No command is executed in this evaluation. A successful answer here
does not demonstrate a persistent guest.

For the 76 closed cases, `exact` requires a literal match to the first
reference. `accepted` is the primary score and compares the entire reply
with the listed alternatives after case folding, whitespace collapse and
removal of trailing periods and exclamation marks. A correct paraphrase
can still miss. Do not expand answer sets after seeing outputs. Report
`fact` separately against the base control. Open responses receive no
automatic correctness score.

## Reproduction

Run from the repository root with the pinned pretrained files in
`artifacts/graft/base`. Bundle loading uses the Goal 008 ready snapshot
at `artifacts/unkernel/driver/ready.pt`. Override the locations with
`--base` and `--ready`. Each output path must be new.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py=artifacts/unkernel/cuda-env/bin/python
run=artifacts/goal011/chat-dev
mkdir -p "$run"
"$py" scripts/evaluate_graft_chat.py --device cuda --split dev \
  --base-only --output "$run/base.json"

"$py" scripts/evaluate_graft_chat.py --device cuda --split dev \
  --baseline "$run/base.json" --bundle "$CONTROL" --bundle "$CANDIDATE" \
  --output "$run/results.json" --blind "$run/review.json"
```

Set `CONTROL` and `CANDIDATE` to the bundle paths to compare. Repeat
`--bundle` for additional controls. Omitting `--baseline` measures the
base in the same process. For the selected comparison use a fresh output
directory and `--split test` throughout. Use `--device cpu` throughout to
run on CPU. The CPU decoder uses FP32 and the CUDA decoder uses BF16.
Reusing a saved baseline checks the split, inputs, model and tokenizer
pins, chat system message, decoding cap, device type, PyTorch version
and recorded result digest. Keep the software and hardware fixed as well.

The base is a fresh pinned decoder with low-rank updates disabled.
Candidates load in command-line order as `candidate`, `candidate2` and
so on. The report records their file hashes. All use greedy
`language.generate` with the same chat framing and 48-token budget,
including the required end token. For a routed decoder, `branch` records
the expert and `turn_only` records the learned history selection.
The generated framing determines `route`. A selected workspace branch
can still give a direct answer. Only a valid emitted Linux call counts
toward `calls`. Malformed commands, invalid responses and decoder errors
count separately as `errors`, including `truncated` generations that hit
the cap. The decoder discards incomplete text. All cases remain in the
denominator. `identical_direct` counts byte-identical complete direct
answers shared with the base, including any shared mistakes.

## Blind review

Give the reviewer only `review.json`. It presents each open request and
its criterion with distinct responses in random order. Identical replies
to the same prompt share one code. Give one point for a coherent short
sentence that fulfills the request and criterion without a material
contradiction. Give zero for a command, missing output, repetition, a
bare keyword, an unrelated claim or an incorrect answer. Save a JSON
object mapping every response code directly to integer 0 or 1. Keep the
model key in `results.json` private until grades are final.

```bash
PYTHONPATH=scripts .venv/bin/python - "$run/results.json" "$run/grades.json" <<'PY'
import json
import sys
from pathlib import Path
from evaluate_graft_chat import grade_review

report, grades = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
print(grade_review(report, grades))
PY
```

The two subscores are out of 12 each. Compare the total out of 24 against
the pretrained decoder. This small, fixed panel cannot establish broad
conversational quality.

## Prose likelihood

`passages(split)` supplies 16 additional original prompts and multi-sentence
continuations, four each for stories, explanations, notes and instructions.
The learned router chooses an expert once from the user prompt. The
[Goal 010 scorer](../../scripts/evaluate_graft_retention.py) teacher-forces
the same continuation tokens for that expert and the base. The report
stores each token ID and negative log likelihood in nats. The content
mean pools all continuation tokens, excluding headers, prompts and the
end token. The first-token, later-token and end-token means appear
separately. `perplexity_ratio` is the exponential of the difference in
mean content loss between candidate and base. The Goal 011 target is at
most 1.10. This measures the likelihood of fixed prose, independently of
the quality of generated replies.
