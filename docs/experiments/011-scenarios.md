# Goal 011 long workspace dialogues

Can the decoder keep two files straight after a copy, handle an unrelated
question, and use the contents it actually reads? The
[scoring keys](../../src/neural_vm/graft_scenarios.py) describe ten workflows
in each split. Each split has **85 user turns, 84 expected Linux invocations,
169 assistant messages and 22 separate verification calls**. The
[goal](../goals/011-reliable-conversational-workspace.md) requires at least
nine of the ten live workflows to pass, with zero wrong-file changes and
zero false confirmations.

| Index | Turns | What the workflow tests | Independent checks |
|---|---:|---|---:|
| 0–3 | 8 each | Save two numbers, interrupt with a ticket, copy in either direction, edit either the source or the destination, add in Linux, read both files | 2 each |
| 4 | 8 | Make a named list, answer a ticket, append, read the list, copy and rename its backup, read both files | 3 |
| 5 | 8 | See an absent file, create a named list, append, copy, interrupt, append only to the copy and compare | 2 |
| 6 | 9 | Rename a backup, check that its old name disappeared, read the new name and original | 3 |
| 7 | 10 | Make a backup, delete the original, confirm absence, recover and read it | 2 |
| 8 | 9 | Create a directory, write and list a nested file, rename, check absence and overwrite | 3 |
| 9 | 9 | Delete a numeric file, recover only when missing and preserve the recovered value on a second conditional request | 1 |

Every workflow starts with empty chat and an independent guest in live
mode. It includes a ticket extraction question that should receive a
direct reply. The development split's workflow 4 asks for a shopping list
with milk, bread and eggs and a later addition of butter. Its required
readback has two lines.

```text
milk bread eggs
butter
```

The historical `dev` and `test` splits share operation patterns and use
distinct path names and list contents. Keep their results as historical
evidence after opening the test split. Freeze a candidate before opening
the additional `transfer` split. The same split and seed give paired inputs
for every model. Standard wording such as “Save” is shared with training.
Two numerical workflows
end with a separate “Double-check” phrasing. These are bounded tests of
composition, references and transfer to new inputs. They cannot establish
general shell competence. Pass `--training path/to/train.jsonl` to check a
specific corpus for reserved path components across all splits and complete
assistant-prefix overlaps in the selected split.

## Frozen transfer protocol

The additional split keeps the turn counts, command counts, verification
counts, scoring rules and timing boundaries above. It uses fresh path
components, list titles, list items, ticket numbers and arithmetic values.
Two workflows require nested renames in different directories. A directory
creation replaces one intermediate list read. The new path components are
6–10 characters long and both operands have five digits. Compare model
variants on the same split and device. The extra path depth and longer
operands can affect both accuracy and latency.

The [regression tests](../../tests/test_graft_scenarios.py) pin the complete
input and scoring key digests for seed 11011.

| Split | SHA-256 |
|---|---|
| Historical dev | `88163134ffba4a2e26be5467d62b4214f9529cbd0ac956c73cd1441b26f99f97` |
| Historical test | `7f012ecc824233de17b871e916d7ed30d7c3fb4afa8c053abd9970bc5141f381` |
| Transfer | `2f43dce9606012cf74ef6497cf22a96991e522cf03a8de89695126ffae761a50` |

The [transfer checks](../../tests/test_graft_transfer.py) compare the
reserved words and numbers against historical keys, 1,020 earlier control
inputs from the [audit](../../scripts/audit_graft_training.py), the earlier
training curriculum and the vocabularies of the workflow generators. A separate
local scan of 61 Goal 010 and 011 training, validation, anchor and guest
call files found no matching whole words or numeric values in 3,105,923
rows, including both `tool4` files. Counts include repeated rows across
corpora. The scan covers the available artifacts at freeze time. It
cannot establish what the base decoder encountered during pretraining.

To repeat the full local corpus scan, run from a checkout with the
original training artifacts available.

```sh
NEURAL_VM_AUDIT_TRANSFER=1 .venv/bin/pytest -qs tests/test_graft_transfer.py
```

## Three different measurements

Run the [evaluator](../../scripts/evaluate_graft_scenarios.py) from the
repository root with the [Goal 009 environment](009-base-model.md).
These examples use existing controls. Use development to select a candidate
before evaluating a new test split. Supply a separate output file per run.

```sh
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python=artifacts/unkernel/cuda-env/bin/python
eval_script=scripts/evaluate_graft_scenarios.py
out=artifacts/goal011/scenario-controls
bundle=artifacts/goal010/selected/linux-135m.nvm

"$python" "$eval_script" --split dev --device cuda \
  --adapter artifacts/graft/adapter.pt --output "$out/teacher-009.json"

"$python" "$eval_script" --split dev --device cuda --greedy \
  --bundle "$bundle" --output "$out/greedy-010.json"

"$python" "$eval_script" --split dev --device cpu --live \
  --bundle "$bundle" --start 4 --count 1 --output "$out/shopping-010.json"
```

1. **Teacher forcing** scores the next-token argmax on assistant payloads
   and their end tokens. It uses one causal forward pass per complete
   synthetic dialogue. A message passes only if every target token matches.
   This fast screen applies to a single adapter or the base decoder.
2. **Greedy offline** generates one complete message per synthetic reference
   prefix, including after earlier mistakes. The next prefix always contains
   the reference messages and tool observations. Use `--greedy` for routed
   models, whose expert and visible context can vary per generation. Both
   offline modes accept `--adapter` or `--bundle` and support `--base-only`.
   They execute zero guest commands.
3. **Live** supplies only the next user prompt to `GraftedLinux.turn`. The
   model emits its own commands and receives real neural guest bytes. A
   first mistake stays in the conversation. A generation or transport error
   stops that dialogue, marks dependent turns as skipped failures and
   preserves any completed calls. The following workflow starts fresh.
   The default limit is two calls per turn. Set `--max-calls 3` for a separate
   run with extra headroom. Extra commands still fail the strict check.

For a full run omit `--start` and `--count`. To split work, use zero-based
non-overlapping ranges on the same split, seed, device, model, call limit
and starting snapshot. The default seed is 11011. The device option applies
to the language model. The Linux runner stays on the CPU in FP64.
Select `--split transfer` explicitly for the post-freeze assessment. Use
distinct output paths for each model, device, split and mode. The default
split remains `dev`.

## Reading the evidence

Each turn must match the requested command sequence, command arguments,
tool text and final answer literally. Each live tool call must have positive
guest steps and imports, console status and a matching raw terminal frame.
The check accepts the optional cursor query at the beginning, followed by
the echoed command, CRLF-delimited output and the exact prompt. Reports
keep the raw bytes in hex. Numeric copy requires reading the source and
writing its observed number. Explicit text copy uses `cp`. Successful
changes require `Saved.`. A missing read must observe the path-specific
BusyBox error and answer `Missing.`.

After the autonomous turns, the evaluator saves the final workspace once.
For **each** check it opens a new copy with an empty chat, forces a read or
directory listing and verifies the returned bytes. These calls never
supply observations to the dialogue. Their results appear under `blind`.
A discarded workspace fails all remaining checks. The snapshot digest
must stay unchanged. `autonomous_passed` covers the model dialogue alone.
`passed` requires both the dialogue and all final checks.

Post-run diagnostics flag recognized write commands that target an
unexpected file and return a clean empty console response. Each call
also records `wrong_file_target`, including failed attempts. Unknown shell
syntax goes into `unclassified_commands` and requires review. The strict
turn score rejects any unexpected command. A `Saved.` reply without the
required successful calls counts as a false confirmation. The report
also flags common affirmative words such as “done” and “copied” on
unexpected answers without supporting actions. These diagnostics cover
the declared command and answer vocabulary. They cannot prove the absence
of arbitrary side effects elsewhere in the guest. The raw responses and
the separate verification calls are the evidence for reviewing failures.
Greedy offline diagnostics count predicted commands only.

`config` binds each run to the model, input hashes, case digest, device and
shard. Individual rows include elapsed time, process peak RSS and CUDA
allocation when used. Routed runs record each expert choice and context
window. The summary counts completed workflows, including failed ones.
Live `turn_seconds` covers the dialogue turns and `guest_seconds` covers
their guest calls. Both exclude the forced checks and snapshot restores.
The process exits successfully after writing a complete report even
when predictions fail. Inspect the scores and `complete` separately.

The JSON file is replaced atomically at workflow boundaries and after
each live turn and verification. To resume, repeat the same command with
`--resume`. Completed workflows stay in place, including failures.
The interrupted workflow's partial record moves to `interrupted` and that
workflow restarts from a clean guest. The evaluator refuses mismatched
inputs or an existing report without `--resume`.

## Combine live reports

The [merger](../../scripts/merge_graft_scenarios.py) accepts two or more
completed live reports that together cover workflows 0 through 9 exactly
once. For example, five runs with `--count 2` and starting indices 0, 2,
4, 6 and 8 can be combined in any order. Keep the output path unused.
The merger infers the split by default. Pass `--split transfer` to refuse
historical shards when combining the new runs.

```sh
PYTHONPATH=src .venv/bin/python scripts/merge_graft_scenarios.py \
  --output "$out/combined.json" \
  "$out/model-live-0.json" "$out/model-live-2.json" \
  "$out/model-live-4.json" "$out/model-live-6.json" "$out/model-live-8.json"
```

Every input must record the pinned Linux identity in both `vm_before`
and `vm_after`, unchanged base weights and the same configuration, including
bundle, adapter and prompt snapshot hashes. Only the range and its case
digest may differ. The merger regenerates the scoring keys, checks the
stored console framing, command and chat history, recalculates scores
and rejects stale summaries. It preserves failed workflows, skipped
dependents and interrupted attempts. A complete merged report can still
contain failed scores.

The output includes each source report's SHA-256 and range under `shards`.
The combined `load_seconds` is the sum of those process loads. It is
unsuitable as an elapsed wall-clock measurement for parallel runs. This
offline consistency check loads neither the bundle nor the snapshots.
It checks the recorded artifact hashes for agreement. Verifying the
underlying model and guest remained the job of the original live runs.

The [fixture suite](../../tests/test_graft_scenarios.py) checks score
alignment, forged output rejection, hidden changes, stale copies,
aborted turns and resumption without loading a model or running Linux.
The [merger tests](../../tests/test_merge_graft_scenarios.py) cover gaps,
overlaps, mismatched identities and preserved failures.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/pytest -q \
  tests/test_graft_scenarios.py tests/test_merge_graft_scenarios.py \
  tests/test_graft_transfer.py
```
