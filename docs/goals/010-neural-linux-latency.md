# Goal 010 — Halve the wait for embedded Linux commands

**Completed · 2026-12-14 · Within the eight-hour laptop window**

Can we cut the time from a user's question to a verified answer roughly in
half while keeping the trained model, guest commands and Linux state identical?
Use [Goal 009](009-grafted-linux-language-model.md) at commit `2d690a9` as
the reference. Keep the decoder, adapter and guest weights fixed for all
performance comparisons. Use the remaining time for a separate experiment
with newly generated data and independently trained adapters.

## Outcome

The original model met all four performance targets. Five paired warm
trials per workload gave 8.54 s to write, 12.30 s to read a restored file
and 11.01 s for guest arithmetic. The final clean boot took 216.74 s.
The complete shutdown trace, 306 sampled states, all 15 paired turn
results and all seven original live checks passed. The stretch targets
remain open. The repository suite passed 1,567 tests.

We trained 36 independent adapters, froze the development winner and
tested it once on the held-out split. It scored 128/128 on synthetic
workspace messages and 12/12 on short live turns, up from 83/128 and
6/12. It scored 6/9 on the longer live session and 6/7 on the original
checks. Edits after a copy remain unreliable. Factual answers and
explanations are weak. Keep the faster runner and make this adapter
an opt-in experiment. The Goal 009 bundle remains the default.

We used the remaining time to collect 12 more guest sessions and
[derive 96 follow-up conversations](../experiments/010-training-data.md#follow-up-data-collected-after-selection).
They remain separate from fitting and evaluation. In three additional
[live comparisons](../experiments/010-results.md#changing-only-the-chat-in-a-live-workspace)
the selected adapter succeeded with empty chat and failed with history
on the same guest state. This points to a specific next experiment on
choosing the correct target file across turns.

- [Measured results and limitations](../experiments/010-results.md)
- [Machine-readable evidence](../../examples/graft/goal-010.json)
- [Paired measurement protocol](../experiments/010-benchmark.md)
- [Training recipes](../experiments/010-training-data.md)
- [Selection, offline and live controls](../experiments/010-skills.md)

## Training alongside performance work

Prepare synthetic conversations during implementation. Run GPU training and
language evaluation between serial timing windows. Use available time for
additional trials and live tests while preserving the verification budget.
Keep the Goal 009 bundle and all original workspaces intact.

- [x] Generate reproducible training and validation data with ordinary
      reasoning, conversational text, file changes and commands whose
      arguments depend on a previous tool observation.
- [x] Fit candidate language adapters with different training mixtures or
      schedules. Record seeds, costs, artifact identities and frozen weights.
- [x] Select on development data, then evaluate once on held-out tasks
      against the base and Goal 009. Include ordinary questions, errors,
      unexpected workspace contents and multi-step tasks.
- [x] Test the selected adapter against live neural Linux. Report every
      measured regression and keep the original model selectable.

### Selection rule before training

Compare token and conversation weighting at the same seed and row order.
Use additional trials for the proportion of ordinary chats, longer fitting,
and data from forced training calls to the neural guest. Freeze model
selection before the new test split. Rank the development results on the
same device using 50% exact workspace messages, 25% exact pairs of changed
observations and 25% ordinary answer matches. Prefer candidates reaching
at least 95% on workspace messages and 22 of 24 observation pairs with
zero unwanted calls on the ordinary prompts. Break score ties by ordinary
matches, then fewer trainable parameters and the trial name. Keep a
candidate experimental if none meet these criteria. Run the selected model
through the original checks and the new live trials separately. Keep the
original weights available regardless of the result.

### Follow-up trials within the window

The initial timing runs ended early enough to extend data collection and
training. The first 11 development trials motivated these comparisons.
The selection rule above stays fixed. The test split stays closed until
selection.

- Use 48 recorded neural Linux episodes with the short training schedule,
  then collect another 300 episodes with a new seed. Compare to the same
  synthetic tasks. Record authentic calls separately from repeated samples.
- Compare the ordinary-answer regularizer with an additional KL loss on
  [base-model continuations](../experiments/010-language-anchors.md).
  Check whether it helps preserve ordinary responses without weakening
  tool use.
- Repeat the leading training recipes with additional seeds. Test longer
  training, more adapted layers and larger ranks within the GPU budget.
  Keep the original data split guards and include the scores of every
  completed development trial.
- Train on the longer set of 72 six-turn dialogues. Compare a larger
  fraction of ordinary examples and a larger fraction of extended
  synthetic workspace sessions with the original 200,000-row mixture.
- After selection, run the [supplemental language audit](../experiments/010-language-audit.md)
  and report unfamiliar request handling, open responses and prose losses
  separately from the original test scores.

## What would count as success?

| Workload | Previous observation | Target | Stretch |
|---|---:|---:|---:|
| Save a five-digit value, full turn | 21.9 s | ≤ 11 s | ≤ 3 s |
| Read it from a restored workspace with empty chat, full turn | 38.3–39.1 s | ≤ 20 s | ≤ 5 s |
| Run `expr 19 + 23`, guest execution | 45.3 s | ≤ 22 s | ≤ 5 s |
| Boot from initialization to an input-free prompt, driver time | 673.71 s | ≤ 300 s | ≤ 90 s |

The primary targets are the two **full-turn medians** and every correctness
check below. Score arithmetic and boot separately. Measure full-turn
arithmetic as well, since the original timing covered only the guest.
Report speedups against a fresh paired baseline even if the absolute targets
are missed. The stretch figures are research targets, with no speedup assumed.

In the [first blind read](../experiments/009-grafted-linux.md#autonomous-live-test),
Linux used 36.23 of 38.33 seconds. With the other 2.10 seconds unchanged,
the guest has 17.90 seconds to execute 8,891,228 transitions. That requires
about **497,000 transitions per second**. This gives us a practical threshold
for screening early prototypes. Full-turn timing decides the result.

## Original eight-hour work plan

Times are planned offsets from activation. The first 320 minutes
cover measurement and implementation. Reserve the final 160 minutes for
verification and reporting. Run timed comparisons serially on the laptop.

| Elapsed | Budget | Work and expected output |
|---|---:|---|
| 0h00–0h40 | 40 min | **Build the benchmark.** Freeze a reference build, hash the bundle and starting snapshots, and prepare paired write, read and arithmetic cases. Record one full reference pass, raw observations and state digests. |
| 0h40–1h20 | 40 min | **Find where time goes.** Profile a long uninterrupted interval and an import-heavy read. Separate decoder, graph execution, copying, host servicing and validation. Rank the largest costs and estimate how much of each must disappear to reach the target. |
| 1h20–2h20 | 60 min | **Reuse immutable work.** Prototype retaining reduced graphs and decoded weight rows across native calls. Measure rebuilds, hit rates, memory growth and command times. Test cache eviction, switching sessions and switching models. |
| 2h20–3h50 | 90 min | **Reduce work per transition.** Follow the profile into sparse rows, address selection, routing or memory requests. Test one change at a time on short state comparisons, then measure a full command. Keep a switch for disabling each candidate. |
| 3h50–4h50 | 60 min | **Reduce data movement.** Measure state clones across imports. Try private buffer reuse or SIMD across independent rows if the profile warrants it. Test interruption, aliasing and restore behavior. Compare the best individual change with the combined version. |
| 4h50–5h20 | 30 min | **Challenge the leading design.** Test one alternative from the decision rules below. Select the fastest exact candidate, record rejected designs and freeze the build for evaluation. |
| 5h20–6h00 | 40 min | **Run paired trials.** Measure five baseline and candidate pairs for each of the three warm workloads. Check every answer, command, byte stream and final state. Report medians, ranges, paired speedups and peak memory. |
| 6h00–6h30 | 30 min | **Boot twice.** Run the reference and candidate independently from initialization to the first input-free shell. Check import counts, guest transitions, terminal bytes and complete prompt state. |
| 6h30–7h10 | 40 min | **Verify the full Linux workload.** Run the candidate through scripted boot, seven commands and shutdown. Use the independent offline verifier and the sampled private-state audit. Locate the first divergent boundary if a check fails. |
| 7h10–7h35 | 25 min | **Verify the graft.** Repeat all seven autonomous checks with fresh values, the forced VM identity check, interruption and cross-session tests, and the repository regression suite. |
| 7h35–8h00 | 25 min | **Resolve uncertainty and report.** Repeat noisy or suspect measurements, check the evidence against the saved builds, document the fastest correct configuration, and provide reproduction and rollback instructions. |

## Which optimizations are worth trying?

These are hypotheses from the current implementation. The profile determines
their order. If a cost is small, spend its time on the largest remaining cost.

1. **Keep useful preparation across host calls.** The current
   [native entry point](../../src/neural_vm/fused.cpp) constructs a new
   `Forward` for each call. Its table caches and
   [reduced graphs](../../src/neural_vm/fused_pruning.h) are rebuilt as the
   guest resumes. Count repeated work first. Bind any retained cache to one
   immutable model plan, cap its size and keep guest RAM, answers, activations
   and mutable task state out of it.
2. **Evaluate fewer provably inactive rows.** Measure the transition,
   routing, request and expert networks separately. Try propagating proven
   zero support into secondary graphs or specializing common sparse row
   widths. Preserve the FP64 accumulation order within each row. Fall back
   to the original neural graph whenever the proof does not apply.
3. **Move fewer bytes at imports.** The
   [Python runner](../../src/neural_vm/kernel_fused.py) clones state tensors
   at execution boundaries. Count the bytes and time first. Test private
   scratch storage inside an exclusive run only if caller-owned tensors,
   parked tasks, old snapshots and other sessions remain untouched.
4. **Compare one alternative.** If the profile finds substantial independent
   arithmetic, compare a bounded GPU or SIMD prototype against the fused CPU
   on the same live inputs. Include launch, synchronization and transfer
   costs. [Earlier GPU work](../experiments/008-full-module.md#compiler-experiment-at-pause)
   encountered long compilation times. Cap compilation at ten minutes. If
   serialization dominates, use this slot for another CPU experiment or
   quantify the effect of removing each optimization individually.

## Fair comparison

- Keep the same machine, power mode, thread count, compiler settings, model
  hashes, decoder precision, generation limits, guest step budget and chunk
  size. Record any intentionally changed setting. Warm both builds equally.
  Disable profiling during timed trials and avoid concurrent test jobs.
- Prepare five matched sets of prompts and starting states. Each write
  starts from a clean prompt. Each read starts from a separately restored
  file with an empty transcript. Keep the arithmetic prompt and its preceding
  conversation identical across builds. Alternate which build runs first.
  Never let one timed run supply the other run's mutable workspace.
- Record full wall time from prompt submission to final answer, guest time,
  transitions, imports, decoder time, peak RSS and any GPU allocation. Time
  setup, restore and save separately. Also report one fresh CLI invocation
  including setup and persistence. Preserve every failure and outlier.
- Compare five pairs per warm workload, 30 measured turns in total. Publish
  each pair and the median of the five reference-to-candidate ratios. Report
  both clean boots as single observations. Keep the traced shutdown run
  separate from the input-free boot measurement.

## Correctness gates

- [x] Preserve the Goal 009 bundle and kernel fingerprints. Keep FP64 guest
      execution, tensor integrity checks, guest step limits and the existing
      command protocol. The decoder must still choose and emit the command.
- [x] Match generated commands, raw console bytes, final answers, transition
      counts, host requests and complete resulting workspace state. Compare
      tensor contents and metadata, including private stacks, RAM, globals,
      parked tasks, queued input and device state. Collect heavy diagnostic
      traces in separate untimed runs.
- [x] Exercise cache misses and eviction, overlapping memory operations,
      faults, interrupted calls and alternating sessions. Verify that a
      saved prompt from either build restores correctly in the other.
- [x] Repeat the [306 sampled state checks](../experiments/008-state-audit.md)
      and [Linux verification](../experiments/008-linux-workspace.md).
      The input-free prompt previously took 218,361,428 transitions and 840
      imports. The separate scripted workload exited at 284,026,934
      transitions with 1,544 imports and 3,375 console bytes.
- [x] Pass the [seven autonomous checks](../../scripts/evaluate_graft_live.py)
      and [forced comparison](../../scripts/check_graft_vm.py), including the
      two blind restores and the clean missing-file control. Run all tests
      and report any failures.

No conventional guest execution, cached answers, command substitution,
reduced precision or skipped verification may contribute to a speedup.
In particular, replacing `cat` with `read` changes the workload. Keep any
such comparison separate from the main result.

## Decision at the end of the window

Reject any variant with a state mismatch. Save the smallest failing case and
the first differing field. If time runs short, drop the alternative experiment
first and preserve the verification window. If time remains, repeat the
noisiest pair and stress alternating workspaces for memory growth. Stop at
eight hours and mark unfinished checks explicitly.

The planned deliverables were a repeatable comparison script, tested and
individually switchable optimizations, a small machine-readable results file
under `examples/graft/`, and an experiment report under `docs/experiments/`.
Keep large artifacts local. Recommend a new default only after its correctness
checks pass and paired timings show a repeatable benefit. If the targets are
missed, report the measured shortfall and the next largest cost.
