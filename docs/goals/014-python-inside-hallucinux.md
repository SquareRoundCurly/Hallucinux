# Goal 014 — Python inside Hallucinux

**Experiment complete · 2026-12-14 · opt-in CPU bundle**

Can Qwen write a small Python program, run it inside its own Linux guest and
use the result to answer a question?

Yes, on a small challenge set. The [trained model](../../models/goal-014/README.md)
answered 12/12 live CPU questions. The previous adapter answered 5/12
with the same Python-enabled computer. Both interpreter names and a saved
script worked in the frozen guest. The [results](../experiments/014-results.md)
include a CUDA discrepancy and two regressions on corrections. See the
[recipe](../experiments/014-recipe.md) and
[recorded evidence](../../examples/graft/goal-014.json).

## Build the computer

- Cross-compile a pinned MicroPython release for ARM64 Linux. Put the static
  executable and license notices in the built-in initramfs. Make
  `/bin/python` a relative symlink to `/bin/micropython` so both names also
  work outside an interactive shell.
- Keep the 16 MiB guest. Pin the new Wasm, compile the complete module to
  frozen weights and boot a fresh model-bound shell. Preserve Goal 013 and
  its sessions. Keep the conventional boot separate as a build check.
- Verify both names, an inclusive sum of squares and a saved script across
  snapshot restore on the frozen VM. Record command latency and transitions.

## Teach the model

Use the same Qwen2.5-0.5B-Instruct base. Train the workspace adapter and
learned gate on Python examples mixed with earlier work. Keep ordinary chat,
the internal call loop and optional tracing. All programs and file operations
must run in the guest. The host can transport console bytes and bound work.
No prompt rules, host evaluator or interpreter fallback may supply an answer.

## Measure it

- Separate forced checks, greedy predictions with supplied history and
  autonomous runs. Hold out prompts, numeric inputs and guest file paths.
- Compare to the previous adapter with access to the same new guest. Include
  tasks with no interpreter specified and paired identical questions with
  different file contents. Count setup separately and check the actual
  commands, console output and final answers.
- Recheck earlier skills and chat. Report failures, speed and language
  limitations. Preserve the selected weights and a reproducible local recipe.
