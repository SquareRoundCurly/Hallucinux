# Goal 014 · Qwen with Python inside Linux

The [selected adapter](selected/adapter.pt) contains the learned router and
workspace LoRA. [The manifest](selected/bundle.json) ties them to
Qwen2.5-0.5B-Instruct and a new frozen Linux kernel. The guest has
`/bin/micropython` and a relative symlink from `/bin/python`.

## Try it on the experiment laptop

Start in the repository root. This uses the CPU build of PyTorch and the
restored bundle. Omit `--trace` to see only the final answer.

```sh
export PYTHONPATH=src:artifacts/goal014/deps OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python scripts/chat_graft.py --device cpu --trace \
  --bundle artifacts/goal014/restored/selected/linux-0.5b.nvm \
  --session artifacts/goal014/playground.pt
```

Try these one at a time in a fresh chat. The first leaves the choice of
interpreter up to Qwen.

```text
What is the sum of the squares of all integers from 1 to 100?
Use MicroPython to sum the squares of the integers from 1 to 137.
Use Python to calculate (547 + 398) * 7.
```

The expected answers are `338350`, `866525` and `6615`. For a test with
hidden data, try these messages in order.

```text
Save 317 in /tmp/cedar
/clear
Use Python to read /tmp/cedar and square the number.
```

The answer is `100489`. The chat forgets the first turn when you use
`/clear`. The file survives. Type `/quit` to exit. Only use disposable data.
The model can make mistakes and overwrite guest files. Sessions are bound
to a kernel, so use a separate path from earlier experiments.

One command can take tens of seconds. The command limit defaults to
100 million transitions for this guest and 30 million for earlier guests.
`--max-steps` sets it explicitly. Qwen has up to 16 calls per turn.
Long commands, loops and large programs can exceed these limits or
the guest's memory. This build uses MicroPython with a 128 KiB default
heap and a small set of modules. Assume no third-party packages.

## Run a program directly

To try the alias without Qwen, send a command to a fresh copy of the
neural shell. This printed `2432902008176640000` for 20 factorial.

```sh
export PYTHONPATH=src
root=artifacts/goal014
.venv/bin/python scripts/run_neural_unkernel.py "$root/full-model/compact.pt" \
  --device fused --resume "$root/driver/ready.pt" --max-steps 100000000 \
  --chunk-size 5000000 --stop-on-suffix 'neural-linux# ' \
  --command "python -c 'import math; print(math.factorial(20))'" 2> "$root/direct.log"
```

## Restore from a checkout

Follow [the build and restore instructions](../../docs/experiments/014-recipe.md).
The full bundle and boot snapshot stay under `artifacts/`. The restored
bundle is 1,220,917,977 bytes with SHA-256
`c7462b6b50887b83a1c38d39325d9b9b60a6345dc44db7490ace6493829611fe`.

See the [results and limitations](../../docs/experiments/014-results.md)
for the comparison with the previous model on the same guest.
