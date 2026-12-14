"""Measure serial, paired turns of two source builds using the same trained Linux graft.

Start one CPU process per source tree. Only the active worker receives a
request. The scorer sees the expected commands, the workers see user prompts.
"""

# Keep the controller independent of PyTorch and both neural_vm installations.
import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from statistics import median
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = "2d690a9dac50e9c70398d4ab53655976ef0759c5"
REFERENCE_SHA = "361ff76569d0f224c6ae9f9f99725f1fe7ce3b82b63a92936263dea708e0ac1a"
BUILDS = ("reference", "candidate")
WORK = {"write": ("turn_s", 11), "read": ("turn_s", 20), "arithmetic": ("guest_s", 22)}
PRELUDE = "What is the capital of France?"


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source_digest(src):
    files = sorted(p for p in (src / "neural_vm").rglob("*") if p.suffix in {".py", ".h", ".cpp"})
    files.append(src.parent / "scripts/chat_graft.py")
    hashes = [(str(p.relative_to(src.parent)), digest(p)) for p in files]
    return hashlib.sha256(encode(hashes)).hexdigest()


def state_digest(driver):
    """Hash the driver's logical payload independent of PyTorch archive metadata."""
    import torch

    def component(x):
        if isinstance(x, torch.Tensor):
            data = x.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            return ("tensor", str(x.dtype), tuple(x.shape), hashlib.sha256(data).hexdigest())
        if isinstance(x, dict):
            return ("dict", [(k, component(x[k])) for k in sorted(x, key=encode)])
        if isinstance(x, (list, tuple)):
            return (type(x).__name__, [component(v) for v in x])
        if isinstance(x, bytes):
            return ("bytes", x.hex())
        return x

    payload = (driver.summary(), driver.pending_input, driver.runtime.payload())
    return hashlib.sha256(encode(component(payload))).hexdigest()


def boundary_hash(events, calls, path):
    """Serialize observations only after turn timing ends."""
    if len(events) != calls:
        raise RuntimeError(f"captured {len(events)} boundaries for {calls} imports")
    with path.open("xb") as f:
        for step, request, reply, stdout in events:
            f.write(
                encode(
                    {
                        "step": step,
                        "request": asdict(request),
                        "action": reply.action,
                        "detail": reply.detail,
                        "result": asdict(reply.result) if reply.result is not None else None,
                        "writes": [(offset, data.hex()) for offset, data in reply.writes],
                        "stdout": stdout.hex(),
                    }
                )
                + b"\n"
            )
    return digest(path)


def run_turn(model, *, prompt, start, save, prelude=None):
    """Execute one user request, with no reference commands or expected answers."""
    begin = time.perf_counter()
    session = model.open(start)
    restore_s = time.perf_counter() - begin
    if session.chat:
        raise RuntimeError("expected an empty transcript on restore")
    driver = session.workspace._driver
    initial = state_digest(driver)
    prelude_s = 0.0
    if prelude:
        prior = model.turn(session, prelude)
        if prior.calls or prior.answer != "Paris":
            raise RuntimeError("arithmetic prelude differed from Goal 009")
        prelude_s = prior.seconds

    events, decoder = [], []
    prior_count = len(session.chat)
    original_run = driver.run
    original_generate = model.language.generate

    def capture(stage, state, request, reply):
        if stage == "after_host":
            events.append(
                (state.guest_transitions, request, reply, bytes(state.runtime.host.stdout))
            )

    def observed(*args, **kwargs):
        return original_run(*args, observer=capture, **kwargs)

    def decode(*args, **kwargs):
        start = time.perf_counter()
        text = original_generate(*args, **kwargs)
        decoder.append((text, time.perf_counter() - start))
        return text

    with patch.object(driver, "run", observed), patch.object(model.language, "generate", decode):
        begin = time.perf_counter()
        turn = model.turn(session, prompt)
        turn_s = time.perf_counter() - begin
    predicted = [text for role, text in session.chat[prior_count:] if role == "assistant"]
    if not decoder or [text for text, _ in decoder] != predicted:
        raise RuntimeError("decoder generations differ from the transcript")
    calls = []
    for item in turn.calls:
        result = item.result
        calls.append(
            dict(
                command=item.command,
                text=result.text,
                status=result.status,
                steps=result.steps,
                host_calls=result.host_calls,
                stdout_hex=result.stdout.hex(),
            )
        )
    host_calls = sum(item["host_calls"] for item in calls)
    save = Path(save)
    exact = dict(
        initial=initial,
        answer=turn.answer,
        transcript=session.chat,
        calls=calls,
        boundaries=boundary_hash(events, host_calls, save.with_suffix(".jsonl")),
        final=state_digest(driver),
    )
    begin = time.perf_counter()
    session.workspace.save(save)
    save_s = time.perf_counter() - begin
    guest_s = sum(c.result.seconds for c in turn.calls)
    return dict(
        exact=exact,
        turn_s=turn_s,
        guest_s=guest_s,
        decoder_s=sum(t for _, t in decoder),
        generation_s=[t for _, t in decoder],
        prelude_s=prelude_s,
        restore_s=restore_s,
        save_s=save_s,
        snapshot_sha256=digest(save),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def serve(src, bundle, ready):
    # This process has its own import cache, native library and model.
    import torch

    from neural_vm.graft import GraftedLinux

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    model = GraftedLinux.load(bundle, ready, device="cpu")
    load_s = time.perf_counter() - start
    for name, module in sys.modules.copy().items():
        if name == "neural_vm" or name.startswith("neural_vm."):
            if not Path(module.__file__).resolve().is_relative_to(src):
                raise RuntimeError(f"wrong {name} source in worker")
    print(
        json.dumps(
            dict(
                load_s=load_s,
                torch=str(torch.__version__),
                dtype=str(model.language.embedding.dtype),
                threads=torch.get_num_threads(),
                kernel=model.check_vm(),
                base=model.language.base_digest(),
                adapter=adapter_digest(model),
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        job = json.loads(line)
        if "restore" in job:
            session = model.open(job["restore"])
            result = state_digest(session.workspace._driver)
            del session
        elif "verify" in job:
            result = [model.check_vm(), model.language.base_digest(), adapter_digest(model)]
        else:
            with patch.object(subprocess, "Popen", blocked), patch.object(os, "system", blocked):
                result = run_turn(model, **job)
        print(json.dumps(result, allow_nan=False), flush=True)


def blocked(*args, **kwargs):
    raise RuntimeError("external process attempted during inference")


def adapter_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.language.adapter().items()):
        h.update(encode([name, str(tensor.dtype), list(tensor.shape)]))
        h.update(tensor.contiguous().numpy())
    return h.hexdigest()


def environment(src):
    # The optional tokenizer and safetensors readers may be on PYTHONPATH.
    paths = [str(src), *os.getenv("PYTHONPATH", "").split(os.pathsep)]
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, paths)),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


@contextmanager
def worker(src, args):
    command = [sys.executable, "-BP", __file__, "--worker", src, args.bundle, args.ready]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=environment(src), text=True
    ) as process:

        def receive():
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"worker {src} stopped with code {process.wait()}")
            return json.loads(line)

        def ask(**job):
            print(json.dumps(job), file=process.stdin, flush=True)
            return receive()

        try:
            yield receive(), ask
        except BaseException:
            process.terminate()
            raise
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"worker {src} failed")


def case(kind, index):
    # The first two values also have raw console evidence in Goal 009.
    values = (63685, 67696, 31849, 57412, 91730)
    value = str(values[index] if index < len(values) else 10000 + index % 90000)
    if kind == "write":
        return f"Save {value} in /tmp/orbit", f"echo {value} > /tmp/orbit", "", "Saved."
    if kind == "read":
        return "Tell me the contents of /tmp/orbit", "cat /tmp/orbit", value, value
    if kind == "arithmetic":
        return "Use the shell to add 19 and 23.", "expr 19 + 23", "42", "42"
    raise ValueError(f"unknown workload {kind}")


def verify(rows, expected):
    a, b = [rows[name]["exact"] for name in BUILDS]
    if a != b:
        fields = [k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k)]
        raise RuntimeError(f"source builds disagree on {fields}")
    command, observation, answer = expected
    if a["answer"] != answer or len(a["calls"]) != 1:
        raise RuntimeError("unexpected answer or call count")
    call = a["calls"][0]
    if (
        call["command"] != command
        or call["text"] != observation
        or call["status"] != "console"
        or not call["stdout_hex"]
        or call["host_calls"] <= 0
        or call["steps"] <= 0
    ):
        raise RuntimeError(f"unexpected guest call {call}")


def stats(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def summarize(pairs):
    summary = {}
    for kind, (metric, target) in WORK.items():
        subset = [p for p in pairs if p["kind"] == kind]
        results = {}
        for key in ["turn_s", "guest_s", "decoder_s", "restore_s", "save_s"]:
            a, b = [[p[build][key] for p in subset] for build in BUILDS]
            results[key] = {
                "reference": stats(a),
                "candidate": stats(b),
                "paired_speedup": stats([x / y for x, y in zip(a, b, strict=True)]),
            }
        summary[kind] = dict(
            pairs=len(subset),
            metric=metric,
            target_s=target,
            target_met=results[metric]["candidate"]["median"] <= target,
            measurements=results,
        )
    return summary


def paired(ask, out, pairs, report, persist):
    """Alternate the leading build for every pair, including across rounds."""
    starts = {}
    clean = None
    for i in range(pairs):
        for kind in WORK:
            prompt, *expected = case(kind, i)
            order = BUILDS[::-1] if len(report["pairs"]) % 2 else BUILDS
            row = dict(index=i, kind=kind, prompt=prompt, order=order)
            report["pairs"].append(row)
            for name in order:
                print(f"Pair {i + 1}/{pairs} {kind} {name}", flush=True)
                write = out / f"{i}-write-{name}.pt"
                row[name] = ask[name](
                    prompt=prompt,
                    prelude=PRELUDE if kind == "arithmetic" else None,
                    start=str(write) if kind == "read" else None,
                    save=str(out / f"{i}-{kind}-{name}.pt"),
                )
                persist()
                start = row[name]["exact"]["initial"]
                if clean is None:
                    clean = start
                if kind == "read":
                    if start != starts[name]:
                        raise RuntimeError(f"{name} restored a different write state")
                elif start != clean:
                    raise RuntimeError(f"{name} clean prompt state changed")
                elif kind == "write":
                    starts[name] = row[name]["exact"]["final"]
            verify(row, expected)
            row["speedup"] = {
                key: row["reference"][key] / row["candidate"][key] for key in ("turn_s", "guest_s")
            }
            print(f"{kind} seconds", *(round(row[b]["turn_s"], 3) for b in BUILDS), flush=True)
    report["summary"] = summarize(report["pairs"])


def fresh_cli(args, src, save):
    cmd = [
        sys.executable,
        "-BP",
        src.parent / "scripts/chat_graft.py",
        "--bundle",
        args.bundle,
        "--ready",
        args.ready,
        "--session",
        save,
        "--ask",
        "Save 12345 in /tmp/orbit",
    ]
    started = time.perf_counter()
    p = subprocess.run(cmd, text=True, capture_output=True, env=environment(src), check=True)
    wall = time.perf_counter() - started
    if p.stdout.strip() != "Saved." or "Linux $ echo 12345 > /tmp/orbit\n" not in p.stderr:
        raise RuntimeError(f"unexpected CLI output {p.stdout!r} {p.stderr!r}")
    return dict(wall_s=wall, stdout=p.stdout, snapshot_sha256=digest(save))


def run(args, report, persist):
    sources = {"reference": args.reference.resolve(), "candidate": args.candidate.resolve()}
    if sources["reference"] == sources["candidate"]:
        raise ValueError("use separate builds")
    hashes = {name: source_digest(src) for name, src in sources.items()}
    if hashes["reference"] != REFERENCE_SHA:
        raise ValueError(f"reference tree differs from {REFERENCE}")
    record = json.loads((ROOT / "examples/graft/goal-009.json").read_text())["live"]
    inputs = dict(bundle_sha256=digest(args.bundle), ready_sha256=digest(args.ready))
    pinned = all(record[k] == v for k, v in inputs.items())
    if not pinned and not args.allow_rebuilt_inputs:
        raise ValueError("bundle or ready SHA-256 differs from Goal 009")
    report.update(
        reference_commit=REFERENCE,
        source_sha256=hashes,
        benchmark_sha256=digest(Path(__file__)),
        **inputs,
        pinned_inputs=pinned,
        python=sys.version,
        platform=platform.platform(),
        affinity=sorted(os.sched_getaffinity(0)),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        fresh_cli={},
        workers={},
        warmup={},
        pairs=[],
    )
    persist()
    with ExitStack() as stack:
        ask = {}
        for name, src in sources.items():
            save = args.out / f"cli-{name}.pt"
            report["fresh_cli"][name] = fresh_cli(args, src, save)
            meta, ask[name] = stack.enter_context(worker(src, args))
            report["workers"][name] = meta
            report["warmup"][name] = ask[name](
                prompt="Save 12345 in /tmp/orbit",
                start=None,
                save=str(args.out / f"warm-{name}.pt"),
            )
            persist()
        verify(report["warmup"], ("echo 12345 > /tmp/orbit", "", "Saved."))
        for name, other in zip(BUILDS, BUILDS[::-1], strict=True):
            for prefix in ("warm", "cli"):
                state = ask[name](restore=str(args.out / f"{prefix}-{other}.pt"))
                if state != report["warmup"][name]["exact"]["final"]:
                    raise RuntimeError(f"{name} failed to restore {prefix}-{other}")
        report["cross_restore"] = True
        keys = ("torch", "dtype", "threads", "kernel", "base", "adapter")
        a, b = [[report["workers"][name][k] for k in keys] for name in BUILDS]
        if a != b:
            raise RuntimeError("inconsistent model or runtime")
        paired(ask, args.out, args.pairs, report, persist)
        for name in BUILDS:
            if ask[name](verify=True) != a[-3:]:
                raise RuntimeError(f"{name} model changed during inference")
    if hashes != {name: source_digest(src) for name, src in sources.items()}:
        raise RuntimeError("source changed during measurement")
    if inputs != dict(bundle_sha256=digest(args.bundle), ready_sha256=digest(args.ready)):
        raise RuntimeError("model or starting workspace changed during measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/goal010/paired"))
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--reference", type=Path, default=Path("artifacts/goal010/reference/src"))
    parser.add_argument("--candidate", type=Path, default=ROOT / "src")
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/graft/linux-135m.nvm"))
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--cpu", type=int, help="optionally pin all workers to one logical CPU")
    parser.add_argument("--allow-rebuilt-inputs", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    if args.cpu is not None:
        if args.cpu not in os.sched_getaffinity(0):
            parser.error("unavailable CPU")
        os.sched_setaffinity(0, {args.cpu})
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"complete": False}

    def persist():
        scratch = args.out / "report.tmp"
        scratch.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        scratch.replace(args.out / "report.json")

    try:
        run(args, report, persist)
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    else:
        report["complete"] = True
        print(json.dumps(report["summary"], indent=2))
    finally:
        persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        serve(*map(Path, sys.argv[2:]))
    else:
        main()
