"""Time a fixed host-free neural interval and compare every raw output tensor."""

import argparse
import filecmp
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

NAMES = ("control", "operands", "frames", "locals", "globals", "memory")
OPTIONS = {
    "default": {},
    "no-cache": {"cache": False},
    "no-specialize": {"specialize": False},
    "no-fused-checks": {"fused_checks": False},
    "no-buffers": {"buffers": False},
    "no-prune": {"prune": False},
}
DEFAULTS = ("default", "no-cache", "no-specialize", "no-fused-checks")


def raw(state):
    import torch

    tensors = {}
    for key, tensor in zip(NAMES, state.tensors(), strict=True):
        if tensor.dtype != torch.float64 or tensor.device.type != "cpu":
            raise ValueError(f"expected CPU FP64 tensor for {key}")
        tensors[key] = tensor.contiguous().view(torch.uint8)
    return tensors


def same(actual, expected):
    """Include the sign bit of zero in exact comparisons."""
    import torch

    for key, row in raw(actual).items():
        if not torch.equal(row, expected[key]):
            raise RuntimeError(f"raw {key} mismatch")


def store(state, path):
    """Give the controller both portable digests and raw bytes for comparison."""
    result = {}
    with path.open("xb") as f:
        for name, row in raw(state).items():
            data = row.numpy()
            f.write(memoryview(data))
            result[name] = dict(
                shape=list(getattr(state, name).shape), sha256=hashlib.sha256(data).hexdigest()
            )
    return result


def measure(runner, model, state, steps):
    """Exclude validation, hashing, checkpoint loading and plan construction."""
    start = time.perf_counter_ns()
    run = runner(model, state, steps)
    seconds = (time.perf_counter_ns() - start) * 1e-9
    if (
        run.steps != steps
        or run.status != "step_limit"
        or run.error is not None
        or run.stdout
        or run.return_values
        or run.host_request is not None
    ):
        raise RuntimeError(
            f"need {steps} uninterrupted transitions, got {run.steps} and {run.status}"
        )
    return run.state, seconds


def serve(src):
    import torch

    from neural_vm.kernel_checkpoint import load_kernel_model
    from neural_vm.kernel_driver import KernelDriver
    from neural_vm.kernel_execution import validate_state
    from neural_vm.kernel_fused import FusedRunner

    job = json.loads(sys.stdin.readline())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = load_kernel_model(job["kernel"])
    for name, module in sys.modules.copy().items():
        if name.startswith("neural_vm.") and not Path(module.__file__).resolve().is_relative_to(
            src
        ):
            raise RuntimeError(f"{name} imported from the wrong source")
    runners = {}
    original = None
    with ExitStack() as scopes:
        for label, kwargs in job["variants"].items():
            runner = FusedRunner(model, **kwargs)
            driver = KernelDriver.load(model, job["workspace"], runner=runner)
            session = driver.runtime.tasks
            state = session.state
            if driver.phase != "entry" or state is None or state.control[0, 3].item() != 0:
                raise ValueError("the workspace must contain a running Linux continuation")
            scopes.enter_context(runner.verified_run(session))
            if original is None:
                original = {key: value.clone() for key, value in raw(state).items()}
            else:
                same(state, original)
            runners[label] = (runner, state)
        info = dict(
            model=runner.model_sha256,
            torch=str(torch.__version__),
            start=driver.summary(),
            initial=store(state, Path(job["temp"]) / "initial"),
        )
        print(json.dumps(info), flush=True)
        reference = None
        for line in sys.stdin:
            label = line.strip()
            runner, state = runners[label]
            result, seconds = measure(runner, model, state, job["steps"])
            same(state, original)
            validate_state(model, result)
            if reference is None:
                reference = {key: x.clone() for key, x in raw(result).items()}
            else:
                same(result, reference)
            meta = {"seconds": seconds}
            dest = Path(job["temp"]) / label
            if not dest.exists():
                meta["final"] = store(result, dest)
            del result
            print(json.dumps(meta), flush=True)


@contextmanager
def worker(src, env, job):
    command = [sys.executable, "-BP", __file__, "--worker", src]
    with subprocess.Popen(
        command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as process:

        def ask(request):
            print(request, file=process.stdin, flush=True)
            data = process.stdout.readline()
            if not data:
                raise RuntimeError(f"worker {src} stopped with code {process.wait()}")
            return json.loads(data)

        try:
            yield ask(json.dumps(job)), ask
        except BaseException:
            process.terminate()
            raise
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"worker {src} failed verification")


def compare(meta, ref, path, ref_path):
    if meta != ref:
        fields = [k for k in ref if meta.get(k) != ref[k]]
        raise RuntimeError(f"mismatched {path.name} fields {fields}")
    if not filecmp.cmp(path, ref_path, shallow=False):
        raise RuntimeError(f"{path.name} raw tensor bytes differ from reference")


def trials(callers, repeats, steps):
    times = {key: [] for key in callers}
    labels = list(callers)
    for i in range(repeats):
        order = labels if i % 2 == 0 else reversed(labels)
        for label in order:
            row = callers[label](label)
            times[label].append(row["seconds"])
    return {
        label: {
            "seconds": values,
            "median_seconds": median(values),
            "steps_per_second": steps / median(values),
            "median_paired_speedup": median(
                a / b for a, b in zip(times["reference"], values, strict=True)
            ),
        }
        for label, values in times.items()
    }


def main():
    # The controller uses the same source and environment checks as the live benchmark.
    import benchmark_graft_latency as bench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument(
        "--workspace", type=Path, default=Path("artifacts/unkernel/driver/boot2.pt")
    )
    parser.add_argument("--reference", type=Path, default=Path("artifacts/goal010/reference/src"))
    parser.add_argument("--candidate", type=Path, default=bench.ROOT / "src")
    parser.add_argument("--variants", nargs="+", choices=OPTIONS, default=DEFAULTS)
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1 or len(args.variants) != len(set(args.variants)):
        parser.error("use positive steps and repeats and distinct variants")
    if args.output.exists():
        parser.error("use a new output file")
    sources = {"reference": args.reference.resolve(), "candidate": args.candidate.resolve()}
    hashes = {key: bench.source_digest(src) for key, src in sources.items()}
    if hashes["reference"] != bench.REFERENCE_SHA:
        parser.error(f"reference sources differ from {bench.REFERENCE}")
    kernel = bench.digest(args.kernel)
    if kernel != "3a805c1f7354304d59ac81779cffda3452af760944f7fbcbd03a93e09819a93d":
        parser.error("expected the pinned compact Linux checkpoint")
    report = dict(
        scope="Fixed host-free neural interval with a full warmup per variant",
        reference_commit=bench.REFERENCE,
        source_sha256=hashes,
        kernel_sha256=kernel,
        workspace_sha256=bench.digest(args.workspace),
        benchmark_sha256=bench.digest(Path(__file__)),
        compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        affinity=sorted(os.sched_getaffinity(0)),
        steps=args.steps,
        repeats=args.repeats,
        options={name: OPTIONS[name] for name in args.variants},
        warmup_seconds={},
    )
    with TemporaryDirectory() as temp, ExitStack() as stack:
        calls = {}
        root = Path(temp)
        for build, src in sources.items():
            variants = {"reference": {}} if build == "reference" else report["options"]
            folder = root / build
            folder.mkdir()
            job = dict(
                variants=variants,
                steps=args.steps,
                temp=str(folder),
                kernel=str(args.kernel),
                workspace=str(args.workspace),
            )
            info, ask = stack.enter_context(worker(src, bench.environment(src), job))
            if build == "reference":
                report["input"] = info
            else:
                compare(info, report["input"], folder / "initial", root / "reference" / "initial")
            for label in variants:
                calls[label] = ask
                warmup = ask(label)
                report["warmup_seconds"][label] = warmup["seconds"]
                if label == "reference":
                    report["final"] = warmup["final"]
                else:
                    compare(
                        warmup["final"],
                        report["final"],
                        folder / label,
                        root / "reference" / "reference",
                    )
        report["results"] = trials(calls, args.repeats, args.steps)
    if hashes != {name: bench.source_digest(src) for name, src in sources.items()}:
        raise RuntimeError("source changed during run")
    if kernel != bench.digest(args.kernel) or report["workspace_sha256"] != bench.digest(
        args.workspace
    ):
        raise RuntimeError("model or workspace changed during run")
    report["exact"] = True
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        print(json.dumps(report, indent=2), file=f)
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        serve(Path(sys.argv[2]))
    else:
        main()
