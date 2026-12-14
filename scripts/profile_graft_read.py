"""Screen fused variants on alternating real Linux reads without a decoder."""

import argparse
import cProfile
import gc
import json
import resource
from pathlib import Path

import torch
from benchmark_fused_interval import OPTIONS
from benchmark_graft_latency import digest, source_digest, state_digest

import neural_vm
from neural_vm.graft_workspace import WorkspaceEngine
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint
from neural_vm.kernel_fused import FusedRunner


def rss_kib():
    status = Path("/proc/self/status")
    if status.exists():
        return int(status.read_text().split("VmRSS:")[1].split()[0])


def run(engine, args, output):
    baseline = {}
    source = Path(neural_vm.__file__).resolve().parents[1]
    kernel = model_fingerprint(engine.kernel)
    original = engine._runner
    runners = {
        key: original if key == "default" else FusedRunner(engine.kernel, **OPTIONS[key])
        for key in args.variants
    }

    def emit(**fields):
        print(json.dumps(fields, allow_nan=False), file=output, flush=True)

    inputs = {path.name: digest(path) for path in args.workspace}
    emit(inputs=inputs, kernel=kernel, source=source_digest(source), profile=args.profile)
    try:
        for index in range(args.rounds):
            for path in args.workspace:
                for name in args.variants[:: -1 if index % 2 else 1]:
                    engine._runner = runners[name]
                    workspace = engine.open(path)
                    initial = state_digest(workspace._driver)
                    with cProfile.Profile() as profiler:
                        if not args.profile:
                            profiler.disable()
                        result = engine.execute(workspace, "cat /tmp/orbit")
                    if args.profile:
                        profiler.dump_stats(
                            str(args.output.with_suffix(f".{index}.{path.stem}.{name}.prof"))
                        )
                    state = state_digest(workspace._driver)
                    exact = dict(
                        initial=initial,
                        final=state,
                        steps=result.steps,
                        text=result.text,
                        status=result.status,
                        stdout=result.stdout.hex(),
                        imports=result.host_calls,
                    )
                    del workspace
                    gc.collect()
                    emit(
                        round=index,
                        workspace=path.name,
                        variant=name,
                        seconds=result.seconds,
                        rss_kib=rss_kib(),
                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        exact=exact,
                    )
                    if result.status != "console" or not result.text.isdecimal():
                        raise RuntimeError("expected an orbit workspace with a numeric value")
                    if baseline.setdefault(path, exact) != exact:
                        raise RuntimeError("repeated read produced different state or output")
    finally:
        engine._runner = original
    if len({row["text"] for row in baseline.values()}) != len(args.workspace):
        raise RuntimeError("workspaces must contain distinct values")
    if model_fingerprint(engine.kernel) != kernel or inputs != {
        path.name: digest(path) for path in args.workspace
    }:
        raise RuntimeError("input workspace or model changed")
    emit(complete=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument(
        "--workspace",
        type=Path,
        nargs="+",
        default=[Path(f"artifacts/graft/live/{k}.pt") for k in "AB"],
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--variants", choices=OPTIONS, nargs="+", default=["default"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("choose distinct variants and at least one round")
    if len({p.stem for p in args.workspace}) != len(args.workspace):
        parser.error("choose distinct workspace names")
    torch.set_num_threads(1)
    engine = WorkspaceEngine(load_kernel_model(args.kernel), args.ready)
    with args.output.open("x") as f:
        run(engine, args, f)


if __name__ == "__main__":
    main()
