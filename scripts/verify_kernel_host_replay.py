"""Verify recorded host boundaries using the exact reference or restored neural weights."""

import argparse
import json
import sys
from pathlib import Path

from neural_vm.kernel_host_replay import (
    ReplayMismatch,
    compile_replay_model,
    replay_neural,
    replay_reference,
)
from neural_vm.kernel_ir import Limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        help="execute this restored checkpoint; the positional kernel path is not opened",
    )
    parser.add_argument(
        "--compile-model",
        type=Path,
        help="compile the pinned whole module into this checkpoint, then run source-free",
    )
    parser.add_argument("--snapshot", type=Path, help="save the final raw neural session")
    parser.add_argument("--resume-snapshot", type=Path, help="restore a suspended neural session")
    parser.add_argument(
        "--resume-report", type=Path, help="verify its paired host cursor and counts"
    )
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda", "fused"), default="cpu")
    parser.add_argument(
        "--compile-inference",
        action="store_true",
        help="compile the frozen tensor graph with fullgraph Inductor; fail on unsupported capture",
    )
    parser.add_argument(
        "--threads", type=int, default=1, help="PyTorch CPU threads for neural execution"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--max-steps",
        type=int,
        help="additional guest transitions, default 2M reference/100 neural",
    )
    parser.add_argument("--call-depth", type=int, default=128)
    parser.add_argument("--operand-values", type=int, default=512)
    parser.add_argument("--locals-per-frame", type=int, default=128)
    args = parser.parse_args()
    if args.model is not None and args.compile_model is not None:
        parser.error("--model and --compile-model are mutually exclusive")
    if args.resume_snapshot is not None or args.resume_report is not None:
        if None in (args.resume_snapshot, args.resume_report, args.model):
            parser.error("resume requires --resume-report, --resume-snapshot and --model")
    if args.device == "fused" and args.compile_inference:
        parser.error("--device fused and --compile-inference are mutually exclusive")
    if (
        args.model is None
        and args.compile_model is None
        and (args.device != "cpu" or args.compile_inference or args.snapshot is not None)
    ):
        parser.error("neural runtime options require --model or --compile-model")
    if args.output is None:
        backend = (
            "neural" if args.model is not None or args.compile_model is not None else "reference"
        )
        args.output = Path("artifacts/unkernel/host-replay") / f"{backend}.json"
    inputs = {args.replay.resolve()}
    if args.model is not None:
        inputs.update((args.model.resolve(), Path(str(args.model) + ".provenance.json").resolve()))
    else:
        inputs.add(args.kernel.resolve())
    inputs.update(
        path.resolve()
        for path in (args.manifest, args.resume_snapshot, args.resume_report)
        if path is not None
    )
    outputs = [args.output.resolve()]
    if args.snapshot is not None:
        outputs.append(args.snapshot.resolve())
    if args.compile_model is not None:
        outputs.extend(
            (
                args.compile_model.resolve(),
                Path(str(args.compile_model) + ".provenance.json").resolve(),
            )
        )
    if len(set(outputs)) != len(outputs) or inputs.intersection(outputs):
        parser.error("report, checkpoint and snapshot outputs must use distinct new paths")
    limits = Limits(args.call_depth, args.operand_values, args.locals_per_frame)

    def progress(event):
        print(json.dumps(event), file=sys.stderr, flush=True)

    try:
        if args.model is not None or args.compile_model is not None:
            import torch

            torch.set_num_threads(args.threads)
        if args.compile_model is not None:
            compile_replay_model(
                args.kernel.read_bytes(),
                json.loads(args.replay.read_text()),
                args.compile_model,
                limits=limits,
                memory_schedule="conditional",
                memory_backend="packed",
                float_schedule="conditional",
                integer_schedule="conditional",
                table_storage="packed",
                circuit_backend="compact",
            )
            args.model = args.compile_model
        if args.model is not None:
            report = replay_neural(
                args.model,
                args.replay,
                snapshot_path=args.snapshot,
                resume_snapshot_path=args.resume_snapshot,
                resume_report_path=args.resume_report,
                max_steps=100 if args.max_steps is None else args.max_steps,
                progress=progress,
                progress_interval=args.progress_interval,
                device=args.device,
                compiled=args.compile_inference,
            )
        else:
            report = replay_reference(
                args.kernel,
                args.replay,
                manifest_path=args.manifest,
                limits=limits,
                max_steps=2_000_000 if args.max_steps is None else args.max_steps,
                progress=progress,
            )
    except ReplayMismatch as error:
        report = error.report or {"status": "failed", "error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in ("status", "counts", "first_console", "error")
                if key in report
            },
            indent=2,
        )
    )
    return (
        0
        if report["status"] == "first_console_verified"
        else 2
        if report["status"] == "step_limit"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
