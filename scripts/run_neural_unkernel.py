"""Run a saved neural Linux model with a persistent, deterministic host workspace."""

import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

from neural_vm.kernel_checkpoint import load_kernel_model
from neural_vm.kernel_driver import KernelDriver, trace_boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "fused"), default="cpu")
    parser.add_argument("--max-steps", type=int, default=10_000, help="additional guest steps")
    parser.add_argument("--chunk-size", type=int, default=10_000, help="guest progress interval")
    parser.add_argument("--threads", type=int, default=1)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--stop-after-console", action="store_true")
    stop.add_argument(
        "--stop-on-suffix",
        help="pause after a write when this run's stdout ends in the given UTF-8 bytes",
    )
    parser.add_argument("--resume", type=Path, help="restore a driver checkpoint before running")
    parser.add_argument("--save", type=Path, help="save a driver checkpoint at the final boundary")
    parser.add_argument("--report", type=Path, help="write the final run summary as JSON")
    parser.add_argument("--trace", type=Path, help="log ABI events and RAM hashes as JSON lines")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--stdin-file", type=Path, help="enqueue these exact console input bytes")
    source.add_argument("--command", action="append", help="enqueue one UTF-8 line, repeatable")
    args = parser.parse_args()
    if args.max_steps < 0 or args.chunk_size <= 0 or args.threads <= 0:
        parser.error("max-steps must be nonnegative and chunk-size and threads must be positive")
    if args.stop_on_suffix == "":
        parser.error("stop-on-suffix cannot be empty")
    outputs = [p.resolve() for p in (args.save, args.report, args.trace) if p]
    protected = {p.resolve() for p in (args.model, args.stdin_file) if p}
    if set(outputs) & protected or len(set(outputs)) != len(outputs):
        parser.error("outputs require distinct paths separate from the model and stdin file")
    if args.resume and any(
        p and p.resolve() == args.resume.resolve() for p in (args.trace, args.report)
    ):
        parser.error("the report and trace cannot overwrite a workspace")
    data = (
        args.stdin_file.read_bytes()
        if args.stdin_file
        else b"".join(line.encode() + b"\n" for line in args.command or ())
    )
    torch.set_num_threads(args.threads)
    model = load_kernel_model(args.model)
    runner = None
    if args.device == "cuda":
        from neural_vm.kernel_device import DeviceRunner

        runner = DeviceRunner(model, "cuda")
    elif args.device == "fused":
        from neural_vm.kernel_fused import FusedRunner

        runner = FusedRunner(model)

    driver = (
        KernelDriver.load(model, args.resume, runner=runner)
        if args.resume
        else KernelDriver(model, runner=runner)
    )

    def progress(event):
        print(json.dumps(event), file=sys.stderr, flush=True)

    def stdout(data):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    with ExitStack() as stack:
        if args.device == "fused":
            stack.enter_context(runner.verified_run(driver.runtime.tasks))
        observer = None
        if args.trace:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            trace = stack.enter_context(args.trace.open("w"))

            def observer(*event):
                print(json.dumps(trace_boundary(*event)), file=trace, flush=True)

        result = driver.run(
            args.max_steps,
            stdin=data,
            chunk_size=args.chunk_size,
            stop_after_console=args.stop_after_console,
            stop_on_suffix=args.stop_on_suffix.encode() if args.stop_on_suffix else None,
            on_stdout=stdout,
            progress=progress,
            observer=observer,
        )
    if args.save:
        driver.save(args.save)
    report = {
        "event": "finished",
        **driver.summary(),
        "device": args.device,
        "status": result.status,
        "run_guest_transitions": result.steps,
        "run_host_calls": result.host_calls,
        "run_seconds": result.seconds,
        "run_stdout_hex": result.stdout.hex(),
        "saved_workspace": str(args.save) if args.save else None,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    progress(report)
    if result.status == "terminate":
        return 0 if report["exit_result"] and report["exit_result"]["code"] == 0 else 1
    return {"returned": 0, "console": 0, "step_limit": 2, "wait": 3, "hold": 4}.get(
        result.status, 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
