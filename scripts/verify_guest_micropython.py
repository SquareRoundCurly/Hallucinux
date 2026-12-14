"""Probe the frozen guest directly. No language model participates in these checks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from evaluate_graft_scenarios import _observed, store

from neural_vm.graft_language import digest
from neural_vm.graft_python_pins import KERNEL, KERNEL_SHA256, READY, VM
from neural_vm.graft_workspace import WorkspaceEngine
from neural_vm.kernel_checkpoint import load_kernel_model


def verify(engine, report, output, max_steps):
    def check(command, expected):
        result = engine.execute(workspace, command, max_steps=max_steps)
        row = _observed(command, result)
        row.update(expected=expected, passed=row["valid_console"] and result.text == expected)
        report["calls"].append(row)
        store(output, report)
        print(command, result.status, result.steps, result.seconds, repr(result.text), flush=True)
        if not row["passed"]:
            raise RuntimeError(f"guest check failed for {command!r}")

    workspace = engine.open()
    check("readlink /bin/python", "micropython")
    check("micropython -c 'print(6*7)'", "42")
    check("python -c 'print(sum(i*i for i in range(1,100+1)))'", "338350")
    check("echo 'print(91*73)' > /tmp/test.py", "")
    with TemporaryDirectory() as directory:
        path = Path(directory) / "session.pt"
        workspace.save(path)
        workspace = engine.open(path)
        check("python /tmp/test.py", "6643")
    report["passed"] = True
    store(output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, default=KERNEL)
    parser.add_argument("--ready", type=Path, default=READY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=200_000_000)
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.output.exists() or args.output.is_symlink():
        parser.error("use a new report file")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    if digest(args.kernel) != KERNEL_SHA256:
        raise ValueError("unexpected kernel checkpoint")
    engine = WorkspaceEngine(load_kernel_model(args.kernel), args.ready)
    if engine.model_sha256 != VM:
        raise ValueError("unexpected kernel model")
    report = dict(
        scope="Forced guest checks including snapshot restore before the final command",
        kernel=KERNEL_SHA256,
        vm=VM,
        ready=digest(args.ready),
        max_steps=args.max_steps,
        calls=[],
        passed=False,
    )
    verify(engine, report, args.output, args.max_steps)


if __name__ == "__main__":
    main()
