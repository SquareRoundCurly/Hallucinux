"""Command-line entry point for neural-vm experiments."""

import argparse
import json
import sys
from pathlib import Path

from neural_vm.doctor import check_environment
from neural_vm.wasm_binary import WasmError, WasmInstantiationError


def main() -> int:
    parser = argparse.ArgumentParser(description="Weight-encoded virtual CPU experiments")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("doctor", help="Check the local CPU/PyTorch environment")
    subcommands.add_parser("verify-adder", help="Exhaustively check the fixed 8-bit adder")
    cpu = subcommands.add_parser("verify-cpu", help="Build weights and verify CPU execution")
    cpu.add_argument("--programs", type=int, default=100)
    cpu.add_argument("--steps", type=int, default=10_000)
    cpu.add_argument("--report", type=Path)
    example = subcommands.add_parser("run-sum", help="Compute 1 + ... + N through neural execution")
    example.add_argument("--n", type=int, default=10)
    compile_sum = subcommands.add_parser("compile-sum", help="Embed a fixed sum program in weights")
    compile_sum.add_argument("--checkpoint", type=Path, default=Path("artifacts/sum.pt"))
    specialized = subcommands.add_parser(
        "run-specialized", help="Run a saved sum model with N supplied only in memory"
    )
    specialized.add_argument("--checkpoint", type=Path, default=Path("artifacts/sum.pt"))
    specialized.add_argument("--n", type=int, default=10)
    specialized.add_argument("--max-steps", type=int, default=10_000)
    verification = subcommands.add_parser(
        "verify-specialization", help="Compare one saved sum model on all 256 byte inputs"
    )
    verification.add_argument("--checkpoint", type=Path, default=Path("artifacts/sum.pt"))
    verification.add_argument("--report", type=Path)
    wasm_compile = subcommands.add_parser(
        "compile-wasm", help="Compile a supported .wasm export into weights"
    )
    wasm_compile.add_argument("module", type=Path)
    wasm_compile.add_argument("--export", default="main")
    wasm_compile.add_argument("--checkpoint", type=Path, required=True)
    wasm_run = subcommands.add_parser(
        "run-wasm", help="Run a saved Wasm model with runtime parameters"
    )
    wasm_run.add_argument("--checkpoint", type=Path, required=True)
    wasm_run.add_argument("--args", nargs="*", type=lambda value: int(value, 0), default=[])
    wasm_run.add_argument("--max-steps", type=int, default=10_000)
    wasm_run.add_argument(
        "--stdout", action="store_true", help="Write raw guest stdout instead of JSON"
    )
    wasm_run.add_argument("--report", type=Path, help="Save the execution report as JSON")
    wasm_run.add_argument(
        "--memory-input",
        action="append",
        default=[],
        metavar="OFFSET:PATH",
        help="Initialize runtime bytes before execution; repeatable",
    )
    wasm_run.add_argument("--memory-output", type=Path, help="Write the complete final memory page")
    wasm_verify = subcommands.add_parser(
        "verify-wasm", help="Compare Wasm fixtures with both independent oracles"
    )
    wasm_verify.add_argument("--artifacts", type=Path, default=Path("artifacts/wasm"))
    wasm_verify.add_argument("--report", type=Path)
    memory_verify = subcommands.add_parser(
        "verify-memory", help="Verify full-page Wasm memory against both oracles"
    )
    memory_verify.add_argument("--artifacts", type=Path, default=Path("artifacts/memory"))
    memory_verify.add_argument("--report", type=Path)
    args = parser.parse_args()

    try:
        if args.command == "doctor":
            report = check_environment()
        elif args.command == "verify-adder":
            from neural_vm.adder import verify_adder

            report = verify_adder()
        elif args.command == "verify-cpu":
            from neural_vm.verification import verify_cpu

            report = verify_cpu(args.programs, args.steps)
        elif args.command == "run-sum":
            from neural_vm.execution import run_neural
            from neural_vm.programs import sum_program

            report = run_neural(sum_program(args.n))
        elif args.command == "compile-sum":
            from neural_vm.programs import input_sum_program
            from neural_vm.specialization import compile_program, save_specialized

            model = compile_program(input_sum_program())
            save_specialized(model, args.checkpoint)
            report = {
                "status": "passed",
                "checkpoint": str(args.checkpoint),
                "checkpoint_bytes": args.checkpoint.stat().st_size,
                "input_contract": "N in memory[1]; sum modulo 256 stored in memory[0] and output",
                "model": model.statistics(),
            }
        elif args.command == "run-specialized":
            from neural_vm.execution import run_specialized
            from neural_vm.reference import State
            from neural_vm.specialization import load_specialized

            initial = State(memory=[0, args.n] + [0] * 14)
            report = run_specialized(
                load_specialized(args.checkpoint), initial=initial, max_steps=args.max_steps
            )
        elif args.command == "verify-specialization":
            from neural_vm.specialization_verification import verify_specialization

            report = verify_specialization(args.checkpoint)
        elif args.command == "compile-wasm":
            from neural_vm.wasm_compiler import compile_wasm
            from neural_vm.wasm_neural import compile_model, save_model

            lowered = compile_wasm(args.module.read_bytes(), args.export)
            model = compile_model(lowered)
            save_model(model, args.checkpoint)
            report = {
                "status": "passed",
                "module": str(args.module),
                "export": args.export,
                "checkpoint": str(args.checkpoint),
                "checkpoint_bytes": args.checkpoint.stat().st_size,
                "lowered_instructions": len(lowered.instructions),
                "parameters": lowered.parameter_count,
                "results": lowered.result_count,
                "model": model.statistics(),
            }
        elif args.command == "run-wasm":
            from neural_vm.wasm_execution import run_wasm
            from neural_vm.wasm_neural import load_model

            memory_inputs = []
            for item in args.memory_input:
                offset, separator, path = item.partition(":")
                if not separator or not path:
                    raise ValueError("memory input must have form OFFSET:PATH")
                memory_inputs.append((int(offset, 0), Path(path).read_bytes()))
            model = load_model(args.checkpoint)
            if args.memory_output and model.memory_module is None:
                raise ValueError("memory output requires a declared memory")
            report = run_wasm(
                model,
                args.args,
                args.max_steps,
                memory_inputs=memory_inputs,
                return_memory=bool(args.memory_output),
            )
            if args.memory_output:
                args.memory_output.parent.mkdir(parents=True, exist_ok=True)
                args.memory_output.write_bytes(bytes.fromhex(report.pop("memory_hex")))
                report["memory_output"] = str(args.memory_output)
        elif args.command == "verify-wasm":
            from neural_vm.wasm_verification import verify_wasm

            report = verify_wasm(args.artifacts)
        else:
            from neural_vm.wasm_memory_verification import verify_memory

            report = verify_memory(args.artifacts)
        if (
            args.command
            in ("verify-cpu", "verify-specialization", "verify-wasm", "run-wasm", "verify-memory")
            and args.report
        ):
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
    except (ImportError, OSError, RuntimeError, AssertionError, ValueError, TypeError) as error:
        stream = sys.stderr if args.command == "run-wasm" and args.stdout else sys.stdout
        failure = {"status": "failed", "error": str(error)}
        if isinstance(error, WasmInstantiationError):
            failure["phase"] = "initialization"
        elif isinstance(error, WasmError):
            failure["phase"] = "validation"
        print(json.dumps(failure, indent=2), file=stream)
        return 1

    if args.command == "run-wasm" and args.stdout:
        sys.stdout.buffer.write(bytes(report["stdout_bytes"]))
        if report["status"] != "halted":
            print(
                json.dumps({"status": report["status"], "error": report["error"]}), file=sys.stderr
            )
        return 0 if report["status"] == "halted" else 1
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("passed", "halted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
