"""Command-line entry point for neural-vm experiments."""

import argparse
import json
from pathlib import Path

from neural_vm.doctor import check_environment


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
        else:
            from neural_vm.specialization_verification import verify_specialization

            report = verify_specialization(args.checkpoint)
        if args.command in ("verify-cpu", "verify-specialization") and args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
    except (ImportError, OSError, RuntimeError, AssertionError, ValueError, TypeError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("passed", "halted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
