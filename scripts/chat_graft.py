"""Talk to a local language model with an embedded neural Linux workspace."""

import argparse
import sys
import time
from pathlib import Path

import torch

from neural_vm import graft_python_pins as micro
from neural_vm.graft import DEFAULT_MAX_STEPS, MAX_CALLS, GraftedLinux
from neural_vm.graft_bundle import READY


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/graft/linux-135m.nvm"))
    parser.add_argument(
        "--ready", type=Path, help="override the clean shell snapshot for this bundle's kernel"
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="language branch only"
    )
    parser.add_argument(
        "--session", type=Path, help="load if present, save guest state after each successful turn"
    )
    parser.add_argument("--ask", action="append", help="repeat for multiple turns, or omit to chat")
    parser.add_argument(
        "--trace", action="store_true", help="show guest commands, replies and timings on stderr"
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        metavar="N",
        choices=range(MAX_CALLS + 1),
        help=f"guest calls per turn (0–{MAX_CALLS}, default {MAX_CALLS} for Qwen, 2 for SmolLM)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help=(
            "maximum neural CPU transitions per command "
            f"(default {micro.DEFAULT_MAX_STEPS:,} for Goal 014, "
            f"{DEFAULT_MAX_STEPS:,} for earlier kernels)"
        ),
    )
    args = parser.parse_args()
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("max-steps must be positive")
    if args.session and any(
        args.session.resolve() == p.resolve()
        for p in (args.bundle, args.ready, READY, micro.READY)
        if p is not None
    ):
        parser.error("use a separate session file")
    torch.set_num_threads(1)
    start = time.perf_counter()
    model = GraftedLinux.load(args.bundle, args.ready, device=args.device)
    session = model.open(args.session if args.session and args.session.exists() else None)
    print(
        f"Workspace ready in {time.perf_counter() - start:.1f}s. "
        "Guest commands may take tens of seconds.",
        file=sys.stderr,
    )

    def announce(command):
        print(f"  Linux $ {command}", file=sys.stderr, flush=True)

    def report(response):
        print(
            f"  returned {response.text!r} in {response.seconds:.1f}s "
            f"({response.steps:,} transitions)",
            file=sys.stderr,
            flush=True,
        )

    def ask(prompt):
        result = model.turn(
            session,
            prompt,
            max_steps=args.max_steps,
            max_calls=args.max_calls,
            observe=announce if args.trace else None,
            on_result=report if args.trace else None,
        )
        print(result.answer, flush=True)
        if args.session and result.calls:
            session.workspace.save(args.session)

    try:
        if args.ask:
            for question in args.ask:
                ask(question)
        else:
            print(
                "Use /clear to forget the chat while keeping Linux state. Use /quit to exit.",
                file=sys.stderr,
            )
            while True:
                print("you> ", end="", file=sys.stderr, flush=True)
                question = input()
                if question == "/quit":
                    break
                if question == "/clear":
                    session.chat.clear()
                elif question.strip():
                    ask(question)
    except EOFError:
        pass
    except KeyboardInterrupt:
        print("Interrupted. The last saved prompt remains available.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
