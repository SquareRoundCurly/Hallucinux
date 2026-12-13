"""Force the same command through a fresh graft and the trained, reloaded bundle."""

import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

import torch

from neural_vm.graft import GraftedLinux
from neural_vm.graft_language import digest


def probe(model):
    start = time.perf_counter()
    session = model.open()
    restored = time.perf_counter() - start
    result = model.invoke(session, "linux\npwd").result
    if result.text != "/root" or result.steps != 2_870_723 or result.host_calls != 32:
        raise RuntimeError(f"unexpected pwd result: {result}")
    with tempfile.TemporaryDirectory() as work:
        state = Path(work) / "after.pt"
        session.workspace.save(state)
        return {
            "kernel": model.check_vm(),
            "steps": result.steps,
            "imports": result.host_calls,
            "stdout_hex": result.stdout.hex(),
            "text": result.text,
            "state_sha256": digest(state),
            "restore_seconds": restored,
            "command_seconds": result.seconds,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/graft/base"))
    parser.add_argument(
        "--kernel", type=Path, default=Path("artifacts/unkernel/full-model/compact.pt")
    )
    parser.add_argument("--ready", type=Path, default=Path("artifacts/unkernel/driver/ready.pt"))
    parser.add_argument("--bundle", type=Path, default=Path("artifacts/graft/linux-135m.nvm"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fresh = probe(GraftedLinux(args.base, args.kernel, args.ready))
    trained = probe(GraftedLinux.load(args.bundle, args.ready))
    if any(fresh[k] != trained[k] for k in fresh if not k.endswith("_seconds")):
        raise RuntimeError(f"different output or workspace: {fresh}, {trained}")
    print(
        json.dumps(
            dict(
                forced_frame="linux\npwd",
                fresh=fresh,
                trained=trained,
                bundle_sha256=digest(args.bundle),
                ready_sha256=digest(args.ready),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
