"""Conventional unkernel boot baseline; never used by the neural execution path."""

import argparse
import hashlib
import json
import platform
import re
import resource
import subprocess
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/experiments/007-unkernel-manifest.json"
MARKER = "NEURAL_VM_BASELINE_OK"


def parse_guest_output(data):
    """Require guest output, not merely an echoed input command or zero host exit."""
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    identity = next((line for line in lines if line.startswith("Linux unkernel ")), None)
    init = re.search(r"\[\s*([0-9.]+)\] Run /init as init process", text)
    power = re.search(r"\[\s*([0-9.]+)\] reboot: Power down", text)
    if MARKER not in lines or identity is None or init is None or power is None:
        raise ValueError("guest did not demonstrate kernel identity, shell command and poweroff")
    return {
        "uname": identity,
        "shell_marker": MARKER,
        "guest_seconds_to_init": float(init.group(1)),
        "guest_seconds_to_poweroff": float(power.group(1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/unkernel")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--memory-mib", type=int, default=48)
    args = parser.parse_args()
    if args.memory_mib < 1:
        parser.error("memory-mib must be positive")
    manifest = json.loads(MANIFEST.read_text())
    kernel = args.artifacts / "unkernel-up.wasm"
    package = args.artifacts / "package"
    for name, expected in manifest["artifacts"].items():
        data = (args.artifacts / name).read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Pinned artifact checksum/size mismatch: {name}")
    command = [
        "node",
        str(package / "dist/cli.mjs"),
        "--kernel",
        str(kernel),
        "--distro",
        "none",
        "--mem",
        str(args.memory_mib),
        "--cpus",
        "1",
        "--no-net",
        "--no-jit",
        "--no-vsock",
        "--timeout",
        "15",
        "--input",
        f"uname -a\\necho {MARKER}\\npoweroff -f\\n",
    ]
    version = subprocess.run(["node", "--version"], capture_output=True, check=True).stdout
    started = perf_counter()
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    wall = perf_counter() - started
    stdout_path, stderr_path = (
        args.artifacts / "baseline.stdout.log",
        args.artifacts / "baseline.stderr.log",
    )
    stdout_path.write_bytes(result.stdout)
    stderr_path.write_bytes(result.stderr)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    report = {
        "status": "passed" if result.returncode == 0 else "failed",
        "execution": "conventional Node/V8; no neural kernel execution",
        "source_commit": manifest["source_commit"],
        "release": manifest["release"],
        "kernel_sha256": manifest["artifacts"]["unkernel-up.wasm"]["sha256"],
        "node": version.decode().strip(),
        "memory_mib": args.memory_mib,
        "cpus": 1,
        "jit": False,
        "network": False,
        "vsock": False,
        "host_mounts": [],
        "command": command,
        "exit_code": result.returncode,
        "process_wall_seconds": wall,
        "child_peak_rss_bytes": peak if platform.system() == "Darwin" else peak * 1024,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "timing_note": (
            "Single run. Process wall time includes Node startup, compilation, boot, "
            "input delivery and shutdown. Guest timestamps are kernel-reported elapsed "
            "time, not neural execution or instruction counts."
        ),
    }
    try:
        report.update(parse_guest_output(result.stdout))
    except ValueError as error:
        report.update(status="failed", error=str(error))
    report_path = args.report or args.artifacts / "baseline.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
