"""The conventional baseline must demonstrate guest work, not input echo."""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "unkernel_baseline", Path(__file__).resolve().parents[1] / "scripts/benchmark_unkernel.py"
)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)

IDENTITY = b"Linux unkernel 7.3.8+ test aarch64 Linux\r\n"
INIT = b"[    0.031000] Run /init as init process\r\n"
POWER = b"[    0.085000] reboot: Power down\r\n"
MARKER = b"NEURAL_VM_BASELINE_OK\r\n"


def test_baseline_requires_actual_marker_line_and_kernel_events():
    result = baseline.parse_guest_output(INIT + IDENTITY + MARKER + POWER)
    assert result["uname"] == IDENTITY.decode().strip()
    assert result["guest_seconds_to_init"] == 0.031
    assert result["guest_seconds_to_poweroff"] == 0.085


@pytest.mark.parametrize(
    "output",
    [
        INIT + IDENTITY + b"echo NEURAL_VM_BASELINE_OK\r\n" + POWER,
        IDENTITY + MARKER + POWER,
        INIT + MARKER + POWER,
        INIT + IDENTITY + MARKER,
    ],
)
def test_echo_or_incomplete_boot_is_not_success(output):
    with pytest.raises(ValueError, match="guest did not demonstrate"):
        baseline.parse_guest_output(output)
