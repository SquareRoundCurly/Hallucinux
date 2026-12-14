"""Pinned Goal 014 kernel with a built-in MicroPython initramfs."""

from pathlib import Path

KERNEL = Path("artifacts/goal014/full-model/compact.pt")
READY = Path("artifacts/goal014/driver/ready.pt")
KERNEL_SHA256 = "d153461e0f215a7d1b3333417df1682c65f3d560dc1997ec78ac1dca3eb3d0e9"
KERNEL_SIZE = 215_311_153
VM = "3300002d16490d4e779f80ed7ba5347580c353d0fb1c4302f4803b8cef26d58a"
DEFAULT_MAX_STEPS = 100_000_000
