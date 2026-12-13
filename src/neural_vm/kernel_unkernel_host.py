"""Minimal unkernel host transport, independent of guest instruction execution.

All retained imports are implemented from the pinned host ABI. Linux, the ARM64
CPU, task setup and filesystem computation remain in neural weights. This host
owns only external buffers, clocks, descriptors and explicit continuation events.
"""

import copy
import re
import traceback
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from threading import RLock

import torch

from neural_vm.kernel_execution import read_host_request
from neural_vm.kernel_ir import Value
from neural_vm.kernel_tasks import (
    SWITCH_IMPORT,
    KernelTasks,
    task_workspace_from_payload,
    task_workspace_payload,
)

WASI = "wasi_snapshot_preview1"
SIGNATURES = {
    ("unkernel", "wasm_switch_to"): (("i64", "i64", "i32", "i32"), ("i64",)),
    ("unkernel", "wasm_snapshot_point"): (("i32", "i64", "i64", "i64"), ("i32",)),
    ("unkernel", "wasm_dump_stacktrace"): (("i64", "i64"), ()),
    ("unkernel", "wasm_driver_console_size"): ((), ("i32",)),
    (WASI, "random_get"): (("i32", "i32"), ("i32",)),
    (WASI, "clock_time_get"): (("i32", "i64", "i32"), ("i32",)),
    (WASI, "proc_exit"): (("i32",), ()),
    (WASI, "fd_write"): (("i32",) * 4, ("i32",)),
    (WASI, "fd_read"): (("i32",) * 4, ("i32",)),
    (WASI, "poll_oneoff"): (("i32",) * 4, ("i32",)),
    (WASI, "sched_yield"): ((), ("i32",)),
    (WASI, "args_sizes_get"): (("i32", "i32"), ("i32",)),
    (WASI, "args_get"): (("i32", "i32"), ("i32",)),
    (WASI, "fd_prestat_get"): (("i32", "i32"), ("i32",)),
    (WASI, "path_open"): (("i32",) * 5 + ("i64", "i64", "i32", "i32"), ("i32",)),
    (WASI, "fd_close"): (("i32",), ("i32",)),
    (WASI, "fd_filestat_get"): (("i32", "i32"), ("i32",)),
}
SUCCESS, AGAIN, BADF, INVAL, NOENT, NOTDIR, ROFS = 0, 6, 8, 28, 44, 54, 69


def _uint(value, bits, name):
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"{name} must be an unsigned {bits}-bit integer")
    return value


def _transport_payload(value, *, decode=False):
    # Keep weights_only loading restricted to ordinary supported primitives.
    # Python 3.14 may pickle even bytes through a non-allowlisted constructor.
    if not decode and isinstance(value, bytes):
        return {"__bytes_hex__": value.hex()}
    if isinstance(value, dict):
        if decode and set(value) == {"__bytes_hex__"} and isinstance(value["__bytes_hex__"], str):
            return bytes.fromhex(value["__bytes_hex__"])
        return {key: _transport_payload(item, decode=decode) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_transport_payload(item, decode=decode) for item in value)
    return value


class HostMemory:
    """Read only ABI buffers, either from bytes or the active neural RAM tensor."""

    def __init__(self, source):
        self.source = source
        if isinstance(source, bytes):
            self.size = len(source)
        elif isinstance(source, KernelTasks) and source.state is not None:
            layout = source.model.memory_module.layout if source.state.memory is not None else None
            self.size = 0 if layout is None else int(source.state.memory[0, layout.rows, 0]) * 65536
        else:
            raise TypeError("host memory requires bytes or an active task workspace")

    def check(self, address, length):
        if (
            type(address) is not int
            or type(length) is not int
            or not 0 <= address <= address + length <= self.size
        ):
            raise ValueError("host ABI buffer is outside declared guest memory")

    def read(self, address, length):
        self.check(address, length)
        if isinstance(self.source, bytes):
            return self.source[address : address + length]
        if not length:
            return b""
        layout = self.source.model.memory_module.layout
        cells = self.source.state.memory[0, : layout.rows].reshape(-1)
        if layout.cell_bytes == 1:
            return cells[address : address + length].numpy().astype("u1").tobytes()
        begin, end = address // 4, (address + length + 3) // 4
        raw = cells[begin:end].numpy().astype("<u4").tobytes()
        offset = address - begin * 4
        return raw[offset : offset + length]

    def integer(self, address, length):
        return int.from_bytes(self.read(address, length), "little")

    def cstring(self, address, maximum):
        if not address:
            return ""
        self.check(address, 0)
        return (
            self.read(address, min(maximum, self.size - address))
            .split(b"\0", 1)[0]
            .decode("utf-8", errors="replace")
        )


class _OverlayMemory:
    def __init__(self, source, writes):
        self.source, self.writes, self.size = source, writes, source.size

    check = HostMemory.check
    integer = HostMemory.integer
    cstring = HostMemory.cstring

    def read(self, address, length):
        data = bytearray(self.source.read(address, length))
        for offset, patch in self.writes:
            lo, hi = max(address, offset), min(address + length, offset + len(patch))
            if lo < hi:
                data[lo - address : hi - address] = patch[lo - offset : hi - offset]
        return bytes(data)


@dataclass(frozen=True)
class HostReply:
    action: str
    result: Value | None = None
    writes: tuple[tuple[int, bytes], ...] = ()
    detail: dict | None = None


class UnkernelHost:
    """Deterministic external providers and the complete minimal import surface.

    plan() stages all host-state changes in a copy. The caller commits the staged
    host only after its typed response/patches are accepted by the neural runtime.
    No host filesystem, native subprocess, Wasm engine or guest oracle is used.
    """

    def __init__(
        self,
        *,
        argv=("vmlinux", "console=hvc0 rdinit=/init"),
        files=None,
        realtime_epoch_ns=1797033600000000000,
        clock_quantum_ns=1000,
        entropy_seed=8008,
        advance_timers=True,
        diagnostic_text=None,
    ):
        if not isinstance(argv, (tuple, list)) or any(not isinstance(x, str) for x in argv):
            raise ValueError("argv must contain strings")
        files = {} if files is None else files
        if not isinstance(files, dict) or any(
            not isinstance(k, str) or not isinstance(v, bytes) for k, v in files.items()
        ):
            raise ValueError("preopened files must map names to immutable bytes")
        if type(advance_timers) is not bool or not (
            diagnostic_text is None or isinstance(diagnostic_text, str)
        ):
            raise ValueError("invalid timer or diagnostic provider")
        self.argv, self.files = tuple(argv), dict(files)
        self.epoch_ns = _uint(realtime_epoch_ns, 64, "realtime_epoch_ns")
        self.quantum_ns = _uint(clock_quantum_ns, 64, "clock_quantum_ns")
        self.random_state = _uint(entropy_seed, 32, "entropy_seed")
        self.advance_timers, self.diagnostic_text = advance_timers, diagnostic_text
        self.monotonic_ns = 0
        self.stdin = b""
        self.stdout = b""
        self.stderr = ""
        self.console_size = 0
        self.queued_irqs = 0
        self.wake_sequence = 0
        self.fds = {
            0: {"kind": "stdin"},
            1: {"kind": "stdout"},
            2: {"kind": "stderr"},
            3: {"kind": "dir"},
        }
        self.pending_poll = None
        self.snapshot_request = None
        self.snapshot_point = None
        self.snapshot_status = None
        self.stop_at_next_suspend = False
        self.exit_result = None

    def enqueue_input(self, data):
        if isinstance(data, str):
            data = data.encode()
        if not isinstance(data, bytes):
            raise TypeError("console input must be bytes or text")
        if not data:
            return
        self.stdin += data
        self.queued_irqs |= 2
        self.wake_sequence += 1

    def set_console_size(self, columns, rows):
        _uint(columns, 16, "columns")
        _uint(rows, 16, "rows")
        packed = rows << 16 | columns
        if columns and rows and packed != self.console_size:
            self.console_size = packed
            self.queued_irqs |= 2
            self.wake_sequence += 1

    def advance_time(self, nanoseconds):
        _uint(nanoseconds, 64, "elapsed nanoseconds")
        _uint(self.monotonic_ns + nanoseconds, 64, "monotonic clock")
        self.monotonic_ns += nanoseconds
        self.wake_sequence += 1

    def wake(self):
        self.wake_sequence += 1

    def take_stdout(self):
        data, self.stdout = self.stdout, b""
        return data

    def request_snapshot(
        self,
        *,
        stop=False,
        commit=False,
        hold=False,
        drop_caches=None,
        commit_timeout_ns=30_000_000_000,
    ):
        if any(type(x) is not bool for x in (stop, commit, hold)) or (hold and not commit):
            raise ValueError("snapshot hold requires a commit; flags must be Boolean")
        if self.snapshot_request is not None or self.snapshot_point is not None:
            raise RuntimeError("a snapshot is already in progress")
        _uint(commit_timeout_ns, 64, "commit timeout")
        if drop_caches is None:
            drop_caches = stop or commit
        if type(drop_caches) is not bool:
            raise ValueError("drop_caches must be Boolean")
        self.snapshot_request = {
            "stop": stop or commit,
            "commit": commit,
            "hold": hold,
            "timeout_ns": commit_timeout_ns,
        }
        self.snapshot_status = {"status": "requested"}
        self.queued_irqs |= (1 << 8) | ((1 << 11) if drop_caches else 0)
        self.wake_sequence += 1

    def clock_ns(self, clock):
        return (self.epoch_ns if clock == 0 else 0) + self.monotonic_ns

    def plan(self, request, memory):
        key = request.module, request.name
        if key not in SIGNATURES:
            raise ValueError(f"unsupported host import {request.module}.{request.name}")
        if tuple(value.kind for value in request.parameters) != SIGNATURES[key][0]:
            raise ValueError("host request signature mismatch")
        staged = copy.deepcopy(self)
        reply = staged._dispatch(key, request.parameters, memory)
        for offset, data in reply.writes:
            memory.check(offset, len(data))
        return staged, reply

    def _dispatch(self, key, values, memory):
        name = key[1]
        a = [value.bits for value in values]
        writes = []

        def finish(errno=0, action="return", detail=None):
            kind = SIGNATURES[key][1]
            result = Value(kind[0], errno) if kind else None
            return HostReply(action, result, tuple(writes), detail)

        def put(address, value, size=4):
            writes.append((address, (value & ((1 << (size * 8)) - 1)).to_bytes(size, "little")))

        def iovecs(ptr, count):
            raw = memory.read(ptr, count * 8)
            return [
                (
                    int.from_bytes(raw[i : i + 4], "little"),
                    int.from_bytes(raw[i + 4 : i + 8], "little"),
                )
                for i in range(0, len(raw), 8)
            ]

        if self.exit_result is not None:
            return HostReply("terminate", detail=self.exit_result)
        if key == SWITCH_IMPORT:
            return HostReply("switch")
        if name == "args_sizes_get":
            encoded = [arg.encode() + b"\0" for arg in self.argv]
            put(a[0], len(encoded))
            put(a[1], sum(map(len, encoded)))
        elif name == "args_get":
            encoded = [arg.encode() + b"\0" for arg in self.argv]
            offset, pointers = a[1], bytearray()
            for item in encoded:
                pointers.extend(offset.to_bytes(4, "little"))
                offset += len(item)
            writes.extend(((a[0], bytes(pointers)), (a[1], b"".join(encoded))))
        elif name == "clock_time_get":
            if a[0] > 3:
                return finish(INVAL)
            self.monotonic_ns = _uint(self.monotonic_ns + self.quantum_ns, 64, "monotonic clock")
            put(a[2], self.clock_ns(a[0]), 8)
        elif name == "random_get":
            memory.check(a[0], a[1])
            data = bytearray()
            for _ in range(a[1]):
                state = self.random_state
                state ^= state << 13 & 0xFFFFFFFF
                state ^= state >> 17
                state ^= state << 5 & 0xFFFFFFFF
                self.random_state = state & 0xFFFFFFFF
                data.append(state & 255)
            writes.append((a[0], bytes(data)))
        elif name == "fd_write":
            descriptor = self.fds.get(a[0])
            if descriptor is None or descriptor["kind"] not in ("stdout", "stderr"):
                return finish(BADF)
            parts = [memory.read(ptr, size) for ptr, size in iovecs(a[1], a[2])]
            if descriptor["kind"] == "stdout":
                self.stdout += b"".join(parts)
            else:
                for part in parts:
                    text = self.stderr + part.decode("utf-8", errors="replace")
                    self.stderr = text.encode("utf-16-le", errors="surrogatepass")[-8192:].decode(
                        "utf-16-le", errors="surrogatepass"
                    )
            put(a[3], sum(map(len, parts)))
        elif name == "fd_read":
            descriptor = self.fds.get(a[0])
            if descriptor is None or descriptor["kind"] not in ("stdin", "file"):
                return finish(BADF)
            targets = iovecs(a[1], a[2])
            for ptr, size in targets:
                memory.check(ptr, size)
            total = 0
            for ptr, size in targets:
                if descriptor["kind"] == "stdin":
                    part, self.stdin = self.stdin[:size], self.stdin[size:]
                else:
                    position = descriptor["position"]
                    part = descriptor["data"][position : position + size]
                    descriptor["position"] += len(part)
                if part:
                    writes.append((ptr, part))
                total += len(part)
                if len(part) < size:
                    break
            if not total and a[2] and descriptor["kind"] == "stdin":
                return finish(AGAIN)
            put(a[3], total)
        elif name == "fd_prestat_get":
            if self.fds.get(a[0], {}).get("kind") != "dir":
                return finish(BADF)
            writes.append((a[1], b"\0\0\0\0\x01\0\0\0"))
        elif name == "path_open":
            descriptor = self.fds.get(a[0])
            if descriptor is None:
                return finish(BADF)
            if descriptor["kind"] != "dir":
                return finish(NOTDIR)
            if a[4] & 9:
                return finish(ROFS)
            path = memory.read(a[2], a[3]).decode("utf-8", errors="replace")
            path = re.sub(r"^(\.?/)+", "", path)
            if path not in self.files:
                return finish(NOENT)
            if a[4] & 2:
                return finish(NOTDIR)
            fd = 4
            while fd in self.fds:
                fd += 1
            self.fds[fd] = {"kind": "file", "data": self.files[path], "position": 0}
            put(a[8], fd)
        elif name == "fd_close":
            if self.fds.get(a[0], {}).get("kind") != "file":
                return finish(BADF)
            del self.fds[a[0]]
        elif name == "fd_filestat_get":
            descriptor = self.fds.get(a[0])
            if descriptor is None:
                return finish(BADF)
            data = bytearray(64)
            data[16] = {"file": 4, "dir": 3}.get(descriptor["kind"], 2)
            data[24:32] = (1).to_bytes(8, "little")
            if descriptor["kind"] == "file":
                data[32:40] = len(descriptor["data"]).to_bytes(8, "little")
            writes.append((a[1], bytes(data)))
        elif name == "poll_oneoff":
            return self._poll(a, memory)
        elif name == "sched_yield":
            return finish(action="yield")
        elif name == "proc_exit":
            code = values[0].signed
            self.exit_result = {
                "code": code,
                "kind": "panic" if code == 253 else "halt",
                "reason": f"panic: {self.stderr.strip()}" if code == 253 else "halt",
            }
            return HostReply("terminate", detail=self.exit_result)
        elif name == "wasm_driver_console_size":
            return finish(self.console_size)
        elif name == "wasm_dump_stacktrace":
            if not a[1]:
                raise ValueError("stacktrace capacity must be positive")
            text = self.diagnostic_text
            if text is None:
                text = "".join(traceback.format_stack())
            writes.append((a[0], text.encode()[: a[1] - 1] + b"\0"))
        elif name == "wasm_snapshot_point":
            return self._snapshot(values, memory)
        else:
            raise AssertionError("retained host import has no implementation")
        return finish()

    def _ready(self, subscriptions):
        events = []
        for item in subscriptions:
            tag = item["tag"]
            event = {"userdata": item["userdata"], "tag": tag, "error": 0, "bytes": 0}
            if tag == 0:
                if self.clock_ns(item["clock"]) >= item["deadline"]:
                    events.append(event)
                continue
            descriptor = self.fds.get(item["fd"])
            if descriptor is None or descriptor["kind"] == "dir":
                event["error"] = BADF
            elif tag == 1:
                if descriptor["kind"] == "stdin":
                    if not self.stdin:
                        continue
                    event["bytes"] = len(self.stdin)
                elif descriptor["kind"] == "file":
                    event["bytes"] = len(descriptor["data"]) - descriptor["position"]
                else:
                    event["error"] = BADF
            elif tag != 2 or descriptor["kind"] == "stdin":
                event["error"] = BADF
            events.append(event)
        return events

    def _poll(self, a, memory):
        if not a[2]:
            return HostReply("return", Value("i32", INVAL))
        if self.pending_poll is None:
            raw = memory.read(a[0], a[2] * 48)
            subs = []
            for index in range(a[2]):
                row = raw[index * 48 : (index + 1) * 48]
                item = {"userdata": int.from_bytes(row[:8], "little"), "tag": row[8]}
                if item["tag"] not in (0, 1, 2):
                    return HostReply("return", Value("i32", INVAL))
                if row[8] == 0:
                    clock = int.from_bytes(row[16:20], "little")
                    timeout = int.from_bytes(row[24:32], "little")
                    flags = int.from_bytes(row[40:42], "little")
                    if clock > 3 or flags & ~1:
                        return HostReply("return", Value("i32", INVAL))
                    absolute = flags & 1
                    item.update(
                        clock=clock, deadline=timeout + (0 if absolute else self.clock_ns(clock))
                    )
                else:
                    item["fd"] = int.from_bytes(row[16:20], "little")
                subs.append(item)
            self.pending_poll = {"arguments": a, "subscriptions": subs, "wake": self.wake_sequence}
        elif self.pending_poll["arguments"] != a:
            raise ValueError("another host request replaced a pending poll")
        subs = self.pending_poll["subscriptions"]
        events = self._ready(subs)
        deadlines = [
            x["deadline"] - (self.epoch_ns if x["clock"] == 0 else 0) for x in subs if x["tag"] == 0
        ]
        if not events and deadlines and self.advance_timers:
            self.monotonic_ns = _uint(max(self.monotonic_ns, min(deadlines)), 64, "monotonic clock")
            events = self._ready(subs)
        if not events and self.wake_sequence == self.pending_poll["wake"]:
            return HostReply("wait")
        data = bytearray(32 * len(events))
        for index, event in enumerate(events):
            offset = 32 * index
            data[offset : offset + 8] = event["userdata"].to_bytes(8, "little")
            data[offset + 8 : offset + 10] = event["error"].to_bytes(2, "little")
            data[offset + 10] = event["tag"]
            data[offset + 16 : offset + 24] = event["bytes"].to_bytes(8, "little")
        self.pending_poll = None
        return HostReply(
            "return",
            Value("i32", 0),
            ((a[3], len(events).to_bytes(4, "little")), (a[1], bytes(data))),
        )

    def _snapshot(self, values, memory):
        if self.snapshot_point is not None:
            point = self.snapshot_point
            if point["mode"] == "resume":
                return HostReply("return", Value("i32", 0), detail={"snapshot_resume": True})
            if point["mode"] == "commit" and self.monotonic_ns >= point["deadline"]:
                self.snapshot_status = {"status": "failed", "reason": "commit timeout"}
                point["mode"] = "resume"
                return HostReply("return", Value("i32", 0), detail={"snapshot_resume": True})
            return HostReply("hold")
        pending, self.snapshot_request = self.snapshot_request, None
        if pending is None:
            return HostReply("return", Value("i32", -16))
        result, blocker, bitmap, bits = values
        who = memory.cstring(blocker.bits, 64)
        if result.signed:
            self.snapshot_status = {"status": "failed", "errno": -result.signed, "blocker": who}
            return HostReply("return", Value("i32", 0))
        if bits.bits:
            memory.read(bitmap.bits, (bits.bits + 7) // 8)
        self.snapshot_point = {
            **pending,
            "mode": "commit" if pending["commit"] else "resume",
            "deadline": self.monotonic_ns + pending["timeout_ns"],
            "free_bitmap": bitmap.bits,
            "free_bits": bits.bits,
        }
        self.snapshot_status = {"status": "consistent"}
        return HostReply("snapshot", Value("i32", 0), detail=dict(self.snapshot_point))

    def payload(self):
        return {"format": "neural-vm-unkernel-host-v1", "state": _transport_payload(self.__dict__)}

    @classmethod
    def from_payload(cls, payload):
        if (
            not isinstance(payload, dict)
            or set(payload) != {"format", "state"}
            or (payload["format"] != "neural-vm-unkernel-host-v1")
        ):
            raise ValueError("invalid unkernel host snapshot")
        state = _transport_payload(payload["state"], decode=True)
        if not isinstance(state, dict) or set(state) != set(cls().__dict__):
            raise ValueError("invalid unkernel host state fields")
        host = cls(
            argv=state["argv"],
            files=state["files"],
            realtime_epoch_ns=state["epoch_ns"],
            clock_quantum_ns=state["quantum_ns"],
            entropy_seed=state["random_state"],
            advance_timers=state["advance_timers"],
            diagnostic_text=state["diagnostic_text"],
        )
        for name in ("stdin", "stdout"):
            if not isinstance(state[name], bytes):
                raise ValueError("host console buffers must contain bytes")
        if (
            not isinstance(state["stderr"], str)
            or len(state["stderr"].encode("utf-16-le", errors="surrogatepass")) > 8192
        ):
            raise ValueError("invalid stderr diagnostic buffer")
        for name in ("monotonic_ns", "wake_sequence"):
            _uint(state[name], 64, name)
        for name in ("console_size", "queued_irqs"):
            _uint(state[name], 32, name)
        if not isinstance(state["fds"], dict):
            raise ValueError("invalid descriptor map")
        for fd, kind in enumerate(("stdin", "stdout", "stderr", "dir")):
            if state["fds"].get(fd) != {"kind": kind}:
                raise ValueError("standard descriptor or preopen changed")
        for fd, item in state["fds"].items():
            _uint(fd, 32, "fd")
            if not isinstance(item, dict) or item.get("kind") not in (
                "stdin",
                "stdout",
                "stderr",
                "dir",
                "file",
            ):
                raise ValueError("invalid descriptor state")
            if fd >= 4 and item["kind"] != "file":
                raise ValueError("unexpected non-file descriptor")
            if item["kind"] == "file" and (
                set(item) != {"kind", "data", "position"}
                or not isinstance(item["data"], bytes)
                or type(item["position"]) is not int
                or not 0 <= item["position"] <= len(item["data"])
            ):
                raise ValueError("invalid read-only file position")
        if type(state["stop_at_next_suspend"]) is not bool:
            raise ValueError("invalid deferred stop flag")
        for name in (
            "pending_poll",
            "snapshot_request",
            "snapshot_point",
            "snapshot_status",
            "exit_result",
        ):
            if state[name] is not None and not isinstance(state[name], dict):
                raise ValueError(f"invalid {name}")
        if state["queued_irqs"] & ~(2 | (1 << 8) | (1 << 11)):
            raise ValueError("snapshot requests an unavailable device IRQ")
        poll = state["pending_poll"]
        if poll is not None:
            if set(poll) != {"arguments", "subscriptions", "wake"} or not (
                isinstance(poll["arguments"], list)
                and len(poll["arguments"]) == 4
                and isinstance(poll["subscriptions"], list)
            ):
                raise ValueError("invalid pending poll structure")
            for value in poll["arguments"]:
                _uint(value, 32, "poll argument")
            _uint(poll["wake"], 64, "poll wake sequence")
            if (
                not 0 < poll["arguments"][2] == len(poll["subscriptions"])
                or poll["wake"] > state["wake_sequence"]
            ):
                raise ValueError("invalid pending poll count or wake sequence")
            for item in poll["subscriptions"]:
                if not isinstance(item, dict) or "tag" not in item:
                    raise ValueError("invalid saved subscription")
                _uint(item["tag"], 8, "subscription tag")
                if item["tag"] not in (0, 1, 2):
                    raise ValueError("unsupported saved subscription tag")
                keys = (
                    {"tag", "userdata", "clock", "deadline"}
                    if item["tag"] == 0
                    else {"tag", "userdata", "fd"}
                )
                if set(item) != keys:
                    raise ValueError("invalid saved subscription fields")
                _uint(item["userdata"], 64, "subscription userdata")
                if item["tag"] == 0:
                    _uint(item["clock"], 32, "subscription clock")
                    if item["clock"] > 3:
                        raise ValueError("unsupported saved subscription clock")
                    _uint(item["deadline"], 65, "subscription deadline")
                else:
                    _uint(item["fd"], 32, "subscription fd")
        for name in ("snapshot_request", "snapshot_point"):
            item = state[name]
            if item is None:
                continue
            keys = {"stop", "commit", "hold", "timeout_ns"}
            if name == "snapshot_point":
                keys |= {"mode", "deadline", "free_bitmap", "free_bits"}
            if set(item) != keys or any(
                type(item[key]) is not bool for key in ("stop", "commit", "hold")
            ):
                raise ValueError("invalid snapshot transaction flags")
            if item["hold"] and not item["commit"]:
                raise ValueError("snapshot hold requires a commit")
            _uint(item["timeout_ns"], 64, "snapshot timeout")
            if name == "snapshot_point":
                if item["mode"] not in ("resume", "commit", "held"):
                    raise ValueError("invalid snapshot transaction mode")
                if item["mode"] in ("commit", "held") and not item["commit"]:
                    raise ValueError("snapshot transaction has no commit")
                _uint(item["deadline"], 65, "snapshot deadline")
                _uint(item["free_bitmap"], 64, "free bitmap pointer")
                _uint(item["free_bits"], 64, "free bitmap size")
        if state["snapshot_request"] is not None and state["snapshot_point"] is not None:
            raise ValueError("duplicate snapshot transactions")
        host.__dict__ = copy.deepcopy(state)
        return host


@dataclass
class HostStep:
    action: str
    execution: object | None
    reply: HostReply | None = None


def _serialized(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


class UnkernelRuntime:
    """Bind external host transport to a KernelTasks workspace at explicit boundaries."""

    def __init__(self, tasks, host=None, *, irq_address=None, runner=None):
        if not isinstance(tasks, KernelTasks):
            raise TypeError("runtime requires KernelTasks")
        self.tasks, self.host = tasks, UnkernelHost() if host is None else host
        if not isinstance(self.host, UnkernelHost):
            raise TypeError("runtime requires UnkernelHost transport")
        if runner is not None:
            tasks.runner = runner
        for index, key in tasks.model.host_imports.items():
            metadata = tasks.model.function_metadata[index]
            if (
                key not in SIGNATURES
                or (tuple(metadata["parameters"]), tuple(metadata["results"])) != SIGNATURES[key]
            ):
                raise ValueError(f"unsupported host import/signature: {key}")
        if "wasm_host_irqs" in tasks.model.global_exports:
            exported = tasks.global_value("wasm_host_irqs").bits
            if irq_address is not None and irq_address != exported:
                raise ValueError("IRQ address differs from the model's exported ABI")
            irq_address = exported
        if irq_address is not None:
            _uint(irq_address, 32, "IRQ address")
        self.irq_address = irq_address
        self.last_snapshot = None
        self._lock = RLock()
        for field, key in (
            (self.host.pending_poll, (WASI, "poll_oneoff")),
            (self.host.snapshot_point, ("unkernel", "wasm_snapshot_point")),
        ):
            if field is not None:
                if tasks.state is None:
                    raise ValueError("pending host transport has no guest continuation")
                request = read_host_request(tasks.model, tasks.state)
                if (request.module, request.name) != key:
                    raise ValueError("pending host transport differs from the guest request")
                if key[1] == "poll_oneoff" and field["arguments"] != [
                    x.bits for x in request.parameters
                ]:
                    raise ValueError("saved poll arguments differ from the guest request")
        if self.host.exit_result is not None and tasks.terminated is None:
            raise ValueError("exited host has a live task workspace")

    @_serialized
    def send_input(self, data):
        self.host.enqueue_input(data)

    @_serialized
    def set_console_size(self, columns, rows):
        self.host.set_console_size(columns, rows)

    @_serialized
    def advance_time(self, nanoseconds):
        self.host.advance_time(nanoseconds)

    @_serialized
    def take_stdout(self):
        return self.host.take_stdout()

    def _queued_writes(self, memory):
        if not self.host.queued_irqs or self.irq_address is None:
            return ()
        value = memory.integer(self.irq_address, 4) | self.host.queued_irqs
        return ((self.irq_address, value.to_bytes(4, "little")),)

    @_serialized
    def flush_external_inputs(self):
        memory = HostMemory(self.tasks)
        writes = self._queued_writes(memory)
        self.tasks.apply_boundary_inputs(writes)
        self.host.queued_irqs = 0

    @_serialized
    def request_snapshot(self, **options):
        if self.irq_address is None or "kw_resume" not in self.tasks.model.exports:
            raise RuntimeError("kernel has no parked-snapshot ABI")
        self.host.request_snapshot(**options)

    def _after_execution(self, execution):
        if execution.status == "host_request" and self.host.stop_at_next_suspend:
            self.host.stop_at_next_suspend = False
            self.tasks.stop("stopped after a snapshot")
            return HostStep("terminate", execution)
        if execution.status in ("trap", "invalid", "resource_limit"):
            self.tasks.stop(f"neural execution {execution.status}: {execution.error}")
        return HostStep(execution.status, execution)

    @_serialized
    def resume(self, max_steps=10_000):
        return self._after_execution(self.tasks.resume(max_steps))

    @_serialized
    def handle(self, *, max_steps=10_000):
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        request = read_host_request(self.tasks.model, self.tasks.state)
        if self.host.stop_at_next_suspend:
            self.host.stop_at_next_suspend = False
            self.tasks.stop("stopped after a snapshot")
            return HostStep("terminate", None)
        memory = HostMemory(self.tasks)
        external = self._queued_writes(memory)
        staged, reply = self.host.plan(request, _OverlayMemory(memory, external))
        staged.queued_irqs = 0
        if reply.action in ("wait", "hold"):
            self.tasks.apply_boundary_inputs(external)
            self.host = staged
            return HostStep(reply.action, None, reply)
        if reply.action == "terminate":
            self.tasks.apply_boundary_inputs(external)
            self.host = staged
            self.tasks.stop(reply.detail["reason"])
            return HostStep("terminate", None, reply)
        if reply.action == "snapshot":
            self.tasks.apply_boundary_inputs(external)
            self.host = staged
            try:
                self.last_snapshot = copy.deepcopy(self.payload(include_capture=False))
            except MemoryError:
                self.host.snapshot_point = None
                self.host.snapshot_status = {"status": "failed", "reason": "memory copy failed"}
                result = self.tasks.resume_host(Value("i32", -16), max_steps=0)
                failed = HostReply("return", Value("i32", -16), detail=self.host.snapshot_status)
                return HostStep("snapshot_failed", result, failed)
            if staged.snapshot_point["commit"]:
                return HostStep("hold", None, reply)
            staged.stop_at_next_suspend = staged.snapshot_point["stop"]
            reply = HostReply("return", Value("i32", 0), detail={"snapshot_resume": True})
        if reply.action == "switch":
            result = self.tasks.switch(memory_inputs=external, max_steps=0)
        else:
            result = self.tasks.resume_host(
                reply.result, memory_inputs=external + reply.writes, max_steps=0
            )
        if reply.detail and reply.detail.get("snapshot_resume"):
            staged.snapshot_status = (
                {"status": "completed"}
                if staged.snapshot_status.get("status") != "failed"
                else staged.snapshot_status
            )
            staged.snapshot_point = None
        self.host = staged
        if reply.action == "yield" or max_steps == 0:
            return HostStep(reply.action, result, reply)
        finished = self._after_execution(self.tasks.resume(max_steps))
        finished.reply = reply
        return finished

    @_serialized
    def complete_snapshot(self, *, committed, decision=None, max_steps=10_000):
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        point = self.host.snapshot_point
        if point is None or point["mode"] not in ("commit", "held"):
            raise RuntimeError("there is no pending snapshot commit")
        if type(committed) is not bool or decision not in (None, "continue", "stop"):
            raise ValueError("invalid snapshot commit outcome")
        if point["mode"] == "held" and not committed:
            raise ValueError("commit already completed; resolve the hold with stop or continue")
        if decision is not None and not point["hold"]:
            raise ValueError("a hold decision requires a held snapshot")
        if not committed:
            self.host.snapshot_status = {"status": "failed", "reason": "commit failed"}
            point["mode"] = "resume"
            return self.handle(max_steps=max_steps)
        if point["hold"] and decision is None:
            point["mode"] = "held"
            self.host.snapshot_status = {"status": "committed_and_held"}
            return HostStep("hold", None)
        if point["hold"] and decision == "continue":
            point["mode"] = "resume"
            return self.handle(max_steps=max_steps)
        self.host.snapshot_status = {"status": "completed"}
        self.host.snapshot_point = None
        self.tasks.stop("stopped after a snapshot")
        return HostStep("terminate", None)

    @_serialized
    def payload(self, *, include_capture=True):
        return {
            "format": "neural-vm-unkernel-workspace-v1",
            "tasks": task_workspace_payload(self.tasks),
            "host": self.host.payload(),
            "irq_address": self.irq_address,
            "snapshot_capture": self.last_snapshot if include_capture else None,
        }

    @_serialized
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.payload(), path)

    @classmethod
    def from_payload(cls, model, payload, *, runner=None):
        if (
            not isinstance(payload, dict)
            or set(payload) != {"format", "tasks", "host", "irq_address", "snapshot_capture"}
            or payload["format"] != "neural-vm-unkernel-workspace-v1"
        ):
            raise ValueError("invalid unkernel workspace snapshot")
        runtime = cls(
            task_workspace_from_payload(model, payload["tasks"], runner=runner),
            UnkernelHost.from_payload(payload["host"]),
            irq_address=payload["irq_address"],
        )
        capture = payload["snapshot_capture"]
        if capture is not None:
            if not isinstance(capture, dict) or capture.get("snapshot_capture") is not None:
                raise ValueError("recursive snapshot capture is invalid")
            cls.from_payload(model, capture, runner=runner)
            runtime.last_snapshot = copy.deepcopy(capture)
        return runtime

    @classmethod
    def load(cls, model, path, *, runner=None):
        return cls.from_payload(
            model, torch.load(path, map_location="cpu", weights_only=True), runner=runner
        )
