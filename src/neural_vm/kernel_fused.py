"""Batch-one fused CPU inference for compact, frozen PyTorch models.

The native entry point is a fixed tensor kernel compiled from packaged source.
Only the saved tensor coefficients and connection indices vary between programs.
All state is cloned once per budget and remains in FP64 PyTorch tensors.
"""

import ctypes as ct
import functools
import subprocess
import sys
import tempfile
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock, get_ident, local

import numpy as np
import torch

from neural_vm.compact_circuit import CompactCircuit
from neural_vm.kernel_bounds import binary_wires
from neural_vm.kernel_checkpoint import model_fingerprint
from neural_vm.kernel_execution import run_kernel_state, validate_state
from neural_vm.kernel_neural import NeuralState
from neural_vm.kernel_packed_table import PackedFrozenTable

_int = ct.c_int
_ptr = ct.c_void_p


class _Graph(ct.Structure):
    _fields_ = [(name, _int) for name in ("inputs", "nodes", "outputs")] + [
        (name, _ptr) for name in ("offsets", "indices", "weights", "bias")
    ]


class _Expert(ct.Structure):
    _fields_ = [("network", _Graph), ("key", ct.c_double), ("binary", _int), ("width", _int)]


class _Bank(ct.Structure):
    _fields_ = [("count", _int), ("size", _int), ("experts", ct.POINTER(_Expert))]


class _Table(ct.Structure):
    _fields_ = [(name, _int) for name in ("bits", "width", "prefix", "field")] + [("values", _ptr)]


class _Weights(ct.Structure):
    _fields_ = (
        [
            (name, _int)
            for name in (
                "depth",
                "stack",
                "locals",
                "globals",
                "rows",
                "columns",
                "pages",
                "scratch",
            )
        ]
        + [(name, _Table) for name in ("program", "functions", "indirect", "branch")]
        + [(name, _Graph) for name in ("transition", "request", "route")]
        + [("floating", _Bank), ("integer", _Bank)]
        + [("binary", _ptr)]
    )


class _State(ct.Structure):
    _fields_ = [(name, _ptr) for name in ("control", "stack", "frames", "locals", "globals", "ram")]


@functools.lru_cache(maxsize=1)
def _load():
    # Keep compilation outside inference. No strings, paths or instructions
    # from a loaded checkpoint are used as source code or compiler arguments.
    with tempfile.TemporaryDirectory(prefix="neural-vm-") as directory:
        library = Path(directory) / "forward.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("fused.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        native = ct.CDLL(str(library))
        native.neural_integral.argtypes = [_ptr, ct.c_size_t, ct.c_double]
        native.neural_integral.restype = _int
        native.neural_cache.argtypes = [ct.POINTER(_Weights), _int]
        native.neural_cache.restype = _ptr
        native.neural_release.argtypes = [_ptr]
        native.neural_release.restype = None
        forward = native.neural_run
        forward.argtypes = [
            ct.POINTER(_Weights),
            _ptr,
            ct.POINTER(_State),
            ct.c_int64,
            _ptr,
            ct.POINTER(ct.c_int64),
            _int,
            _int,
        ]
        forward.restype = ct.c_int64
        return native


def _check(condition, detail):
    if not condition:
        raise ValueError(f"unsupported fused tensor layout: {detail}")


def _canonical(actual, expected):
    _check(torch.equal(actual, torch.as_tensor(expected, dtype=torch.float64)), "selector weights")


def _selector(decoder):
    _check(2 <= decoder.bits <= 24, "factorized address width")
    for name, bits in (("low", decoder.bits // 2), ("high", decoder.bits - decoder.bits // 2)):
        patterns = ((torch.arange(1 << bits)[:, None] >> torch.arange(bits)) & 1).double()
        _canonical(getattr(decoder, name + "_weight"), patterns * 2 - 1)
        _canonical(getattr(decoder, name + "_bias"), 1 - patterns.sum(dim=1))


class _Plan:
    """Resolve compact survivor aliases and own the immutable kernel buffers."""

    def __init__(self, model):
        self.buffers = []
        self.scratch = 0
        limits = model.limits
        depth, stack_size, local_count = (
            limits.call_depth,
            limits.operand_values,
            limits.locals_per_frame,
        )
        g = model.initial_globals.shape[0]
        _check(model.initial_globals.shape == (g, 66), "global word width")
        _check(
            0 < min(depth, stack_size, local_count, g)
            and max(depth, stack_size, local_count, g) <= 1 << 20,
            "state dimensions",
        )
        for selector, size in (
            (model.frame_address, depth),
            (model.stack_address, stack_size),
            (model.local_address, local_count),
            (model.global_address, g),
        ):
            _canonical(selector.positions, torch.arange(1, size + 1))
        _canonical(model.imm_codec.powers, [2**b for b in range(32)])
        _canonical(model.local_positions, torch.arange(local_count))
        program = self.table(model.program, 68)
        functions = self.table(model.functions, 4 + 2 * local_count)
        rows = columns = pages = 0
        request, route, indirect, branch = _Graph(), _Graph(), _Table(), _Table()
        if model.memory_module is not None:
            from neural_vm.fused_memory import validate_packed_memory

            validate_packed_memory(model.memory_module)
            layout = model.memory_module.layout
            rows, columns, pages = layout.rows, layout.columns, layout.maximum_pages
            request = self.graph(model.memory_request, 280, 237)
        if model.routing is not None:
            route = self.graph(model.routing, 134, 4)
            indirect = self.table(model.indirect_table, 2)
            branch = self.table(model.branch_targets, 2)
        floating = self.bank(model.float_experts, 64)
        integer = self.bank(model.integer_experts, 66)
        inputs = (
            14
            + 68
            + 3
            + 2 * (4 + 2 * local_count)
            + 5 * 66
            + (129 if rows else 0)
            + (6 if route.outputs else 0)
        )
        # Input bounds are guarded in the native kernel, before using any
        # proof. The first columns contain mixed scalar and bit metadata.
        width = inputs + floating.size + integer.size
        upper = np.ones(width, dtype=bool)
        top = 14 + 68 + 3 + 2 * (4 + 2 * local_count)
        upper[:top] = False
        upper[15:79] = True
        # A branch has at most one result, as does each function in this
        # profile. Certify the actual input values in the native kernel
        # before reusing a reduced graph, even on a restored checkpoint.
        upper[80:82] = True  # instruction trim and result arity
        metadata = 4 + 2 * local_count
        upper[85 + 2] = upper[85 + metadata + 2] = True
        if route.outputs:
            routing_start = top + 5 * 66 + (129 if rows else 0)
            upper[routing_start : routing_start + 6] = False
        transition = self.graph(model.transition, width, 89, input_bits=upper)
        self.weights = _Weights(
            depth,
            stack_size,
            local_count,
            g,
            rows,
            columns,
            pages,
            self.scratch,
            program,
            functions,
            indirect,
            branch,
            transition,
            request,
            route,
            floating,
            integer,
            self.binary,
        )

    def ptr(self, array, dtype):
        # Private contiguous arrays keep the prepared plan valid even if the
        # caller subsequently replaces the module's parameters.
        data = np.array(array, dtype=dtype, order="C", copy=True)
        self.buffers.append(data)
        return data.ctypes.data

    def table(self, table, expected):
        if isinstance(table, PackedFrozenTable):
            prefix, field = table.bit_start, table.bit_count
            _canonical(table.word.powers, [2**b for b in range(32)])
            table = table.table
        else:
            prefix, field = expected, 0
        decoder = table.decoder
        _selector(decoder)
        _canonical(table.codec.powers, [2**b for b in range(decoder.bits)])
        width = expected - field + (field + 31) // 32
        _check(
            0 <= prefix <= prefix + field <= expected
            and table.values.shape
            == (1 << (decoder.bits // 2), 1 << (decoder.bits - decoder.bits // 2), width),
            "table shape",
        )
        return _Table(
            decoder.bits, width, prefix, field, self.ptr(table.values.numpy(), np.float64)
        )

    def graph(self, net, incoming, outgoing, *, input_bits=None):
        _check(isinstance(net, CompactCircuit), "requires compact circuits")
        _check((net.input_width, net.output_width) == (incoming, outgoing), "circuit dimensions")
        count = len(net.biases)
        self.scratch = max(self.scratch, incoming + count)
        _check(
            self.scratch < 2**31 and len(net.sources) + len(net.read_sources) < 2**31, "graph size"
        )
        # Assign an immutable tape position to each neuron. Remap local wire
        # indices once, then gather the same terms for each output row in the
        # original scatter order. No pruning based on any program input.
        live = net.input_wires.numpy()
        sources = net.sources.numpy()
        destinations = net.destinations.numpy()
        kept = net.keep_sources.numpy()
        columns = np.empty_like(sources)
        rows = np.empty_like(sources)
        for start, end, first, stop, k0, k1 in net.bounds:
            columns[start:end] = live[sources[start:end]]
            rows[start:end] = destinations[start:end] + first
            live = np.concatenate((live[kept[k0:k1]], np.arange(incoming + first, incoming + stop)))
        rows = np.concatenate((rows, net.read_destinations.numpy() + count))
        columns = np.concatenate((columns, live[net.read_sources.numpy()]))
        values = np.concatenate((net.coefficients.numpy(), net.read_coefficients.numpy()))
        _check(
            len(rows) == len(columns) == len(values)
            and np.all((rows >= 0) & (rows < count + outgoing))
            and np.all((columns >= 0) & (columns < incoming + np.minimum(rows, count))),
            "sparse connections",
        )
        offsets = np.concatenate(([0], np.cumsum(np.bincount(rows, minlength=count + outgoing))))
        order = np.argsort(rows, kind="stable")
        columns, values, biases = columns[order], values[order], net.biases.numpy()
        if input_bits is not None:
            proof = binary_wires(input_bits, offsets, columns, values, biases)
            self.binary = self.ptr(proof, np.uint8)
        return _Graph(
            incoming,
            count,
            outgoing,
            self.ptr(offsets, np.int32),
            self.ptr(columns, np.int32),
            self.ptr(values, np.float64),
            self.ptr(biases, np.float64),
        )

    def bank(self, bank, size):
        if bank is None:
            return _Bank()
        experts = (_Expert * len(bank.experts))()
        for i, expert in enumerate(bank.experts):
            net = expert.network
            width = expert.output_width if size == 64 else expert.width
            _check(
                type(expert.binary) is bool
                and 0 < net.input_width <= 64 * (1 + int(expert.binary))
                and (not expert.binary or net.input_width % 2 == 0)
                and 0 < width <= 64
                and 0 <= net.output_width - width <= size - 64,
                "expert width",
            )
            experts[i] = _Expert(
                self.graph(net, net.input_width, net.output_width),
                float(expert.opcode),
                int(expert.binary),
                width,
            )
        self.buffers.append(experts)
        return _Bank(len(experts), size, experts)


class _StateBuffers:
    """Reclaim large clone allocations only after their last storage alias dies.

    The storage created by torch.from_numpy owns the *view*. Even if the
    original tensor is dropped, slices, detached tensors and external exports
    keep that storage alive. Only the independent allocation returns to this
    run's free list. Every checkout overwrites the entire allocation.
    """

    def __init__(self):
        self._free = {}

    @staticmethod
    def _release(queue_ref, allocation):
        queue = queue_ref()
        if queue is not None:
            queue.append(allocation)

    def _copy(self, source):
        if source.numel() < 32768:
            return source.clone(memory_format=torch.contiguous_format)
        queue = self._free.setdefault(source.shape, deque(maxlen=3))
        allocation = queue.pop() if queue else np.empty(source.shape, dtype=np.float64)
        view = allocation.view()
        weakref.finalize(view, self._release, weakref.ref(queue), allocation).atexit = False
        return torch.from_numpy(view).copy_(source)

    def clone(self, state):
        return NeuralState(*(self._copy(x) for x in state.tensors()))


class FusedRunner:
    """CPU inference over frozen tensor weights with portable session boundaries."""

    def __init__(
        self, model, *, prune=True, cache=True, fused_checks=True, specialize=True, buffers=True
    ):
        self._prune = prune
        self.model_sha256 = model_fingerprint(model)
        self._plan = _Plan(model)
        self._native = _load()
        self._forward = self._native.neural_run
        self._cache = None
        self._native_lock = Lock()
        self._specialize = bool(specialize)
        if cache:
            self._cache = self._native.neural_cache(ct.byref(self._plan.weights), self._specialize)
            if not self._cache:
                raise MemoryError("failed to allocate frozen graph cache")
            # The cache contains references into this immutable plan. Shallow
            # copies of the runner share the plan and its native lock.
            weakref.finalize(self._plan, self._native.neural_release, self._cache)
        self._fused_checks = fused_checks
        self._buffers = buffers
        self._lease = Lock()
        self._local = local()

    def _integral(self, tensor, maximum=sys.float_info.max):
        # Called only for shape-checked, strided CPU FP64 tensors. Leave views
        # that require materialization to the ordinary PyTorch predicates.
        return (
            tensor.is_contiguous()
            and not tensor.is_neg()
            and tensor.data_ptr() % ct.alignment(ct.c_double) == 0
            and bool(self._native.neural_integral(tensor.data_ptr(), tensor.numel(), maximum))
        )

    @contextmanager
    def verified_run(self, session):
        """Group internal device boundaries of one exclusive driver invocation.

        Check the entire model before and after the call. Between those checks
        guard tensor identity and PyTorch version counters. The native plan owns
        its own immutable copy of the network. The CLI supplies no third-party
        callbacks in this scope. Snapshots happen outside it.
        """
        if session.runner is not self or not self._lease.acquire(blocking=False):
            raise RuntimeError("runner must be exclusively bound to this session")
        try:
            with session._driver_access(), self._verified(session):
                yield
        finally:
            self._lease.release()

    @contextmanager
    def _verified(self, session):
        model = session.model
        if (
            session.model_sha256 != self.model_sha256
            or model_fingerprint(model) != self.model_sha256
        ):
            raise ValueError("driver model weights or metadata changed")
        if session.state is not None:
            validate_state(model, session.state)

        def versions():
            return tuple(
                (id(t), t._version)
                for tensors in (model.parameters(), model.buffers())
                for t in tensors
            )

        expected = versions()
        owner = get_ident()

        def identity(current):
            if get_ident() != owner:
                raise RuntimeError("session is executing on another thread")
            if current is not model or versions() != expected:
                raise ValueError("driver model weights or metadata changed")
            return self.model_sha256

        self._local.active = session
        original_identity = session._identity
        session._identity = identity
        original_validator = session._validate_state
        original_clone = session._clone_state
        if self._buffers:
            session._clone_state = _StateBuffers().clone
        if self._fused_checks:
            session._validate_state = functools.partial(validate_state, _integral=self._integral)
        try:
            yield
        finally:
            del self._local.active
            session._identity = original_identity
            session._validate_state = original_validator
            session._clone_state = original_clone
            if model_fingerprint(model) != self.model_sha256:
                raise ValueError("driver model weights or metadata changed")
            if session.state is not None:
                validate_state(model, session.state)

    @torch.inference_mode()
    def __call__(self, model, state, max_steps):
        if type(max_steps) is not int or not 0 <= max_steps < 2**63:
            raise ValueError("max_steps must be a nonnegative signed 64-bit integer")
        active = getattr(self._local, "active", None)
        identity = model_fingerprint if active is None else active._identity
        if identity(model) != self.model_sha256:
            raise ValueError("fused runner model weights or metadata changed")
        if active is None:
            validate_state(model, state)
        else:
            # Validate the native ABI even for internal, already-verified states.
            w = self._plan.weights
            shapes = [
                (1, 14),
                (1, w.stack, 66),
                (1, w.depth, 3),
                (1, w.depth, w.locals, 66),
                (1, w.globals, 66),
            ]
            if w.rows:
                shapes.append((1, w.rows + 1, w.columns))
            for value, shape in zip(state.tensors(), shapes, strict=True):
                _check(
                    value.dtype == torch.float64
                    and value.device.type == "cpu"
                    and value.layout == torch.strided
                    and value.shape == shape,
                    "state",
                )
        if max_steps == 0:
            return run_kernel_state(model, state, 0)
        return self._run(model, state, max_steps)

    def _run(self, model, state, max_steps):
        active = getattr(self._local, "active", None)
        if active is not None and self._buffers:
            result = active._clone_state(state)
        else:
            result = NeuralState(
                *(x.clone(memory_format=torch.contiguous_format) for x in state.tensors())
            )
        pointers = _State(*(x.data_ptr() for x in result.tensors()))
        # Bound host output storage even for large budgets.
        consumed = 0
        stdout = bytearray()
        while consumed < max_steps and result.control[0, 3].item() == 0:
            chunk = min(max_steps - consumed, 1 << 20)
            data = (ct.c_uint8 * chunk)()
            emitted = ct.c_int64()
            # ctypes releases the GIL. Serialize access to this plan's cache
            # even for independent calls outside an exclusive driver run.
            with self._native_lock:
                steps = self._forward(
                    ct.byref(self._plan.weights),
                    self._cache,
                    ct.byref(pointers),
                    chunk,
                    data,
                    ct.byref(emitted),
                    self._prune,
                    self._specialize,
                )
            if steps < 0:
                raise RuntimeError(f"frozen CPU tensor kernel failed ({steps})")
            consumed += steps
            stdout.extend(bytes(data[: emitted.value]))
        return replace(run_kernel_state(model, result, 0), steps=consumed, stdout=bytes(stdout))
