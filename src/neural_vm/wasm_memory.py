"""Full-page recurrent memory using frozen address decoders and neural gates.

Guest addresses remain bit tensors. Affine/ReLU equality decoders select all
65,536 byte locations in parallel; no Python integer address indexes memory.
The host-facing byte codecs are only for initialization and final inspection.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import Circuit, CompiledCircuit, weight_statistics
from neural_vm.wasm_neural import FETCH_WIDTH, HALTED, OPCODE_COUNT, SP, STACK, STATE_WIDTH, _add
from neural_vm.wasm_types import MEMORY_BYTES, STACK_CAPACITY, WORD_BITS, Op

LOAD_CODES = (Op.LOAD, Op.LOAD8_S, Op.LOAD8_U, Op.LOAD16_S, Op.LOAD16_U)
STORE_CODES = (Op.STORE, Op.STORE8, Op.STORE16)
ADDRESS_BITS = 16
ADDRESS_LANES = 4
CONTROL_ADDRESSES = slice(0, 64)
CONTROL_WRITE_FLAGS = slice(64, 68)
CONTROL_WRITE_BITS = slice(68, 100)
CONTROL_LOAD_FLAGS = slice(100, 105)
CONTROL_FAULT = 105
CONTROL_WIDTH = 106


def build_memory_control() -> CompiledCircuit:
    """Compute effective addresses, whole-access bounds and operation enables."""
    graph = Circuit(STATE_WIDTH + FETCH_WIDTH)
    op = [graph.snap(STATE_WIDTH + i) for i in range(OPCODE_COUNT)]
    immediate = [graph.snap(STATE_WIDTH + OPCODE_COUNT + i) for i in range(WORD_BITS)]
    depths = [graph.equal(list(range(SP.start, SP.stop)), i) for i in range(STACK_CAPACITY + 1)]
    stack = [
        list(range(STACK.start + WORD_BITS * i, STACK.start + WORD_BITS * (i + 1)))
        for i in range(STACK_CAPACITY)
    ]
    top = graph.mux(depths[1:], stack)
    second = graph.mux(depths[2:], stack[:-1])
    loading = graph.or_(*[op[code] for code in LOAD_CODES])
    storing = graph.or_(*[op[code] for code in STORE_CODES])
    load_ready = graph.and_(loading, graph.not_(depths[0]))
    store_ready = graph.and_(storing, graph.not_(graph.or_(depths[0], depths[1])))
    attempt = graph.and_(graph.not_(HALTED), graph.or_(load_ready, store_ready))
    base = [graph.select(storing, b, a) for a, b in zip(top, second, strict=True)]

    # A u32 base plus u32 offset needs 33 bits. Two extra high bits also keep
    # the last byte of a four-byte access from wrapping that 33-bit sum.
    effective, _ = _add(graph, base + [graph.zero] * 2, immediate + [graph.zero] * 2)
    addresses = [
        _add(graph, effective, graph.constant(lane, 34))[0] for lane in range(ADDRESS_LANES)
    ]
    wide = graph.or_(op[Op.LOAD], op[Op.STORE])
    half_or_wide = graph.or_(wide, op[Op.LOAD16_S], op[Op.LOAD16_U], op[Op.STORE16])
    required = [graph.or_(loading, storing), half_or_wide, wide, wide]
    out_of_bounds = graph.or_(
        *[
            graph.and_(needed, graph.or_(*address[ADDRESS_BITS:]))
            for needed, address in zip(required, addresses, strict=True)
        ]
    )
    fault = graph.and_(attempt, out_of_bounds)
    allowed = graph.and_(attempt, graph.not_(out_of_bounds))
    write_flags = [graph.and_(allowed, storing, needed) for needed in required]
    read_flags = [graph.and_(allowed, op[code]) for code in LOAD_CODES]
    return graph.compile(
        [bit for address in addresses for bit in address[:ADDRESS_BITS]]
        + write_flags
        + top
        + read_flags
        + [fault]
    )


def build_load_extension() -> CompiledCircuit:
    """Assemble little-endian lanes and extend narrow loads to 32 bits."""
    graph = Circuit(len(LOAD_CODES) + WORD_BITS)
    flags = list(range(len(LOAD_CODES)))
    word = list(range(len(LOAD_CODES), len(LOAD_CODES) + WORD_BITS))
    rows = [
        word,
        word[:8] + [word[7]] * 24,
        word[:8] + [graph.zero] * 24,
        word[:16] + [word[15]] * 16,
        word[:16] + [graph.zero] * 16,
    ]
    return graph.compile(graph.mux(flags, rows))


def _validate_decoder(tensor: torch.Tensor, shape: tuple[int, ...]) -> None:
    if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
        raise ValueError("Invalid memory address-decoder shape")
    if (
        tensor.layout != torch.strided
        or tensor.dtype != torch.float64
        or tensor.device.type != "cpu"
    ):
        raise ValueError("Memory address decoder requires dense CPU FP64 weights")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("Memory address decoder weights must be finite")


class NeuralMemory(nn.Module):
    """One fixed full-page memory step, returning loaded bits, trap, and memory."""

    def __init__(
        self,
        control: CompiledCircuit | None = None,
        extension: CompiledCircuit | None = None,
        decoder_weight: torch.Tensor | None = None,
        decoder_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        self.control = build_memory_control() if control is None else control
        self.extension = build_load_extension() if extension is None else extension
        if (
            self.control.input_width != STATE_WIDTH + FETCH_WIDTH
            or self.control.readout.shape[0] != CONTROL_WIDTH
        ):
            raise ValueError("Invalid memory-control circuit dimensions")
        if (
            self.extension.input_width != len(LOAD_CODES) + WORD_BITS
            or self.extension.readout.shape[0] != WORD_BITS
        ):
            raise ValueError("Invalid memory load-extension circuit dimensions")
        if decoder_weight is None and decoder_bias is None:
            bits = torch.tensor(
                [[(address >> bit) & 1 for bit in range(8)] for address in range(256)],
                dtype=torch.float64,
            )
            decoder_weight = 2 * bits - 1
            decoder_bias = 1 - bits.sum(dim=-1)
        _validate_decoder(decoder_weight, (256, 8))
        _validate_decoder(decoder_bias, (256,))
        self.decoder_weight = nn.Parameter(decoder_weight, requires_grad=False)
        self.decoder_bias = nn.Parameter(decoder_bias, requires_grad=False)

    def forward(
        self, core: torch.Tensor, fetched: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        control = self.control(torch.cat((core, fetched), dim=-1))
        addresses = control[:, CONTROL_ADDRESSES].reshape(-1, ADDRESS_LANES, ADDRESS_BITS)
        low = F.relu(F.linear(addresses[:, :, :8], self.decoder_weight, self.decoder_bias))
        high = F.relu(F.linear(addresses[:, :, 8:], self.decoder_weight, self.decoder_bias))
        # High-byte-major order corresponds exactly to byte positions 0..65535.
        selectors = F.relu(high.unsqueeze(-1) + low.unsqueeze(-2) - 1).flatten(start_dim=-2)
        read_lanes = torch.bmm(selectors, memory)
        loaded = self.extension(
            torch.cat((control[:, CONTROL_LOAD_FLAGS], read_lanes.flatten(start_dim=1)), dim=-1)
        )
        write_flags = control[:, CONTROL_WRITE_FLAGS].unsqueeze(-1)
        writes = F.relu(selectors + write_flags - 1)
        write_lanes = control[:, CONTROL_WRITE_BITS].reshape(-1, ADDRESS_LANES, 8)
        replacement = torch.bmm(writes.transpose(1, 2), write_lanes)
        touched = writes.sum(dim=1).unsqueeze(-1)
        updated = F.relu(memory - touched) + replacement
        return loaded, control[:, CONTROL_FAULT : CONTROL_FAULT + 1], updated

    def statistics(self) -> dict[str, object]:
        return {
            **weight_statistics(self),
            "memory_bytes": MEMORY_BYTES,
            "memory_state_bits": MEMORY_BYTES * 8,
            "memory_tensor_bytes": MEMORY_BYTES * 8 * 8,
            "address_bits": ADDRESS_BITS,
            "access_lanes": ADDRESS_LANES,
            "control_residual_width": self.control.residual_width,
            "control_layers": len(self.control.layers),
            "dtype": "float64",
            "device": "cpu",
        }

    def tensor_payload(self) -> dict:
        """Return existing compiled tensors; no source expressions or bytecode."""
        return {
            "control": _circuit_payload(self.control),
            "extension": _circuit_payload(self.extension),
            "decoder_weight": self.decoder_weight.detach(),
            "decoder_bias": self.decoder_bias.detach(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping) -> NeuralMemory:
        payload = _fields(payload, {"control", "extension", "decoder_weight", "decoder_bias"})
        return cls(
            control=_restore_circuit(payload["control"]),
            extension=_restore_circuit(payload["extension"]),
            decoder_weight=payload["decoder_weight"],
            decoder_bias=payload["decoder_bias"],
        ).eval()


def _fields(value: object, fields: set[str]) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError("Invalid neural memory checkpoint fields")
    return value


def _circuit_payload(circuit: CompiledCircuit) -> dict:
    return {
        "input_width": circuit.input_width,
        "readout": circuit.readout.detach(),
        "layers": [
            {
                "incoming": layer.incoming.detach(),
                "bias": layer.bias.detach(),
                "outgoing": layer.outgoing.detach(),
            }
            for layer in circuit.layers
        ],
    }


def _restore_circuit(payload: Mapping) -> CompiledCircuit:
    payload = _fields(payload, {"input_width", "readout", "layers"})
    if not isinstance(payload["layers"], list):
        raise ValueError("Memory circuit layers must be a list")
    layers = []
    for layer in payload["layers"]:
        layer = _fields(layer, {"incoming", "bias", "outgoing"})
        layers.append((layer["incoming"], layer["bias"], layer["outgoing"]))
    return CompiledCircuit.from_tensors(payload["input_width"], layers, payload["readout"])


def encode_memory(data: bytes | bytearray) -> torch.Tensor:
    """Initialize a full-page bit tensor from host bytes before guest execution."""
    if not isinstance(data, (bytes, bytearray)) or len(data) != MEMORY_BYTES:
        raise ValueError(f"Memory image must contain exactly {MEMORY_BYTES} bytes")
    values = torch.tensor(list(data), dtype=torch.int64)
    return ((values.unsqueeze(-1) >> torch.arange(8)) & 1).to(torch.float64).unsqueeze(0)


def decode_memory(memory: torch.Tensor) -> bytes:
    """Read a final bit tensor as bytes; never used to provide a neural next state."""
    if tuple(memory.shape) != (1, MEMORY_BYTES, 8) or not bool(
        torch.all((memory == 0) | (memory == 1))
    ):
        raise ValueError(f"Expected exactly binary memory of shape (1, {MEMORY_BYTES}, 8)")
    byte_values = memory[0] @ memory.new_tensor([1, 2, 4, 8, 16, 32, 64, 128])
    return byte_values.to(torch.uint8).cpu().numpy().tobytes()
