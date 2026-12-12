"""Component probes for compact, exact neural memory and program lookup.

These modules are experiments, not replacements for the integrated Wasm CPU.
Guest addresses remain tensors throughout. All selection and byte unpacking use
fixed affine/ReLU circuits and dense contractions, never Python address routing.
The compact representation reduces storage but retains O(N) access work.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _frozen(value):
    return nn.Parameter(torch.as_tensor(value, dtype=torch.float64), requires_grad=False)


def _capacity_bits(capacity):
    if type(capacity) is not int or capacity < 4 or capacity & (capacity - 1):
        raise ValueError("capacity must be a power of two of at least four")
    if capacity > 1 << 24:
        raise ValueError("this bounded probe supports at most 2**24 positions")
    return capacity.bit_length() - 1


class BinaryCodec(nn.Module):
    """Exact scalar/bit conversion for nonnegative integral FP64 inputs.

    A threshold at integer T is ReLU(x - T + 1) - ReLU(x - T).
    Greedy fixed thresholds recover each bit without floor, casts or lookups.
    Inputs must lie in 0..2**width-1. Codecs are internal neural components;
    callers validate externally supplied data at the experiment boundary.
    """

    def __init__(self, width):
        super().__init__()
        if type(width) is not int or not 1 <= width <= 33:
            raise ValueError("codec width must be in 1..33")
        self.width = width
        self.powers = _frozen([2**bit for bit in range(width)])

    def pack(self, bits):
        return F.linear(bits, self.powers.unsqueeze(0)).squeeze(-1)

    def unpack(self, values):
        remaining = values
        bits = []
        for index in reversed(range(self.width)):
            power = self.powers[index]
            bit = F.relu(remaining - power + 1) - F.relu(remaining - power)
            bits.append(bit)
            remaining = remaining - bit * power
        return torch.stack(list(reversed(bits)), dim=-1)


class FactorizedAddress(nn.Module):
    """Two frozen affine/ReLU decoders, each addressing roughly sqrt(N)."""

    def __init__(self, capacity):
        super().__init__()
        self.bits = _capacity_bits(capacity)
        self.low_bits = self.bits // 2
        self.high_bits = self.bits - self.low_bits
        self.columns = 1 << self.low_bits
        self.rows = 1 << self.high_bits
        for prefix, count, bits in (
            ("low", self.columns, self.low_bits),
            ("high", self.rows, self.high_bits),
        ):
            patterns = torch.tensor(
                [[(position >> bit) & 1 for bit in range(bits)] for position in range(count)],
                dtype=torch.float64,
            )
            setattr(self, f"{prefix}_weight", _frozen(2 * patterns - 1))
            setattr(self, f"{prefix}_bias", _frozen(1 - patterns.sum(dim=-1)))

    def forward(self, bits):
        low = F.relu(F.linear(bits[..., : self.low_bits], self.low_weight, self.low_bias))
        high = F.relu(F.linear(bits[..., self.low_bits :], self.high_weight, self.high_bias))
        return high, low


class _MemoryAddress(nn.Module):
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity
        self.decoder = FactorizedAddress(capacity)
        self.base_codec = BinaryCodec(32)
        self.address_codec = BinaryCodec(33)
        self.lanes = _frozen([0, 1, 2, 3])

    def forward(self, address_bits, lane_mask):
        # A u32 base plus three is exactly representable and cannot wrap FP64.
        address = self.base_codec.pack(address_bits).unsqueeze(-1) + self.lanes
        bits = self.address_codec.unpack(address)
        upper = bits[..., self.decoder.bits :].sum(dim=-1)
        bad = F.relu(upper) - F.relu(upper - 1)
        active_bad = F.relu(bad + lane_mask - 1).sum(dim=-1, keepdim=True)
        fault = F.relu(active_bad) - F.relu(active_bad - 1)
        high, low = self.decoder(bits[..., : self.decoder.bits])
        allowed = F.relu(lane_mask - fault)
        return high, F.relu(low + allowed.unsqueeze(-1) - 1), fault


class PackedByteMemory(nn.Module):
    """One FP64 scalar per byte, with four-lane whole-access bounds checking.

    memory: (batch, rows, columns), bytes represented exactly as 0..255.
    address_bits: (batch, 32), little-endian bit vector of unsigned base.
    value_bits: (batch, 32), little-endian four-byte store value.
    lane_mask: (batch, 4), prefix mask for width 1, 2 or 4.
    write: (batch, 1), zero for load or one for store.

    Returns four little-endian read-byte bit vectors, fault, and the next raw
    memory tensor. Inactive/faulted reads are zero. Any out-of-bounds active lane
    suppresses every write. Reads describe pre-write memory for either operation.
    This component has no Wasm immediate offset or signed-load extension; those
    operations still require the integrated CPU's instruction/control circuitry.
    """

    def __init__(self, capacity):
        super().__init__()
        self.address = _MemoryAddress(capacity)
        self.bytes = BinaryCodec(8)

    def forward(self, memory, address_bits, value_bits, lane_mask, write):
        high, low, fault = self.address(address_bits, lane_mask)
        columns = torch.bmm(memory, low.transpose(1, 2))
        read = (columns.transpose(1, 2) * high).sum(dim=-1)
        values = self.bytes.pack(value_bits.reshape(-1, 4, 8))
        write_low = F.relu(low + write.unsqueeze(-1) - 1)
        delta = high * (values - read).unsqueeze(-1)
        updated = memory + torch.bmm(delta.transpose(1, 2), write_low)
        return self.bytes.unpack(read), fault, updated

    def encode(self, data: bytes):
        if not isinstance(data, bytes) or len(data) != self.address.capacity:
            raise ValueError("memory image must match the configured capacity")
        return torch.tensor(list(data), dtype=torch.float64).reshape(
            1, self.address.decoder.rows, self.address.decoder.columns
        )


class BitPlaneMemory(nn.Module):
    """Matched bit-plane baseline with the same addressing and operation contract.

    This copies the integrated memory module's full-selector read/write layout,
    but omits CPU opcode decoding and sign extension in BOTH benchmark variants.
    memory has shape (batch, capacity, 8), eight FP64 values per guest byte.
    """

    def __init__(self, capacity):
        super().__init__()
        self.address = _MemoryAddress(capacity)

    def forward(self, memory, address_bits, value_bits, lane_mask, write):
        high, low, fault = self.address(address_bits, lane_mask)
        selectors = F.relu(high.unsqueeze(-1) + low.unsqueeze(-2) - 1).flatten(start_dim=-2)
        read = torch.bmm(selectors, memory)
        writes = F.relu(selectors + write.unsqueeze(-1) - 1)
        replacement = torch.bmm(writes.transpose(1, 2), value_bits.reshape(-1, 4, 8))
        touched = writes.sum(dim=1).unsqueeze(-1)
        updated = F.relu(memory - touched) + replacement
        return read, fault, updated

    def encode(self, data: bytes):
        if not isinstance(data, bytes) or len(data) != self.address.capacity:
            raise ValueError("memory image must match the configured capacity")
        values = torch.tensor(list(data), dtype=torch.int64)
        return ((values[:, None] >> torch.arange(8)) & 1).to(torch.float64).unsqueeze(0)


def _program(bits):
    if (
        not isinstance(bits, torch.Tensor)
        or bits.dtype != torch.float64
        or bits.device.type != "cpu"
        or bits.ndim != 2
        or bits.shape[1] < 8
        or bits.shape[1] % 8
        or not bool(torch.all((bits == 0) | (bits == 1)))
    ):
        raise ValueError("program must be a CPU FP64 bit matrix with a byte-aligned width")
    _capacity_bits(bits.shape[0])
    return bits.detach().clone()


class FactorizedProgramFetch(nn.Module):
    """Frozen packed program weights, read through factorized neural selectors.

    Packed immutable program rows use one scalar per byte rather than per bit.
    The operation still scans all program coefficients; no sublinear claim.
    """

    def __init__(self, program_bits):
        super().__init__()
        program = _program(program_bits)
        self.decoder = FactorizedAddress(program.shape[0])
        self.bytes = BinaryCodec(8)
        self.program = _frozen(
            self.bytes.pack(program.reshape(program.shape[0], -1, 8))
            .reshape(self.decoder.rows, self.decoder.columns, -1)
            .permute(1, 0, 2)
            .contiguous()
        )

    def forward(self, address_bits):
        high, low = self.decoder(address_bits)
        columns = F.linear(low, self.program.flatten(start_dim=1).T).reshape(
            -1, self.decoder.rows, self.program.shape[-1]
        )
        packed = torch.bmm(high.unsqueeze(1), columns).squeeze(1)
        return self.bytes.unpack(packed).flatten(start_dim=1)


class AttentionProgramFetch(nn.Module):
    """Size-generalized baseline matching the integrated full attention fetch."""

    def __init__(self, program_bits):
        super().__init__()
        program = _program(program_bits)
        width = _capacity_bits(program.shape[0])
        address = torch.tensor(
            [[(position >> bit) & 1 for bit in range(width)] for position in range(len(program))],
            dtype=torch.float64,
        )
        signed = 2 * address - 1
        self.address_weight = _frozen(64 * signed)
        self.address_bias = _frozen(-32 * signed.sum(dim=-1))
        self.program = _frozen(program.T)

    def forward(self, address_bits):
        scores = F.linear(address_bits, self.address_weight, self.address_bias)
        return F.linear(torch.softmax(scores, dim=-1), self.program)


def bits(value: int, width: int):
    """Host boundary codec used by tests and benchmark inputs, never by forward."""
    return torch.tensor([[(value >> bit) & 1 for bit in range(width)]], dtype=torch.float64)
