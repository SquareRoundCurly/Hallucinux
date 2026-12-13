"""Bounded full-page Wasm memory with exact neural eight-byte addressing.

Each guest byte occupies one FP64 scalar. A raw state has shape
``[batch, rows + 1, columns]``: a padded factorized byte table followed by one
header row. Header cell zero holds the current page count; other header cells
are zero. Allocation is fixed at construction, while ``grow`` exposes zeroed
pages up to the configured maximum. Padding is never a guest address.

``forward(memory, address_bits32, offset_bits32, value_bits64, lane_mask8,
write_flag, active_flag)`` returns pre-write read bits, a fault bit, and new raw
memory. Words are LSB first. A prefix lane mask selects 1/2/4/8 bytes; sign and
result-width extension belong to the controller. Inputs are exact binary FP64
tensors, with flags shaped [batch,1]. Base + memarg + lane is computed without
Wasm32 wrapping: its maximum is 2**33 + 5, exactly represented in FP64 and
decoded using 34 bits. Every active lane must be in the current logical memory;
otherwise all reads are zero and the whole write is suppressed atomically.

Address selection is fixed affine/ReLU decoding plus dense tensor contractions.
No guest address is extracted into Python, cast to an index, or used for host
opcode routing. Inactive requests preserve memory and cannot fault. They still
incur O(backing bytes) work and a functional output allocation; Boolean gating
does not make the dense contractions sparse or free.

``bulk(memory, destination_bits32, source_or_value_bits32, length_bits32,
copy_flag, active_flag)`` returns fault and next memory. It implements whole-
operation bounds, byte fills, and snapshot-based overlapping memory.copy.
Copy uses a fixed power-of-two permutation network over the padded table,
selected by tensor shift bits. Both modes and inactive requests execute that
O(N log N) path; this is a correctness component, not a cheap bulk fast path.

This component supports at most 1,024 Wasm pages (64 MiB), including non-power-
of-two declarations such as 175/768 pages. FP64 storage costs eight host bytes
per guest byte, plus padding and the header. Encoding/decoding bytes is explicitly
a host boundary operation, never part of forward/size/grow.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

PAGE_BYTES = 65536
MAX_BACKING_BYTES = 64 * 1024 * 1024


def _frozen(value):
    return nn.Parameter(torch.as_tensor(value, dtype=torch.float64), requires_grad=False)


def _bit(value):
    """Clamp a nonnegative integer tensor to a Boolean via two ReLUs."""
    return F.relu(value) - F.relu(value - 1)


class _Codec(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.powers = _frozen([2**bit for bit in range(width)])

    def pack(self, bits):
        return F.linear(bits, self.powers.unsqueeze(0)).squeeze(-1)

    def unpack(self, values):
        remaining = values
        result = []
        for index in reversed(range(self.width)):
            power = self.powers[index]
            bit = F.relu(remaining - power + 1) - F.relu(remaining - power)
            result.append(bit)
            remaining = remaining - bit * power
        return torch.stack(list(reversed(result)), dim=-1)


@dataclass(frozen=True)
class MemoryLayout:
    initial_pages: int
    maximum_pages: int
    backing_bytes: int

    @property
    def cell_bytes(self):
        return 1

    def __post_init__(self):
        if (
            type(self.initial_pages) is not int
            or type(self.maximum_pages) is not int
            or not 0 <= self.initial_pages <= self.maximum_pages <= 1024
        ):
            raise ValueError("memory requires 0 <= initial <= maximum <= 1024 pages")
        if (
            type(self.backing_bytes) is not int
            or self.backing_bytes < PAGE_BYTES
            or self.backing_bytes > MAX_BACKING_BYTES
            or self.backing_bytes & (self.backing_bytes - 1)
            or self.backing_bytes < self.maximum_pages * PAGE_BYTES
        ):
            raise ValueError("backing must be a power of two covering maximum pages, up to 64 MiB")

    @property
    def address_bits(self):
        return self.backing_bytes.bit_length() - 1

    @property
    def low_bits(self):
        return self.address_bits // 2

    @property
    def columns(self):
        return 1 << self.low_bits

    @property
    def rows(self):
        return 1 << (self.address_bits - self.low_bits)

    @property
    def state_shape(self):
        return self.rows + 1, self.columns

    @property
    def storage_bytes(self):
        return (self.rows + 1) * self.columns * 8


class _AddressDecoder(nn.Module):
    def __init__(self, layout):
        super().__init__()
        self.layout = layout
        for name, count, bits in (
            ("low", layout.columns, layout.low_bits),
            ("high", layout.rows, layout.address_bits - layout.low_bits),
        ):
            patterns = torch.tensor(
                [[(position >> bit) & 1 for bit in range(bits)] for position in range(count)],
                dtype=torch.float64,
            )
            setattr(self, name + "_weight", _frozen(2 * patterns - 1))
            setattr(self, name + "_bias", _frozen(1 - patterns.sum(dim=-1)))

    def forward(self, bits):
        low = F.relu(F.linear(bits[..., : self.layout.low_bits], self.low_weight, self.low_bias))
        high = F.relu(
            F.linear(
                bits[..., self.layout.low_bits : self.layout.address_bits],
                self.high_weight,
                self.high_bias,
            )
        )
        return high, low


class KernelMemory(nn.Module):
    FORMAT: ClassVar[str] = "neural-vm-kernel-memory-v1"

    def __init__(self, initial_pages, maximum_pages=None, backing_bytes=None):
        super().__init__()
        maximum_pages = initial_pages if maximum_pages is None else maximum_pages
        if backing_bytes is None:
            if type(maximum_pages) is not int or not 0 <= maximum_pages <= 1024:
                raise ValueError("maximum memory pages must be in 0..1024")
            backing_bytes = 1 << max(16, (maximum_pages * PAGE_BYTES - 1).bit_length())
        self.layout = MemoryLayout(initial_pages, maximum_pages, backing_bytes)
        self.word = _Codec(32)
        self.address = _Codec(34)
        self.byte = _Codec(8)
        self.decoder = _AddressDecoder(self.layout)
        self.lanes = _frozen(list(range(8)))
        self.header_position = _frozen([1] + [0] * (self.layout.columns - 1))
        self.row_positions = _frozen(torch.arange(self.layout.rows) * self.layout.columns)
        self.column_positions = _frozen(torch.arange(self.layout.columns))

    def _selectors(self, memory, address_bits, offset_bits, lane_mask, active):
        effective = (
            self.word.pack(address_bits).unsqueeze(-1)
            + self.word.pack(offset_bits).unsqueeze(-1)
            + self.lanes
        )
        limit = memory[:, self.layout.rows, :1] * PAGE_BYTES
        bad = _bit(effective - limit + 1)
        enabled = F.relu(lane_mask + active - 1)
        fault = _bit(F.relu(bad + enabled - 1).sum(dim=-1, keepdim=True))
        allowed = F.relu(enabled - fault)
        high, low = self.decoder(self.address.unpack(effective))
        return high, F.relu(low + allowed.unsqueeze(-1) - 1), fault

    def forward(
        self, memory, address_bits, offset_bits, value_bits, lane_mask, write_flag, active_flag
    ):
        high, low, fault = self._selectors(
            memory, address_bits, offset_bits, lane_mask, active_flag
        )
        table = memory[:, : self.layout.rows]
        columns = torch.bmm(table, low.transpose(1, 2))
        read = (columns.transpose(1, 2) * high).sum(dim=-1)
        values = self.byte.pack(value_bits.reshape(-1, 8, 8))
        write_low = F.relu(low + write_flag.unsqueeze(-1) - 1)
        delta = high * (values - read).unsqueeze(-1)
        updated = torch.baddbmm(table, delta.transpose(1, 2), write_low)
        state = torch.cat((updated, memory[:, self.layout.rows :]), dim=1)
        return self.byte.unpack(read).flatten(start_dim=1), fault, state

    def size(self, memory):
        """Return the current page count as [batch,32] bits, without touching bytes."""
        return self.word.unpack(memory[:, self.layout.rows, 0])

    def grow(self, memory, delta_bits, active_flag):
        """Return old-page bits (or -1) and new memory state.

        Inactive requests return zero result and preserve all state.
        Failure is a Wasm grow result, not a trap. Growth exposes preallocated
        zero bytes; state invariants guarantee inaccessible pages were unwritten.
        """
        old = memory[:, self.layout.rows, :1]
        delta = self.word.pack(delta_bits).unsqueeze(-1)
        rejected = _bit(old + delta - self.layout.maximum_pages)
        failure = F.relu(rejected + active_flag - 1)
        success = F.relu(active_flag - failure)
        next_pages = old + F.relu(delta - (1 - success) * (1 << 32))
        header = next_pages * self.header_position
        next_memory = torch.cat((memory[:, : self.layout.rows], header.unsqueeze(1)), dim=1)
        previous_bits = self.word.unpack(old.squeeze(-1))
        result = F.relu(previous_bits + success - 1) + failure
        return result, next_memory

    def bulk(
        self, memory, destination_bits, source_or_value_bits, length_bits, copy_flag, active_flag
    ):
        """Atomic memory.fill/copy; copy observes the complete pre-write snapshot.

        Inputs are [batch,32] word bits and [batch,1] flags. Zero length permits
        an address equal to current memory size, but not one beyond it. For
        fill, only the low byte of source_or_value matters. No start/end address
        wraps before bounds checking. Fixed permutations wrap internally only
        after the original request has been validated by tensor gates.
        """
        destination = self.word.pack(destination_bits).unsqueeze(-1)
        source = self.word.pack(source_or_value_bits).unsqueeze(-1)
        length = self.word.pack(length_bits).unsqueeze(-1)
        limit = memory[:, self.layout.rows, :1] * PAGE_BYTES
        bad_destination = _bit(destination + length - limit)
        bad_source = F.relu(_bit(source + length - limit) + copy_flag - 1)
        fault = F.relu(_bit(bad_destination + bad_source) + active_flag - 1)
        allowed = F.relu(active_flag - fault)

        table = memory[:, : self.layout.rows]
        replacement = self._bulk_replacement(
            table, destination, source, source_or_value_bits, copy_flag
        )
        writes = self._bulk_range(destination, length, allowed)
        updated = F.relu(table - 256 * writes) + F.relu(
            replacement.reshape_as(table) - 256 * (1 - writes)
        )
        return fault, torch.cat((updated, memory[:, self.layout.rows :]), dim=1)

    def _bulk_replacement(self, table, destination, source, source_or_value_bits, copy_flag):
        # The lower capacity bits implement (source - destination) modulo N.
        # Adding 2**32 keeps the scalar positive without changing those bits.
        shifts = self.address.unpack((source - destination + (1 << 32)).squeeze(-1))
        copied = table.flatten(start_dim=1)
        for bit in range(self.layout.address_bits):
            select = shifts[:, bit : bit + 1]
            permuted = torch.roll(copied, shifts=-(1 << bit), dims=1)
            copied = F.relu(copied - 256 * select) + F.relu(permuted - 256 * (1 - select))
        fill = self.byte.pack(source_or_value_bits[:, :8]).unsqueeze(-1)
        return F.relu(copied - 256 * (1 - copy_flag)) + F.relu(fill - 256 * copy_flag)

    def _bulk_range(self, destination, length, allowed):
        distance = (
            self.row_positions.reshape(1, -1, 1)
            + self.column_positions.reshape(1, 1, -1)
            - destination.unsqueeze(-1)
        )
        selected = _bit(distance + 1) - _bit(distance - length.unsqueeze(-1) + 1)
        return F.relu(selected + allowed.unsqueeze(-1) - 1)

    def encode(self, data: bytes = b""):
        """Host initialization boundary: copy a prefix into zeroed initial pages."""
        if not isinstance(data, bytes) or len(data) > self.layout.initial_pages * PAGE_BYTES:
            raise ValueError("initial image must fit the declared initial pages")
        memory = torch.zeros((1, *self.layout.state_shape), dtype=torch.float64)
        if data:
            memory[0, : self.layout.rows].reshape(-1)[: len(data)] = torch.frombuffer(
                bytearray(data), dtype=torch.uint8
            ).to(torch.float64)
        memory[0, self.layout.rows, 0] = self.layout.initial_pages
        return memory

    def decode(self, memory):
        """Host inspection boundary; returns one byte string per batch item."""
        result = []
        for state in memory:
            count = int(state[self.layout.rows, 0].item()) * PAGE_BYTES
            result.append(
                state[: self.layout.rows]
                .reshape(-1)[:count]
                .detach()
                .to(device="cpu", dtype=torch.uint8)
                .numpy()
                .tobytes()
            )
        return result

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "initial_pages": self.layout.initial_pages,
            "maximum_pages": self.layout.maximum_pages,
            "backing_bytes": self.layout.backing_bytes,
            "weights": {name: tensor.detach() for name, tensor in self.state_dict().items()},
        }

    @classmethod
    def from_payload(cls, payload):
        """Restore all frozen selectors/codecs without constructing bit patterns."""
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported kernel memory format")
        layout = MemoryLayout(
            payload["initial_pages"], payload["maximum_pages"], payload["backing_bytes"]
        )
        weights = payload["weights"]
        expected = {
            "word.powers": (32,),
            "address.powers": (34,),
            "byte.powers": (8,),
            "decoder.low_weight": (layout.columns, layout.low_bits),
            "decoder.low_bias": (layout.columns,),
            "decoder.high_weight": (layout.rows, layout.address_bits - layout.low_bits),
            "decoder.high_bias": (layout.rows,),
            "lanes": (8,),
            "header_position": (layout.columns,),
            "row_positions": (layout.rows,),
            "column_positions": (layout.columns,),
        }
        if set(weights) != set(expected):
            raise ValueError("invalid memory weight names")
        for name, shape in expected.items():
            tensor = weights[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != shape
                or tensor.dtype != torch.float64
                or tensor.device.type != "cpu"
                or tensor.layout != torch.strided
                or not bool(torch.isfinite(tensor).all())
            ):
                raise ValueError("invalid memory weight tensor")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.layout = layout
        for name, width in (("word", 32), ("address", 34), ("byte", 8)):
            codec = _Codec.__new__(_Codec)
            nn.Module.__init__(codec)
            codec.width = width
            codec.powers = _frozen(weights[name + ".powers"])
            setattr(model, name, codec)
        model.decoder = _AddressDecoder.__new__(_AddressDecoder)
        nn.Module.__init__(model.decoder)
        model.decoder.layout = layout
        for name in ("low_weight", "low_bias", "high_weight", "high_bias"):
            setattr(model.decoder, name, _frozen(weights["decoder." + name]))
        model.lanes = _frozen(weights["lanes"])
        model.header_position = _frozen(weights["header_position"])
        model.row_positions = _frozen(weights["row_positions"])
        model.column_positions = _frozen(weights["column_positions"])
        return model.eval()
