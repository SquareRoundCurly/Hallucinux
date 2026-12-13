"""Frozen recurrent exact i32/i64 division with a bounded tensor-only state.

One instance has one fixed word width. ``start`` runs a frozen initialization
network; each ``forward`` runs the same frozen affine/ReLU transition network
and consumes one numerator bit. Signedness and quotient/remainder selection are
input bits, not Python operation dispatch. Valid non-faulting operations finish
after exactly ``width`` transitions. Divide-by-zero and signed division overflow
finish at initialization. Completed states are fixed points of the transition.

All words and the remaining-step counter are LSB-first Boolean FP64 vectors.
``layout.result`` is valid when ``layout.done`` is one; faults give zero result.
The two fault bits are divide-by-zero then signed-division overflow. Signed
remainder MIN/-1 is legal and returns zero. Inputs must be binary, and transitions
expect states produced by this instance's ``start`` or previous transitions.

This component does not schedule instructions or advance a guest PC. A CPU can
keep its PC stationary while this state is busy, then consume its fixed result
and fault slices. It needs no runtime integer oracle or circuit reconstruction.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from neural_vm.circuit import Circuit, CompiledCircuit
from neural_vm.wasm_neural import _xor
from neural_vm.word_circuits import _choose, _negate, _subtract


@dataclass(frozen=True)
class DividerLayout:
    """Stable raw-state slices; every flag is a one-element slice."""

    width: int

    def __post_init__(self):
        if type(self.width) is not int or self.width not in (32, 64):
            raise ValueError("divider word width must be 32 or 64")

    @property
    def quotient(self):
        return slice(0, self.width)

    @property
    def remainder(self):
        return slice(self.width, 2 * self.width + 1)

    @property
    def divisor(self):
        return slice(2 * self.width + 1, 3 * self.width + 2)

    @property
    def result(self):
        return slice(3 * self.width + 2, 4 * self.width + 2)

    @property
    def remaining(self):
        return slice(4 * self.width + 2, 4 * self.width + 2 + self.width.bit_length())

    @property
    def quotient_negative(self):
        return slice(self.remaining.stop, self.remaining.stop + 1)

    @property
    def remainder_negative(self):
        return slice(self.remaining.stop + 1, self.remaining.stop + 2)

    @property
    def remainder_mode(self):
        return slice(self.remaining.stop + 2, self.remaining.stop + 3)

    @property
    def divide_by_zero(self):
        return slice(self.remaining.stop + 3, self.remaining.stop + 4)

    @property
    def overflow(self):
        return slice(self.remaining.stop + 4, self.remaining.stop + 5)

    @property
    def faults(self):
        return slice(self.divide_by_zero.start, self.overflow.stop)

    @property
    def done(self):
        return slice(self.remaining.stop + 5, self.remaining.stop + 6)

    @property
    def state_width(self):
        return self.done.stop


def _build_initialization(layout: DividerLayout) -> CompiledCircuit:
    width = layout.width
    graph = Circuit(2 * width + 2)
    numerator = list(range(width))
    denominator = list(range(width, 2 * width))
    signed_flag, remainder_flag = 2 * width, 2 * width + 1
    numerator_negative = graph.and_(signed_flag, numerator[-1])
    denominator_negative = graph.and_(signed_flag, denominator[-1])
    quotient_negative = _xor(graph, numerator_negative, denominator_negative)
    numerator_magnitude = _choose(graph, numerator_negative, _negate(graph, numerator), numerator)
    denominator_magnitude = _choose(
        graph, denominator_negative, _negate(graph, denominator), denominator
    )
    zero = graph.equal(denominator, 0)
    overflow = graph.and_(
        signed_flag,
        graph.not_(remainder_flag),
        graph.equal(numerator, 1 << (width - 1)),
        graph.equal(denominator, (1 << width) - 1),
    )
    done = graph.or_(zero, overflow)
    remaining = [
        graph.and_(graph.not_(done), bit) for bit in graph.constant(width, width.bit_length())
    ]
    outputs = (
        numerator_magnitude
        + [graph.zero] * (width + 1)
        + denominator_magnitude
        + [graph.zero]
        + [graph.zero] * width
        + remaining
        + [quotient_negative, numerator_negative, remainder_flag, zero, overflow, done]
    )
    assert len(outputs) == layout.state_width
    return graph.compile(outputs).eval()


def _build_transition(layout: DividerLayout) -> CompiledCircuit:
    width = layout.width
    graph = Circuit(layout.state_width)
    inputs = list(range(layout.state_width))
    quotient = inputs[layout.quotient]
    remainder = inputs[layout.remainder]
    divisor = inputs[layout.divisor]
    shifted = [quotient[-1]] + remainder[:width]
    difference, at_least_divisor = _subtract(graph, shifted, divisor)
    next_remainder = _choose(graph, at_least_divisor, difference, shifted)
    next_quotient = [at_least_divisor] + quotient[:-1]
    remaining = inputs[layout.remaining]
    next_remaining = _subtract(graph, remaining, graph.constant(1, len(remaining)))[0]
    last = graph.equal(remaining, 1)
    remainder_flag = inputs[layout.remainder_mode][0]
    magnitude = _choose(graph, remainder_flag, next_remainder[:width], next_quotient)
    negative = graph.select(
        remainder_flag,
        inputs[layout.remainder_negative][0],
        inputs[layout.quotient_negative][0],
    )
    signed_result = _choose(graph, negative, _negate(graph, magnitude), magnitude)
    result = _choose(graph, last, signed_result, inputs[layout.result])
    done = inputs[layout.done][0]
    busy = graph.not_(done)
    outputs = inputs.copy()
    for location, proposed in (
        (layout.quotient, next_quotient),
        (layout.remainder, next_remainder),
        (layout.result, result),
        (layout.remaining, next_remaining),
        (layout.done, [graph.or_(done, last)]),
    ):
        outputs[location] = _choose(graph, busy, proposed, inputs[location])
    return graph.compile(outputs).eval()


def _circuit_payload(model: CompiledCircuit) -> dict:
    return {
        "input_width": model.input_width,
        "layers": [
            (layer.incoming.detach(), layer.bias.detach(), layer.outgoing.detach())
            for layer in model.layers
        ],
        "readout": model.readout.detach(),
    }


class KernelDivider(nn.Module):
    """A fixed-width initialization network and recurrent division transition."""

    FORMAT: ClassVar[str] = "neural-vm-recurrent-divider-v1"

    def __init__(self, width: int):
        super().__init__()
        self.layout = DividerLayout(width)
        self.initialization = _build_initialization(self.layout)
        self.transition = _build_transition(self.layout)

    def start(
        self,
        numerator_bits: torch.Tensor,
        denominator_bits: torch.Tensor,
        signed_flag: torch.Tensor,
        remainder_flag: torch.Tensor,
    ) -> torch.Tensor:
        """Inputs have shapes [batch,width], [batch,width], [batch,1], [batch,1]."""
        return self.initialization(
            torch.cat((numerator_bits, denominator_bits, signed_flag, remainder_flag), dim=-1)
        )

    def forward(self, rawstate: torch.Tensor) -> torch.Tensor:
        return self.transition(rawstate)

    def tensor_payload(self) -> dict:
        """Tensor-only networks plus layout metadata, suitable for torch.save."""
        return {
            "format": self.FORMAT,
            "width": self.layout.width,
            "initialization": _circuit_payload(self.initialization),
            "transition": _circuit_payload(self.transition),
        }

    @classmethod
    def from_payload(cls, payload: dict) -> KernelDivider:
        """Restore frozen tensors without calling any arithmetic constructor."""
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported recurrent divider format")
        layout = DividerLayout(payload["width"])
        initialization = CompiledCircuit.from_tensors(**payload["initialization"])
        transition = CompiledCircuit.from_tensors(**payload["transition"])
        if (
            initialization.input_width != 2 * layout.width + 2
            or initialization.readout.shape[0] != layout.state_width
            or transition.input_width != layout.state_width
            or transition.readout.shape[0] != layout.state_width
        ):
            raise ValueError("divider circuit dimensions do not match the state layout")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.layout = layout
        model.initialization = initialization
        model.transition = transition
        return model.eval()
