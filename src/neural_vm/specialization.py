"""Compile guest bytecode into frozen attention weights, then discard the bytecode.

The address score projection folds the universal CPU's fixed query/key maps
into one affine layer. Its value projection contains the entire guest program.
Inference accepts only a recurrent state tensor. Checkpoints contain tensors and
architecture dimensions; loading does not invoke either construction compiler.
"""

from collections.abc import Sequence
from os import PathLike
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from neural_vm.circuit import CompiledCircuit, weight_statistics
from neural_vm.neural_cpu import OPCODE_COUNT, PC, STATE_WIDTH, build_transition
from neural_vm.reference import Instruction, validate_program

CHECKPOINT_FORMAT = "neural-vm-specialized-v1"
PROGRAM_CAPACITY = 256
FETCH_WIDTH = OPCODE_COUNT + 8


class ProgramAttention(nn.Module):
    """Softmax address attention with guest instructions in the output weights."""

    def __init__(
        self,
        address_weight: torch.Tensor,
        address_bias: torch.Tensor,
        program_weight: torch.Tensor,
    ):
        super().__init__()
        for tensor, shape in (
            (address_weight, (PROGRAM_CAPACITY, 8)),
            (address_bias, (PROGRAM_CAPACITY,)),
            (program_weight, (FETCH_WIDTH, PROGRAM_CAPACITY)),
        ):
            if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
                raise ValueError("Invalid specialized attention weight dimensions")
            if tensor.layout != torch.strided or tensor.dtype != torch.float64:
                raise ValueError("Specialized attention requires dense float64 weights")
            if tensor.device.type != "cpu" or not bool(torch.isfinite(tensor).all()):
                raise ValueError("Specialized attention requires finite CPU weights")
        self.address_weight = nn.Parameter(address_weight, requires_grad=False)
        self.address_bias = nn.Parameter(address_bias, requires_grad=False)
        self.program_weight = nn.Parameter(program_weight, requires_grad=False)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        scores = F.linear(state[:, PC], self.address_weight, self.address_bias)
        return F.linear(torch.softmax(scores, dim=-1), self.program_weight)


class SpecializedCPU(nn.Module):
    """One fixed program, taking runtime state as its only forward argument."""

    def __init__(self, fetch: ProgramAttention, transition: CompiledCircuit):
        super().__init__()
        if transition.input_width != STATE_WIDTH + FETCH_WIDTH:
            raise ValueError("Specialized CPU transition has the wrong input width")
        if transition.readout.shape[0] != STATE_WIDTH:
            raise ValueError("Specialized CPU transition has the wrong output width")
        self.fetch = fetch
        self.transition = transition

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.transition(torch.cat((state, self.fetch(state)), dim=-1))

    def statistics(self) -> dict[str, object]:
        return {
            **weight_statistics(self),
            "state_bits": STATE_WIDTH,
            "program_tokens": 0,
            "program_weight_coefficients": self.fetch.program_weight.numel(),
            "program_capacity": PROGRAM_CAPACITY,
            "attention_heads": 1,
            "attention_head_dimension": 8,
            "attention_scale": 32.0,
            "residual_width": self.transition.residual_width,
            "feedforward_layers": len(self.transition.layers),
            "dtype": "float64",
            "device": "cpu",
        }


def compile_program(program: Sequence[Instruction]) -> SpecializedCPU:
    """Embed instructions in a value projection; no instruction list is retained."""
    validate_program(program)
    addresses = torch.tensor(
        [[(address >> bit) & 1 for bit in range(8)] for address in range(PROGRAM_CAPACITY)],
        dtype=torch.float64,
    )
    signed_addresses = 2 * addresses - 1
    # 32 * (2 * pc - 1) @ (2 * address - 1), folded into an affine projection.
    address_weight = 64 * signed_addresses
    address_bias = -32 * signed_addresses.sum(dim=-1)
    program_weight = torch.zeros((FETCH_WIDTH, PROGRAM_CAPACITY), dtype=torch.float64)
    program_weight[0, :] = 1  # Unoccupied addresses decode to INVALID.
    for address, instruction in enumerate(program):
        opcode = int(instruction.op)
        opcode = opcode if opcode < OPCODE_COUNT else 0
        program_weight[0, address] = 0
        program_weight[opcode, address] = 1
        for bit in range(8):
            program_weight[OPCODE_COUNT + bit, address] = (instruction.operand >> bit) & 1
    return SpecializedCPU(
        ProgramAttention(address_weight, address_bias, program_weight), build_transition()
    ).eval()


def save_specialized(model: SpecializedCPU, path: str | PathLike[str]) -> None:
    """Write a tensor-only checkpoint, including the already compiled transition."""
    checkpoint = {
        "format": CHECKPOINT_FORMAT,
        "fetch": {name: parameter.detach() for name, parameter in model.fetch.named_parameters()},
        "transition": {
            "input_width": model.transition.input_width,
            "layers": [
                {
                    "incoming": layer.incoming.detach(),
                    "bias": layer.bias.detach(),
                    "outgoing": layer.outgoing.detach(),
                }
                for layer in model.transition.layers
            ],
            "readout": model.transition.readout.detach(),
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def _fields(value: object, names: set[str], context: str) -> dict:
    if not isinstance(value, dict) or set(value) != names:
        raise ValueError(f"Invalid {context} fields")
    return value


def load_specialized(path: str | PathLike[str]) -> SpecializedCPU:
    """Restore weights directly; source bytecode and both compilers are unnecessary."""
    checkpoint = _fields(
        torch.load(path, map_location="cpu", weights_only=True),
        {"format", "fetch", "transition"},
        "specialized checkpoint",
    )
    if checkpoint["format"] != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported specialized checkpoint format")
    fetch = _fields(
        checkpoint["fetch"],
        {"address_weight", "address_bias", "program_weight"},
        "specialized attention",
    )
    transition = _fields(
        checkpoint["transition"], {"input_width", "layers", "readout"}, "compiled transition"
    )
    if not isinstance(transition["layers"], list):
        raise ValueError("Compiled transition layers must be a list")
    layers = []
    for layer in transition["layers"]:
        layer = _fields(layer, {"incoming", "bias", "outgoing"}, "compiled layer")
        layers.append((layer["incoming"], layer["bias"], layer["outgoing"]))
    return SpecializedCPU(
        ProgramAttention(**fetch),
        CompiledCircuit.from_tensors(transition["input_width"], layers, transition["readout"]),
    ).eval()
