"""Experimental whole-model PyTorch compilation; no guest semantic specialization."""

import copy

import torch
from torch import nn

from neural_vm.kernel_neural import NeuralState


class FrozenStateGraph(nn.Module):
    """Expose the complete existing forward graph with a flat tensor boundary."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, *tensors):
        return self.model(NeuralState(*tensors)).tensors()


class EagerFrozenExpert(nn.Module):
    """A deliberate compiler boundary around unchanged frozen tensor inference."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    @torch.compiler.disable
    def forward(self, opcode, left, right):
        return self.module(opcode, left, right)


def compiled_transition(model, *, backend="inductor", mode="default", scope="whole"):
    """Compile whole inference, or explicitly partition around unchanged experts.

    ``whole`` forbids graph breaks. ``core`` deliberately leaves floating/integer
    expert modules in their existing tensor execution backend while compiling
    controller, address access, memory and state updates. Neither path interprets
    guest instructions or changes the loaded model/checkpoint architecture.
    """
    if scope not in ("whole", "core"):
        raise ValueError("compiler scope must be whole or core")
    if scope == "core":
        original = model
        model = copy.copy(model)
        model._modules = dict(original._modules)
        for name in ("float_experts", "integer_experts"):
            expert = getattr(original, name)
            if expert is not None:
                setattr(model, name, EagerFrozenExpert(expert))
    compiled = torch.compile(
        FrozenStateGraph(model), backend=backend, mode=mode, fullgraph=scope == "whole"
    )

    def transition(state):
        return NeuralState(*compiled(*state.tensors()))

    return transition


def assert_same_raw_state(left, right, context):
    """Read-only validation; decoded/eager values never become compiled next state."""
    if len(left.tensors()) != len(right.tensors()):
        raise AssertionError(f"{context}: tensor field count differs")
    for index, (expected, observed) in enumerate(zip(left.tensors(), right.tensors(), strict=True)):
        if not torch.equal(expected, observed):
            differences = torch.count_nonzero(expected != observed).item()
            raise AssertionError(f"{context}: raw tensor {index} differs in {differences} cells")
