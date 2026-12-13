"""Frozen resumption after an explicit host ABI request.

This component does not implement imports or interpret Wasm. A future host ABI
adapter supplies typed external response bits; frozen circuitry resumes a
suspended import frame, then ordinary neural return handles its caller. Memory
and globals remain shared raw tensors. Host request generation/integration is
separate and must be verified before claiming an implemented kernel host ABI.
"""

import torch
from torch import nn

from neural_vm.circuit import Circuit, CompiledCircuit
from neural_vm.kernel_neural import CONTROL_WIDTH, NeuralState, ScalarAddress

HOST_REQUEST_STATUS = 5


def _build_return_control(capacity):
    graph = Circuit(CONTROL_WIDTH + 1)
    pc, sp, depth, status, error = range(5)
    count = CONTROL_WIDTH

    def scalar_equal(wire, number):
        high = graph.linear((wire, 1), bias=-number)
        low = graph.linear((wire, -1), bias=number)
        return graph.linear((high, -1), (low, -1), bias=1)

    def scalar_select(flag, yes, no):
        return graph.total(
            [
                graph.linear((yes, 1), (flag, 2**33), bias=-(2**33)),
                graph.linear((no, 1), (flag, -(2**33))),
            ]
        )

    requested = scalar_equal(status, HOST_REQUEST_STATUS)
    next_sp = graph.total([sp, count])
    overflow_value = graph.linear((next_sp, 1), bias=-capacity)
    overflow = graph.linear((overflow_value, 1), (graph.linear((overflow_value, 1), bias=-1), -1))
    failed = graph.and_(requested, overflow)
    allowed = graph.and_(requested, graph.not_(overflow))
    updated = list(range(CONTROL_WIDTH))
    updated[sp] = scalar_select(allowed, next_sp, sp)
    updated[status] = scalar_select(
        failed, graph.linear(bias=3), scalar_select(allowed, graph.zero, status)
    )
    updated[error] = scalar_select(failed, graph.linear(bias=4), error)
    for index in range(5, CONTROL_WIDTH):
        updated[index] = graph.and_(graph.not_(requested), index)
    write = graph.and_(allowed, count)
    address = graph.linear((next_sp, 1), (write, 2**33), bias=-(2**33))
    return graph.compile(updated + [write, address]).eval()


class HostReturn(nn.Module):
    FORMAT = "neural-vm-host-return-v1"

    def __init__(self, operand_capacity):
        super().__init__()
        if type(operand_capacity) is not int or not 1 <= operand_capacity <= 1 << 20:
            raise ValueError("invalid host-return operand capacity")
        self.operand_capacity = operand_capacity
        self.control = _build_return_control(operand_capacity)
        self.address = ScalarAddress(operand_capacity)

    def forward(self, state, response_bits, result_count):
        """Counts are frozen signature readout; response bits are external input.

        response_bits is [batch,VALUE_WIDTH], result_count is [batch,1].
        The ABI boundary must validate the response kind against that signature.
        """
        control = self.control(torch.cat((state.control, result_count), dim=-1))
        writes = (
            self.address(control[:, CONTROL_WIDTH + 1])
            * control[:, CONTROL_WIDTH : CONTROL_WIDTH + 1]
        )
        operands = state.operands * (1 - writes.unsqueeze(-1)) + writes.unsqueeze(
            -1
        ) * response_bits.unsqueeze(1)
        return NeuralState(
            control[:, :CONTROL_WIDTH],
            operands,
            state.frames,
            state.locals,
            state.globals,
            state.memory,
        )

    def tensor_payload(self):
        return {
            "format": self.FORMAT,
            "operand_capacity": self.operand_capacity,
            "control": {
                "input_width": self.control.input_width,
                "layers": [
                    (layer.incoming.detach(), layer.bias.detach(), layer.outgoing.detach())
                    for layer in self.control.layers
                ],
                "readout": self.control.readout.detach(),
            },
            "positions": self.address.positions.detach(),
        }

    @classmethod
    def from_payload(cls, payload):
        if payload.get("format") != cls.FORMAT:
            raise ValueError("unsupported host-return format")
        capacity = payload["operand_capacity"]
        if type(capacity) is not int or not 1 <= capacity <= 1 << 20:
            raise ValueError("invalid host-return operand capacity")
        control = CompiledCircuit.from_tensors(**payload["control"])
        if (
            control.input_width != CONTROL_WIDTH + 1
            or control.readout.shape[0] != CONTROL_WIDTH + 2
        ):
            raise ValueError("invalid host-return circuit shape")
        positions = payload["positions"]
        if (
            not isinstance(positions, torch.Tensor)
            or positions.dtype != torch.float64
            or positions.device.type != "cpu"
            or not torch.equal(positions, torch.arange(1, capacity + 1, dtype=torch.float64))
        ):
            raise ValueError("invalid host-return address weights")
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.operand_capacity, model.control = capacity, control
        model.address = ScalarAddress(capacity)
        model.address.positions = nn.Parameter(positions, requires_grad=False)
        return model.eval()
