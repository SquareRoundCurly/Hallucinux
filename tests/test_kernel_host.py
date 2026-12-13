"""Host return component only; no full host import ABI claim."""

import pytest
import torch

from neural_vm import kernel_host
from neural_vm.kernel_host import HostReturn
from neural_vm.kernel_neural import CONTROL_WIDTH, VALUE_WIDTH, NeuralState


def state(sp=2, status=5):
    control = torch.zeros((1, CONTROL_WIDTH), dtype=torch.float64)
    control[0, :4] = torch.tensor([12, sp, 3, status], dtype=torch.float64)
    operands = torch.zeros((1, 4, VALUE_WIDTH), dtype=torch.float64)
    operands[0, :sp, 0] = 1
    return NeuralState(
        control,
        operands,
        torch.zeros((1, 3, 3), dtype=torch.float64),
        torch.zeros((1, 3, 4, VALUE_WIDTH), dtype=torch.float64),
        torch.zeros((1, 1, VALUE_WIDTH), dtype=torch.float64),
    )


def test_frozen_return_preserves_caller_state_and_exact_response_bits():
    model = HostReturn(4)
    before = state()
    response = torch.zeros((1, VALUE_WIDTH), dtype=torch.float64)
    response[0, [0, 53, 63, 64]] = 1
    after = model(before, response, torch.ones((1, 1), dtype=torch.float64))
    assert after.control[0, :5].tolist() == [12, 3, 3, 0, 0]
    assert torch.equal(after.operands[0, 2], response[0])
    assert torch.equal(after.operands[0, :2], before.operands[0, :2])
    assert torch.count_nonzero(after.operands[0, 3]) == 0
    assert before.control[0, 3] == 5
    assert after.frames is before.frames and after.globals is before.globals


def test_void_response_and_unrequested_state_are_exact():
    model = HostReturn(4)
    response = torch.ones((1, VALUE_WIDTH), dtype=torch.float64)
    before = state()
    after = model(before, response, torch.zeros((1, 1), dtype=torch.float64))
    assert after.control[0, :5].tolist() == [12, 2, 3, 0, 0]
    assert torch.equal(before.operands, after.operands)
    for status in (0, 1, 2, 3, 4):
        before = state(status=status)
        after = model(before, response, torch.ones((1, 1), dtype=torch.float64))
        assert all(
            torch.equal(a, b) for a, b in zip(before.tensors(), after.tensors(), strict=True)
        )


def test_response_overflow_is_atomic_resource_fault():
    model = HostReturn(4)
    before = state(sp=4)
    after = model(
        before,
        torch.ones((1, VALUE_WIDTH), dtype=torch.float64),
        torch.ones((1, 1), dtype=torch.float64),
    )
    assert after.control[0, :5].tolist() == [12, 4, 3, 3, 4]
    assert torch.equal(after.operands, before.operands)


def test_host_return_restores_without_semantic_construction(tmp_path, monkeypatch):
    model = HostReturn(4)
    path = tmp_path / "return.pt"
    torch.save(model.tensor_payload(), path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic builder called")

    monkeypatch.setattr(kernel_host, "_build_return_control", forbidden)
    restored = HostReturn.from_payload(torch.load(path, weights_only=True))
    before = state()
    after = restored(
        before,
        torch.ones((1, VALUE_WIDTH), dtype=torch.float64),
        torch.ones((1, 1), dtype=torch.float64),
    )
    assert after.control[0, 3] == 0


def test_invalid_capacity_rejected():
    with pytest.raises(ValueError):
        HostReturn(0)
