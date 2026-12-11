"""Check the finite arithmetic domain and the fixed-weight artifact contract."""

from io import BytesIO

import pytest
import torch

from neural_vm.adder import WeightAdder8, decode_result, encode_operands, verify_adder


def test_all_unsigned_byte_pairs() -> None:
    previous_threads = torch.get_num_threads()
    report = verify_adder()
    assert report["status"] == "passed", report["first_mismatch"]
    assert report["operand_pairs"] == 65536
    assert report["decoded_mismatches"] == 0
    assert report["bit_exact_mismatches"] == 0
    assert report["max_bit_error"] == 0
    assert report["min_decision_margin"] == 0.5
    assert report["trainable_parameters"] == 0
    assert torch.get_num_threads() == previous_threads


def test_weight_serialization_preserves_batched_arithmetic() -> None:
    model = WeightAdder8()
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = WeightAdder8()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    inputs = encode_operands(torch.tensor([[0], [127], [255]]), torch.tensor([0, 1, 255]))
    output = restored(inputs)
    assert output.shape == (3, 3, 9)
    assert torch.equal(output, model(inputs))
    sum_bytes, carries = decode_result(output)
    assert sum_bytes.tolist() == [[0, 1, 255], [127, 128, 126], [255, 0, 254]]
    assert carries.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 1]]
    assert all(not parameter.requires_grad for parameter in restored.parameters())


def test_constructing_adder_does_not_change_default_dtype_or_rng() -> None:
    dtype = torch.get_default_dtype()
    rng_state = torch.get_rng_state()
    WeightAdder8()
    assert torch.get_default_dtype() == dtype
    assert torch.equal(torch.get_rng_state(), rng_state)


@pytest.mark.parametrize("operand", [-1, 256, 1.5, True])
def test_operand_codec_rejects_invalid_values(operand: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        encode_operands(operand, 0)


@pytest.mark.parametrize(
    "inputs",
    [
        torch.zeros(15, dtype=torch.float64),
        torch.zeros(16, dtype=torch.float32),
        torch.full((16,), 0.5, dtype=torch.float64),
        torch.full((16,), float("nan"), dtype=torch.float64),
    ],
)
def test_network_rejects_inputs_outside_its_contract(inputs: torch.Tensor) -> None:
    with pytest.raises((TypeError, ValueError)):
        WeightAdder8()(inputs)
