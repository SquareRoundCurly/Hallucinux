import pytest
import torch

from neural_vm.circuit import weight_statistics
from neural_vm.kernel_neural import FrozenTable
from neural_vm.kernel_packed_table import PackedFrozenTable


@pytest.mark.parametrize("start,count,width", [(1, 64, 68), (4, 256, 260), (2, 33, 36), (0, 1, 1)])
def test_packed_rows_match_every_original_bit_and_metadata(start, count, width):
    generator = torch.Generator().manual_seed(8528 + count)
    rows = torch.randint(0, 2**32, (37, width), generator=generator, dtype=torch.int64).to(
        torch.float64
    )
    rows[:, start : start + count] = torch.randint(0, 2, (37, count), generator=generator).to(
        torch.float64
    )
    model = PackedFrozenTable(rows, start, count)
    address = torch.arange(37, dtype=torch.float64)
    assert torch.equal(model(address), rows)
    assert torch.equal(
        model(torch.tensor([63.0], dtype=torch.float64)),
        torch.zeros((1, width), dtype=torch.float64),
    )
    assert weight_statistics(model)["trainable_coefficients"] == 0


def test_source_free_table_restore_and_storage_reduction(tmp_path, monkeypatch):
    rows = torch.zeros((1024, 68), dtype=torch.float64)
    rows[:, 0] = torch.arange(1024, dtype=torch.float64)
    rows[:, 1:65] = 1
    table = PackedFrozenTable(rows, 1, 64)
    assert table.table.values.numel() == 1024 * 6
    ordinary = FrozenTable(rows)
    assert ordinary.values.numel() == 1024 * 68
    path = tmp_path / "table.pt"
    torch.save(table.tensor_payload(), path)

    def forbidden(*args, **kwargs):
        raise AssertionError("table construction during restoration")

    monkeypatch.setattr(PackedFrozenTable, "__init__", forbidden)
    monkeypatch.setattr(FrozenTable, "__init__", forbidden)
    restored = PackedFrozenTable.from_payload(torch.load(path, weights_only=True))
    assert torch.equal(
        restored(torch.tensor([0.0, 255.0, 1023.0], dtype=torch.float64)), rows[[0, 255, 1023]]
    )


def test_nonbinary_or_inexact_table_inputs_are_rejected():
    with pytest.raises(ValueError, match="exact bits"):
        PackedFrozenTable([[0, 0.1]], 1, 1)
    with pytest.raises(ValueError, match="bounded exact"):
        PackedFrozenTable([[2**53, 1]], 1, 1)
