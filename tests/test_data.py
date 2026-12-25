import pytest
import torch

from tsattacks.data import load_gunpoint


@pytest.mark.parametrize(("split", "size"), [("train", 50), ("test", 150)])
def test_shapes_and_types(split, size):
    x, y = load_gunpoint(split)
    assert x.shape == (size, 1, 150)
    assert y.shape == (size,)
    assert x.dtype == torch.float32
    assert set(y.tolist()) == {0, 1}


def test_unknown_split_is_rejected():
    with pytest.raises(ValueError, match="split"):
        load_gunpoint("validation")
