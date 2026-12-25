"""Load GunPoint, a small univariate time series classification dataset."""

import numpy as np
import torch
from aeon.datasets import load_classification
from torch import Tensor


def load_gunpoint(split: str) -> tuple[Tensor, Tensor]:
    """Return GunPoint signals and labels.

    Args:
        split: ``"train"`` (50 signals) or ``"test"`` (150 signals).

    Returns:
        Signals of shape ``(n, 1, 150)`` and integer labels (0 or 1) of shape ``(n,)``.
    """
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    signals, names = load_classification("GunPoint", split=split)
    labels = np.unique(names, return_inverse=True)[1]
    return torch.tensor(signals, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)
