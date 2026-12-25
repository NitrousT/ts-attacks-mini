"""FGSM and PGD attacks under an L-infinity limit."""

from torch import Tensor, nn


def fgsm(model: nn.Module, x: Tensor, y: Tensor, epsilon: float) -> Tensor:
    """Attack ``x`` with one step of size ``epsilon`` along the sign of the gradient."""
    raise NotImplementedError


def pgd(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    epsilon: float,
    step_size: float,
    steps: int,
    random_start: bool = True,
) -> Tensor:
    """Attack ``x`` with many small steps, kept within ``epsilon`` of ``x`` after each one."""
    raise NotImplementedError
