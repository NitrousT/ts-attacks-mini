"""FGSM and PGD attacks under an L-infinity limit."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def fgsm(model: nn.Module, x: Tensor, y: Tensor, epsilon: float) -> Tensor:
    """Attack ``x`` with one step of size ``epsilon`` along the sign of the gradient."""

    model.eval()
    x_adv = x.detach().clone().requires_grad_(True)

    # Forward pass and loss
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)

    # Gradient with respect to x_adv only (leaves model .grad untouched)
    grad = torch.autograd.grad(loss, x_adv)[0]

    # step from the original x using torch.sign
    perturbed = x + epsilon * torch.sign(grad)

    # return a plain detached tensor
    return perturbed.detach()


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
    model.eval()
    x_orig = x.detach().clone()

    if random_start:
        # Start at a random point within the epsilon ball around x
        noise = torch.empty_like(x_orig).uniform_(-epsilon, epsilon)
        x_adv = x_orig + noise
    else:
        x_adv = x_orig.detach().clone()

    for _ in range(steps):
        x_adv = x_adv.detach().clone().requires_grad_(True)

        # Forward pass and loss
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)

        # Gradient with respect to x_adv only (leaves model .grad untouched)
        grad = torch.autograd.grad(loss, x_adv)[0]

        # Take a step from the current x_adv using torch.sign
        x_adv = x_adv + step_size * torch.sign(grad)

        # Project back into the epsilon ball around x_orig
        x_adv = torch.clamp(x_adv, min=x_orig - epsilon, max=x_orig + epsilon)

    return x_adv.detach()
