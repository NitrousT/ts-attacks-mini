from functools import partial
import pytest
import torch

from tsattacks.attacks import fgsm, pgd
from tsattacks.model import ConvClassifier

pgd_attack = partial(pgd, step_size=0.05, steps=10)

BOTH_ATTACKS = pytest.mark.parametrize(
    "attack",
    [fgsm, pgd_attack],
    ids=["fgsm", "pgd"],
)


@pytest.fixture
def setup_batch():
    """Return a fresh eval-mode model and a reproducible random batch."""
    torch.manual_seed(0)
    model = ConvClassifier().eval()
    x = torch.randn(8, 1, 150, dtype=torch.float32)
    y = torch.randint(0, 2, (8,), dtype=torch.int64)
    return model, x, y


@BOTH_ATTACKS
@pytest.mark.parametrize("eps", [0.05, 0.1, 0.2])
def test_change_never_exceeds_epsilon(setup_batch, attack, eps):
    model, x, y = setup_batch
    x_adv = attack(model, x, y, eps)
    assert (x_adv - x).abs().max() <= eps + 1e-6


@BOTH_ATTACKS
def test_zero_epsilon_returns_the_input(setup_batch, attack):
    model, x, y = setup_batch
    x_adv = attack(model, x, y, 0.0)
    assert torch.allclose(x_adv, x, atol=1e-6)


@BOTH_ATTACKS
def test_output_shape_matches_input(setup_batch, attack):
    model, x, y = setup_batch
    x_adv = attack(model, x, y, 0.1)
    assert x_adv.shape == x.shape
    assert x_adv.dtype == torch.float32


def test_single_pgd_step_equals_fgsm(setup_batch):
    model, x, y = setup_batch
    eps = 0.1
    x_fgsm = fgsm(model, x, y, eps)
    x_pgd = pgd(model, x, y, eps, step_size=eps, steps=1, random_start=False)
    assert torch.allclose(x_pgd, x_fgsm, atol=1e-6)


@BOTH_ATTACKS
def test_model_has_no_leftover_gradients(setup_batch, attack):
    model, x, y = setup_batch
    attack(model, x, y, 0.1)
    assert all(p.grad is None for p in model.parameters())
