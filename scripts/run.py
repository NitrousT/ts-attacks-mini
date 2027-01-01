"""Train on GunPoint, attack the test set, and save a results table and a plot."""

import lightning as L
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from tsattacks.data import load_gunpoint
from tsattacks.model import ConvClassifier

SEED = 42
EPOCHS = 250
BATCH_SIZE = 16
LR = 1e-3


def accuracy(model: L.LightningModule, x: Tensor, y: Tensor) -> float:
    """Return the fraction of signals in x that are correctly classified by model."""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        return (preds == y).float().mean().item()


def main() -> None:
    """Train on GunPoint, attack the test set, and save a results table and a plot."""
    L.seed_everything(SEED)

    x_train, y_train = load_gunpoint(split="train")
    x_test, y_test = load_gunpoint(split="test")

    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = ConvClassifier(lr=LR)
    trainer = L.Trainer(
        max_epochs=EPOCHS,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
    )
    trainer.fit(model, train_loader)

    acc = accuracy(model, x_test, y_test)
    print(f"Test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
