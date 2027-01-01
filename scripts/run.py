"""Train on GunPoint, attack the test set, and save a results table and a plot."""

from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from tsattacks.attacks import fgsm, pgd
from tsattacks.data import load_gunpoint
from tsattacks.model import ConvClassifier

SEED = 42
EPOCHS = 250
BATCH_SIZE = 16
LR = 1e-3

EPSILONS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]
PGD_STEPS = 200
PGD_STEP_RATIO = 2.5  # step_size = PGD_STEP_RATIO * eps / PGD_STEPS
RESULTS_DIR = Path("results")


def accuracy(model: L.LightningModule, x: Tensor, y: Tensor) -> float:
    """Return the fraction of signals in x that are correctly classified by model."""
    model.eval()
    with torch.no_grad():
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        return (preds == y).float().mean().item()


def format_markdown_table(rows: list[tuple[float, float, float]]) -> str:
    """Format (epsilon, fgsm_acc, pgd_acc) rows as a Markdown table."""
    lines = [
        "| Epsilon | FGSM accuracy | PGD accuracy |",
        "| ---: | ---: | ---: |",
    ]
    for eps, fgsm_acc, pgd_acc in rows:
        lines.append(f"| {eps:.2f} | {fgsm_acc:.3f} | {pgd_acc:.3f} |")
    return "\n".join(lines) + "\n"


def save_accuracy_plot(
    rows: list[tuple[float, float, float]],
    clean_acc: float,
    output_path: Path,
) -> None:
    """Save accuracy-vs-epsilon curves for FGSM and PGD with a clean baseline."""
    epsilons = [r[0] for r in rows]
    fgsm_accs = [r[1] for r in rows]
    pgd_accs = [r[2] for r in rows]

    fig, ax = plt.subplots()
    ax.plot(epsilons, fgsm_accs, marker="o", label="FGSM")
    ax.plot(epsilons, pgd_accs, marker="s", label=f"PGD ({PGD_STEPS} steps)")
    ax.axhline(clean_acc, linestyle="--", color="gray", label=f"Clean ({clean_acc:.3f})")

    ax.set_xlabel("Epsilon (L-inf bound)")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("GunPoint Robustness Under FGSM and PGD")
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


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

    clean_acc = accuracy(model, x_test, y_test)
    header = "\n".join(
        [
            f"- **Seed:** {SEED}",
            f"- **Epochs:** {EPOCHS}",
            f"- **Batch size:** {BATCH_SIZE}",
            f"- **Learning rate:** {LR}",
            f"- **PGD:** {PGD_STEPS} steps, "
            f"`step_size = {PGD_STEP_RATIO} * eps / {PGD_STEPS}`, `random_start=True`",
            "- **Device:** cpu",
            f"- **Clean test accuracy:** {clean_acc:.3f}",
        ]
    )

    rows: list[tuple[float, float, float]] = []
    for eps in EPSILONS:
        step_size = PGD_STEP_RATIO * eps / PGD_STEPS
        x_fgsm = fgsm(model, x_test, y_test, eps)
        x_pgd = pgd(model, x_test, y_test, eps, step_size=step_size, steps=PGD_STEPS)

        fgsm_acc = accuracy(model, x_fgsm, y_test)
        pgd_acc = accuracy(model, x_pgd, y_test)
        rows.append((eps, fgsm_acc, pgd_acc))

    RESULTS_DIR.mkdir(exist_ok=True)
    report = f"{header}\n\n{format_markdown_table(rows)}"
    (RESULTS_DIR / "results.md").write_text(report, encoding="utf-8")
    print(report)

    save_accuracy_plot(rows, clean_acc, RESULTS_DIR / "robustness.png")


if __name__ == "__main__":
    main()
