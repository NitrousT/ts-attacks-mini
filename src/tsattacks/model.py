"""A small 1D convolutional classifier, trained with Lightning."""

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class ConvClassifier(L.LightningModule):
    """Three Conv1d blocks, global average pooling over time, and a linear layer."""

    def __init__(self, lr: float = 1e-3) -> None:
        """Initialize the ConvClassifier."""
        super().__init__()
        self.lr = lr
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, stride=1, padding=1)
        self.batch_norm1 = nn.BatchNorm1d(16)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=1)
        self.batch_norm2 = nn.BatchNorm1d(32)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.batch_norm3 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(64, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the ConvClassifier."""
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.batch_norm2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.batch_norm3(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)

        return x

    def training_step(self, batch: tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Training step for the ConvClassifier."""
        signals, labels = batch
        logits = self(signals)
        loss = F.cross_entropy(logits, labels)
        self.log("train_loss", loss, prog_bar=True)

        return loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure the optimizer for the ConvClassifier."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        return optimizer
