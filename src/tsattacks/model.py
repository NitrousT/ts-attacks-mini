"""A small 1D convolutional classifier, trained with Lightning."""

import lightning as L


class ConvClassifier(L.LightningModule):
    """Three Conv1d blocks, global average pooling over time, and a linear layer."""
