"""Activation function modules."""

from .. import functional as F
from .module import Module


class ReLU(Module):
    """Rectified Linear Unit activation layer."""

    def forward(self, x):
        return F.relu(x)


class Sigmoid(Module):
    """Sigmoid activation layer."""

    def forward(self, x):
        return F.sigmoid(x)
