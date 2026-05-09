"""Linear (fully connected) layer."""

from ..tensor import Tensor
from .module import Module
import numpy as np


class Linear(Module):
    """Applies a linear transformation: y = x @ W + b."""

    def __init__(self, in_features, out_features, bias=True):
        # Kaiming uniform initialization
        bound = np.sqrt(1.0 / in_features)
        self.weight = Tensor(
            np.random.uniform(-bound, bound, (in_features, out_features))
        )
        if bias:
            self.bias = Tensor(np.zeros(out_features))
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out
