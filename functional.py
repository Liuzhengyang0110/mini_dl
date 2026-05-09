"""Functional operations on Tensors."""

from .tensor import Tensor
import numpy as np


def relu(x):
    """Rectified Linear Unit activation."""
    requires_grad = x.requires_grad
    x_data = x.data
    out = Tensor(np.maximum(0, x_data), _children=(x,), _op='relu')

    def _backward():
        if requires_grad:
            if x.grad is None:
                x.grad = np.zeros_like(x_data)
            x.grad += out.grad * (x_data > 0)
    out._backward = _backward
    return out


def sigmoid(x):
    """Sigmoid activation."""
    x_data = x.data
    out_data = 1.0 / (1.0 + np.exp(-x_data))
    out = Tensor(out_data, _children=(x,), _op='sigmoid')

    def _backward():
        if x.requires_grad:
            if x.grad is None:
                x.grad = np.zeros_like(x_data)
            x.grad += out.grad * out_data * (1.0 - out_data)
    out._backward = _backward
    return out


def tanh(x):
    """Hyperbolic tangent activation."""
    x_data = x.data
    out_data = np.tanh(x_data)
    out = Tensor(out_data, _children=(x,), _op='tanh')

    def _backward():
        if x.requires_grad:
            if x.grad is None:
                x.grad = np.zeros_like(x_data)
            x.grad += out.grad * (1.0 - out_data ** 2)
    out._backward = _backward
    return out


def softmax(x, dim=-1):
    """Softmax along a given dimension."""
    x_data = x.data
    # stable softmax
    x_max = np.max(x_data, axis=dim, keepdims=True)
    x_exp = np.exp(x_data - x_max)
    probs = x_exp / np.sum(x_exp, axis=dim, keepdims=True)
    out = Tensor(probs, _children=(x,), _op='softmax')

    def _backward():
        if x.requires_grad:
            if x.grad is None:
                x.grad = np.zeros_like(x_data)
            s = out.data
            v = out.grad
            x.grad += s * (v - (s * v).sum(axis=dim, keepdims=True))
    out._backward = _backward
    return out


def cross_entropy(pred, target):
    """Cross-entropy loss with softmax built in.

    Args:
        pred: Tensor of shape (batch, n_classes) — raw logits
        target: Tensor of shape (batch,) with class indices
    Returns:
        Scalar Tensor: mean cross-entropy loss
    """
    batch_size = pred.data.shape[0]
    # stable softmax
    pred_max = np.max(pred.data, axis=1, keepdims=True)
    pred_exp = np.exp(pred.data - pred_max)
    softmax_out = pred_exp / np.sum(pred_exp, axis=1, keepdims=True)

    # gather target probabilities
    batch_idx = np.arange(batch_size)
    target_data = np.asarray(target.data).flatten().astype(np.int64)
    log_probs = np.log(softmax_out[batch_idx, target_data] + 1e-10)
    loss_val = -log_probs.mean()

    out = Tensor(np.array(loss_val), _children=(pred,), _op='cross_entropy')

    def _backward():
        if pred.requires_grad:
            if pred.grad is None:
                pred.grad = np.zeros_like(pred.data)
            grad = softmax_out.copy()
            grad[batch_idx, target_data] -= 1
            grad /= batch_size
            pred.grad += out.grad * grad
    out._backward = _backward
    return out
