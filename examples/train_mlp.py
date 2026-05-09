"""Training examples using mini_dl."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import mini_dl as mdl
from mini_dl.nn import Linear, ReLU, Module
from mini_dl.optim import SGD
from mini_dl.loss import MSELoss
from mini_dl import functional as F


# ============================================================
# Example 1: Linear Regression (y = 2x + 1 + noise)
# ============================================================
def example_linear_regression():
    print("=" * 50)
    print("Example 1: Linear Regression")
    print("=" * 50)

    # synthetic data
    np.random.seed(42)
    N = 100
    x_data = np.random.randn(N, 1).astype(np.float64)
    y_data = (2.0 * x_data + 1.0 + 0.1 * np.random.randn(N, 1)).astype(np.float64)

    # model
    model = Linear(1, 1)
    optimizer = SGD(model.parameters(), lr=0.1)
    criterion = MSELoss()

    for epoch in range(1, 101):
        xs = mdl.Tensor(x_data, requires_grad=False)
        ys = mdl.Tensor(y_data, requires_grad=False)

        pred = model(xs)
        loss = criterion(pred, ys)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            w, b = model.weight.data.flatten()[0], (model.bias.data.flatten()[0] if model.bias is not None else 0)
            print(f"  Epoch {epoch:3d} | loss={loss.data:.6f} | w={w:.4f} | b={b:.4f}")

    w, b = model.weight.data.flatten()[0], (model.bias.data.flatten()[0] if model.bias is not None else 0)
    print(f"  Final: y = {w:.4f} * x + {b:.4f}  (expected: y = 2.0 * x + 1.0)\n")


# ============================================================
# Example 2: Binary Classification (MLP)
# ============================================================
class MLP(Module):
    """Simple 2-layer MLP for binary classification."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.fc1 = Linear(input_dim, hidden_dim)
        self.relu = ReLU()
        self.fc2 = Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


def example_classification():
    print("=" * 50)
    print("Example 2: Binary Classification (MLP)")
    print("=" * 50)

    # synthetic 2D data: two interleaving half-circles
    np.random.seed(42)
    N = 200
    t = np.linspace(0, np.pi, N // 2)
    x1 = np.c_[np.cos(t) - 0.5, np.sin(t)] + 0.2 * np.random.randn(N // 2, 2)
    x2 = np.c_[np.cos(t) + 0.5, np.sin(t)] + 0.2 * np.random.randn(N // 2, 2)
    x_data = np.vstack([x1, x2]).astype(np.float64)
    y_data = np.hstack([np.zeros(N // 2), np.ones(N // 2)]).astype(np.int64)

    # model
    model = MLP(2, 16, 2)
    optimizer = SGD(model.parameters(), lr=0.5)

    for epoch in range(1, 101):
        xs = mdl.Tensor(x_data, requires_grad=False)
        ys = mdl.Tensor(y_data, requires_grad=False)

        logits = model(xs)
        loss = F.cross_entropy(logits, ys)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # accuracy
        preds = np.argmax(logits.data, axis=1)
        acc = (preds == y_data).mean() * 100

        if epoch % 20 == 0:
            print(f"  Epoch {epoch:3d} | loss={loss.data:.6f} | acc={acc:.1f}%")

    # final accuracy
    xs = mdl.Tensor(x_data, requires_grad=False)
    logits = model(xs)
    preds = np.argmax(logits.data, axis=1)
    acc = (preds == y_data).mean() * 100
    print(f"  Final accuracy: {acc:.1f}%\n")


# ============================================================
# Gradient check (verify autograd correctness)
# ============================================================
def gradient_check():
    print("=" * 50)
    print("Gradient Check (numerical vs analytical)")
    print("=" * 50)

    x = mdl.Tensor(np.array([[1.0, 2.0], [3.0, 4.0]]))
    w = mdl.Tensor(np.array([[0.5, -0.5], [0.3, -0.3]]))
    b = mdl.Tensor(np.array([0.1, -0.1]))

    # forward
    z = x @ w + b
    loss = z.sum()

    loss.backward()

    # numerical gradient for w
    eps = 1e-6
    w_num = np.zeros_like(w.data)
    for i in range(w.data.shape[0]):
        for j in range(w.data.shape[1]):
            w_plus = w.data.copy()
            w_plus[i, j] += eps
            z_plus = x.data @ w_plus + b.data
            loss_plus = z_plus.sum()

            w_minus = w.data.copy()
            w_minus[i, j] -= eps
            z_minus = x.data @ w_minus + b.data
            loss_minus = z_minus.sum()

            w_num[i, j] = (loss_plus - loss_minus) / (2 * eps)

    diff = np.abs(w.grad - w_num).max()
    print(f"  Max gradient difference (w): {diff:.2e}")
    print(f"  Gradient check: {'PASSED' if diff < 1e-5 else 'FAILED'}\n")


if __name__ == '__main__':
    gradient_check()
    example_linear_regression()
    example_classification()
