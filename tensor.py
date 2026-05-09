"""Tensor with automatic differentiation (autograd)."""

import numpy as np


class Tensor:
    """A multidimensional array with automatic differentiation support."""

    def __init__(self, data, requires_grad=True, _children=(), _op=''):
        if isinstance(data, (int, float)):
            data = np.array(data)
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Tensor({self.data}, requires_grad={self.requires_grad})"

    # ---- autograd ----

    def backward(self):
        """Compute gradients via reverse-mode automatic differentiation."""
        if self.data.ndim != 0:
            raise RuntimeError("backward can only be called on a scalar tensor")
        topo = []
        visited = set()

        def _build(v):
            if v not in visited:
                visited.add(v)
                for p in v._prev:
                    _build(p)
                topo.append(v)

        _build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()

    # ---- broadcasting helper ----

    @staticmethod
    def _broadcast_backward(grad, original_shape):
        """Sum grad over axes that were broadcast to match original_shape."""
        # remove prepended dimensions
        while grad.ndim > len(original_shape):
            grad = grad.sum(axis=0)
        # sum over dimensions where original had size 1
        for i, dim in enumerate(original_shape):
            if dim == 1 and grad.shape[i] > 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad.reshape(original_shape).copy()

    # ---- unary ops ----

    def sum(self):
        out = Tensor(self.data.sum(), _children=(self,), _op='sum')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad * np.ones_like(self.data)
        out._backward = _backward
        return out

    def mean(self):
        n = self.data.size
        out = Tensor(self.data.mean(), _children=(self,), _op='mean')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad * np.ones_like(self.data) / n
        out._backward = _backward
        return out

    def reshape(self, *shape):
        out = Tensor(self.data.reshape(shape), _children=(self,), _op='reshape')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad.reshape(self.data.shape)
        out._backward = _backward
        return out

    def transpose(self, *axes):
        if not axes:
            axes = tuple(range(self.data.ndim)[::-1])
        out = Tensor(self.data.transpose(axes), _children=(self,), _op='transpose')
        inv = tuple(axes.index(i) for i in range(len(axes)))

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad.transpose(inv)
        out._backward = _backward
        return out

    def exp(self):
        out = Tensor(np.exp(self.data), _children=(self,), _op='exp')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad * out.data
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), _children=(self,), _op='log')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad / self.data
        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor(-self.data, _children=(self,), _op='neg')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += -out.grad
        out._backward = _backward
        return out

    # ---- binary ops ----

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, _children=(self, other), _op='add')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += Tensor._broadcast_backward(out.grad, self.data.shape)
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                other.grad += Tensor._broadcast_backward(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, _children=(self, other), _op='mul')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += Tensor._broadcast_backward(out.grad * other.data, self.data.shape)
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                other.grad += Tensor._broadcast_backward(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data @ other.data, _children=(self, other), _op='matmul')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad @ other.data.T
            if other.requires_grad:
                if other.grad is None:
                    other.grad = np.zeros_like(other.data)
                other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def __pow__(self, other):
        assert isinstance(other, (int, float)), "only scalar exponents are supported"
        out = Tensor(self.data ** other, _children=(self,), _op='pow')

        def _backward():
            if self.requires_grad:
                if self.grad is None:
                    self.grad = np.zeros_like(self.data)
                self.grad += out.grad * other * (self.data ** (other - 1))
        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return self * (1.0 / other)
        return self * (other ** -1.0)

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        return (-self) + other

    def __rmul__(self, other):
        return self * other

    def __rtruediv__(self, other):
        return Tensor(other) * (self ** -1.0)
