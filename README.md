# mini_dl

A minimal deep learning framework built from scratch with NumPy, featuring automatic differentiation.

## 项目结构

```
mini_dl/
├── tensor.py          # Tensor + Autograd — 计算图与反向传播
├── functional.py      # 激活函数 & 损失函数 (relu, sigmoid, softmax, cross_entropy)
├── nn/
│   ├── module.py      # Module 基类（参数注册、梯度清零）
│   ├── linear.py      # Linear 全连接层
│   └── activation.py  # ReLU, Sigmoid 层封装
├── optim/
│   └── sgd.py         # SGD 优化器
├── loss/
│   └── mse.py         # MSELoss
└── examples/
    └── train_mlp.py   # 训练示例（线性回归 + MLP 二分类）
```

## 快速开始

```bash
# 在 mini_dl 的父目录中运行（不是 mini_dl 目录内部）
cd /path/to/parent/dir   # 例如: cd d:/Internship/MindSpore/Learning
python -m mini_dl.examples.train_mlp
```

## 使用示例

### 线性回归

```python
from mini_dl.nn import Linear
from mini_dl.optim import SGD
from mini_dl.loss import MSELoss
import mini_dl as mdl
import numpy as np

# 合成数据: y = 2x + 1 + noise
x_data = np.random.randn(100, 1)
y_data = 2 * x_data + 1 + 0.1 * np.random.randn(100, 1)

model = Linear(1, 1)
optimizer = SGD(model.parameters(), lr=0.1)

for _ in range(100):
    x = mdl.Tensor(x_data, requires_grad=False)
    y = mdl.Tensor(y_data, requires_grad=False)

    pred = model(x)
    loss = MSELoss()(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### MLP 二分类

```python
from mini_dl.nn import Linear, ReLU, Module
from mini_dl.optim import SGD
from mini_dl import functional as F
import mini_dl as mdl

class MLP(Module):
    def __init__(self):
        self.fc1 = Linear(2, 16)
        self.relu = ReLU()
        self.fc2 = Linear(16, 2)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = MLP()
optimizer = SGD(model.parameters(), lr=0.5)

logits = model(xs)
loss = F.cross_entropy(logits, ys)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

## 核心 API

| 模块 | 说明 |
|------|------|
| `Tensor(data, requires_grad=True)` | 张量，支持自动求导 |
| `tensor.backward()` | 反向传播计算梯度 |
| `Module` | 基类，提供 `parameters()` 和 `zero_grad()` |
| `Linear(in, out)` | 全连接层 |
| `ReLU() / Sigmoid()` | 激活函数层 |
| `SGD(params, lr)` | 随机梯度下降优化器 |
| `MSELoss()` | 均方误差损失 |
| `F.cross_entropy(pred, target)` | 交叉熵损失（含 softmax）|
| `F.relu / F.sigmoid / F.tanh / F.softmax` | 函数式激活 |

## 支持的操作

`+` `-` `*` `/` `**` `@` `sum()` `mean()` `reshape()` `transpose()` `exp()` `log()`

## 依赖

- Python >= 3.8
- NumPy
