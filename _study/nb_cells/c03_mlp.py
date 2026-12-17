CELLS = [
    ('md', r'''
## §3 多层感知机（MLP）

对应原书第 3 章：用 NumPy 从零实现 Linear、ReLU、Softmax+CrossEntropy 与 MLP，在 MNIST 上训练，再用中心差分做梯度检查，最后换成 PyTorch 实现。
'''),

    ('md', r'''
### 3.2–3.5 NumPy 手写 MLP

约定每个模块实现 `forward` / `backward`，参数是同时保存 `data` 与 `grad` 的 `Parameter`；`backward` 接收上游梯度、填入自身参数梯度并返回对输入的梯度。线性层反传三条公式：`dX = G Wᵀ`、`dW = Xᵀ G`、`db = Σ G`。
'''),

    ('code', r'''rng = np.random.default_rng(42)


class Parameter:
    """NumPy 版可学习参数：数据与梯度同形保存。"""

    def __init__(self, data: np.ndarray):
        self.data = data
        self.grad = np.zeros_like(data)


class Module:
    """极简模块基类：统一 forward 调用约定。"""

    def __call__(self, *args):
        return self.forward(*args)

    def parameters(self) -> list[Parameter]:
        return []


class Linear(Module):
    """Y = XW + b，X:(B, D_in)，W:(D_in, D_out)。"""

    def __init__(self, in_features: int, out_features: int):
        # He 初始化：适配 ReLU，使前向输出方差大致不随宽度爆炸
        scale = np.sqrt(2.0 / in_features)
        self.weight = Parameter((rng.standard_normal((in_features, out_features)) * scale).astype(np.float32))
        self.bias = Parameter(np.zeros(out_features, dtype=np.float32))
        self.x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x                                  # 反向传播需要用到输入
        return x @ self.weight.data + self.bias.data

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        self.weight.grad = self.x.T @ grad_out      # dL/dW = Xᵀ G
        self.bias.grad = grad_out.sum(axis=0)       # dL/db = 沿 batch 求和
        return grad_out @ self.weight.data.T        # dL/dX = G Wᵀ

    def parameters(self) -> list[Parameter]:
        return [self.weight, self.bias]


class ReLU(Module):
    """逐元素非线性：保留正半轴，反向只把梯度透传给前向为正的位置。"""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_out: np.ndarray) -> np.ndarray:
        return grad_out * self.mask
'''),

    ('code', r'''class SoftmaxCrossEntropy(Module):
    """把 logits 变成概率分布并计算交叉熵；forward 返回标量 loss。"""

    def forward(self, logits: np.ndarray, labels: np.ndarray) -> float:
        self.labels = labels
        # 减去每行最大值防止 exp 溢出（不影响 softmax 结果）
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        self.probs = exp / exp.sum(axis=1, keepdims=True)
        n = len(logits)
        return float(-np.log(self.probs[np.arange(n), labels] + 1e-12).mean())

    def backward(self) -> np.ndarray:
        # softmax 与交叉熵合并后的经典结果：dL/dZ = (P − Y) / B
        n = len(self.labels)
        grad = self.probs.copy()
        grad[np.arange(n), self.labels] -= 1.0
        self.grad = grad / n
        return self.grad


class MLP(Module):
    """两层 MLP：Linear → ReLU → Linear → SoftmaxCrossEntropy。"""

    def __init__(self, input_dim=784, hidden_dim=256, num_classes=10):
        self.fc1 = Linear(input_dim, hidden_dim)
        self.relu = ReLU()
        self.fc2 = Linear(hidden_dim, num_classes)
        self.loss_fn = SoftmaxCrossEntropy()

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.fc2(self.relu(self.fc1(x)))

    def loss(self, x: np.ndarray, labels: np.ndarray) -> float:
        return self.loss_fn(self.forward(x), labels)

    def backward(self) -> None:
        # 按前向的逆序传播：损失 → fc2 → ReLU → fc1
        grad = self.loss_fn.backward()
        grad = self.fc2.backward(grad)
        grad = self.relu.backward(grad)
        self.fc1.backward(grad)

    def parameters(self) -> list[Parameter]:
        return self.fc1.parameters() + self.fc2.parameters()


class SGD:
    """最朴素的随机梯度下降：θ ← θ − lr·∇θ。"""

    def __init__(self, parameters: list[Parameter], lr: float = 0.1):
        self.params = parameters
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad
'''),

    ('md', r'''
### 3.6 在 MNIST 上训练

数据加载借用 `torchvision`（只取数组，训练仍全用 NumPy）；下载失败时退回随机数据，只为演示流程。
'''),

    ('code', r'''def load_mnist_numpy() -> tuple[np.ndarray, np.ndarray]:
    """返回 (X:(N,784) float32 归一化到 [0,1], y:(N,) int)。"""
    try:
        from torchvision import datasets

        ds = datasets.MNIST(root='./data', train=True, download=True)
        X = ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
        y = ds.targets.numpy().astype(np.int64)
    except Exception as exc:                       # 离线环境兜底
        print('未能获取 MNIST，使用随机数据演示:', exc)
        X = rng.standard_normal((4000, 784)).astype(np.float32)
        y = rng.integers(0, 10, size=4000)
    return X, y


X_train, y_train = load_mnist_numpy()
model_np = MLP(input_dim=784, hidden_dim=256, num_classes=10)
optimizer_np = SGD(model_np.parameters(), lr=0.1)

batch_size, num_epochs = 128, 3
for epoch in range(1, num_epochs + 1):
    perm = rng.permutation(len(X_train))           # 每个 epoch 重新打乱
    running_loss = 0.0
    for start in range(0, len(X_train), batch_size):
        idx = perm[start : start + batch_size]
        xb, yb = X_train[idx], y_train[idx]
        loss = model_np.loss(xb, yb)               # forward + loss
        optimizer_np.zero_grad()                   # 清空上一批梯度
        model_np.backward()                        # backward
        optimizer_np.step()                        # update
        running_loss += loss * len(idx)
    acc = (model_np.forward(X_train[:2000]).argmax(axis=1) == y_train[:2000]).mean()
    print(f'epoch {epoch}: loss={running_loss / len(X_train):.4f} acc={acc:.3f}')
'''),

    ('md', r'''
### 3.7 梯度检查：中心差分 vs 解析梯度

`∂L/∂θ_i ≈ (L(θ_i+ε) − L(θ_i−ε)) / 2ε`。用 float64 计算，因为中心差分的截断误差要求高精度；相对误差在 `1e-6` 量级即可认为 `backward` 写对了。
'''),

    ('code', r'''def numerical_gradient(f, x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """对 x 的每个元素做中心差分，返回与 x 同形的数值梯度。"""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=['multi_index'])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        f_pos = f(x)
        x[idx] = old - eps
        f_neg = f(x)
        x[idx] = old                              # 还原，避免影响后续元素
        grad[idx] = (f_pos - f_neg) / (2 * eps)
        it.iternext()
    return grad


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1e-8, np.max(np.abs(a) + np.abs(b))))


# 用 float64 的小网络对照：Linear 的 dW、db 以及 ReLU 的输入梯度
rng64 = np.random.default_rng(0)
lin = Linear(4, 3)
lin.weight.data = lin.weight.data.astype(np.float64)
lin.bias.data = lin.bias.data.astype(np.float64)
x64 = rng64.standard_normal((5, 4))
y64 = rng64.integers(0, 3, size=5)
ce = SoftmaxCrossEntropy()

ce(lin.forward(x64), y64)
lin.backward(ce.backward())                       # 解析梯度写入 weight.grad / bias.grad

def loss_w(W: np.ndarray) -> float:                # 固定其它变量，只把 W 当自变量
    return ce(x64 @ W + lin.bias.data, y64)

def loss_b(b: np.ndarray) -> float:
    return ce(x64 @ lin.weight.data + b, y64)

print('dW rel err: %.2e' % relative_error(lin.weight.grad, numerical_gradient(loss_w, lin.weight.data.copy())))
print('db rel err: %.2e' % relative_error(lin.bias.grad, numerical_gradient(loss_b, lin.bias.data.copy())))

# 完整 MLP 的参数梯度也可以同样校验（此处只抽 fc2.weight 演示）
model_chk = MLP(4, 8, 3)
for p in model_chk.parameters():
    p.data = p.data.astype(np.float64)
x_small = rng64.standard_normal((5, 4))
y_small = rng64.integers(0, 3, size=5)
model_chk.loss(x_small, y_small)
model_chk.backward()
fc2 = model_chk.fc2
def loss_fc2(W: np.ndarray) -> float:
    h = model_chk.relu(model_chk.fc1(x_small))
    return ce(h @ W + fc2.bias.data, y_small)
print('fc2.W rel err: %.2e' % relative_error(fc2.weight.grad, numerical_gradient(loss_fc2, fc2.weight.data.copy())))
'''),

    ('md', r'''
### 3.8 PyTorch 版：同一套数学，反向传播交给 autograd

结构与 NumPy 版一一对应：`nn.Linear` ↔ `Linear`，`nn.ReLU` ↔ `ReLU`，`nn.CrossEntropyLoss` ↔ `SoftmaxCrossEntropy`，`loss.backward()` 代替手写 `backward`。
'''),

    ('code', r'''class TorchMLP(nn.Module):
    def __init__(self, input_dim: int = 784, hidden_dim: int = 256, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# 用 torchvision 取 MNIST；不可用时退回随机张量
try:
    from torchvision import datasets, transforms

    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root='./data', train=True, download=True, transform=tfm)
    train_ds = Subset(train_ds, range(10000))   # 取子集，CPU 上也能快速跑完
    # ToTensor 得到 (1,28,28)，展平为 784 维向量
    train_dl = DataLoader(
        train_ds, batch_size=128, shuffle=True,
        collate_fn=lambda batch: (
            torch.stack([b[0].reshape(-1) for b in batch]),
            torch.tensor([b[1] for b in batch]),
        ),
    )
except Exception as exc:
    print('未能获取 MNIST，使用随机数据演示:', exc)
    tmp = TensorDataset(torch.randn(2000, 784), torch.randint(0, 10, (2000,)))
    train_dl = DataLoader(tmp, batch_size=128, shuffle=True)

model_t = TorchMLP().to(device)
optimizer_t = torch.optim.SGD(model_t.parameters(), lr=0.1)
loss_fn_t = nn.CrossEntropyLoss()

for epoch in range(1, 3):
    loss = train_one_epoch(model_t, train_dl, optimizer_t, loss_fn_t, device)
    _, acc = evaluate(model_t, train_dl, loss_fn_t, device)
    print(f'epoch {epoch}: loss={loss:.4f} acc={acc:.3f}')
'''),
]
