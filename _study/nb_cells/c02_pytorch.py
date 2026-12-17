CELLS = [
    ('md', r'''
## §2 PyTorch 入门

对应原书第 2 章：自动微分、梯度模式、数据加载、`nn.Module`、优化器、训练模板与 checkpoint。
只会保留「讲清机制」的最小示例；像 `print(某个参数设备)` 这类碎屑代码已删去。
'''),

    ('md', r'''
### 2.1 自动微分：前向时动态建图，`backward()` 沿图反传

PyTorch 不做符号求导：前向计算时一边算结果一边记录 `grad_fn`，调用 `backward()` 时从输出往回按链式法则传递梯度。
'''),

    ('code', r'''# 叶子张量：requires_grad=True 才会被 autograd 追踪
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.tensor([1.0, 2.0, 3.0, 4.0])

q = x.dot(y)      # q = x·y，是中间节点，会记录 grad_fn
z = q.cos()       # z 是标量，可以直接 backward()
print('z =', round(z.item(), 4), '| z.grad_fn =', z.grad_fn)
print('q.grad_fn =', q.grad_fn)

z.backward()      # 标量输出默认从上游梯度 1 开始反传
# 解析验证：dz/dx = -sin(q) * y
print('x.grad   =', x.grad)
print('expected =', -torch.sin(q.detach()) * y)
'''),

    ('code', r'''# (1) 非标量输出：必须显式给出上游梯度，或先规约成标量
x = torch.arange(1.0, 5.0, requires_grad=True)
y = torch.tensor([1.0, 2.0, 3.0, 4.0])
out = x * y
try:
    out.backward()
except RuntimeError as e:
    print('非标量直接 backward 报错:', str(e).splitlines()[0])

out.sum().backward()                 # 做法一：规约成标量
print('after sum():', x.grad)
x.grad = None                        # 梯度默认累加，验证前手动清零

out.backward(gradient=torch.ones_like(out))   # 做法二：传入上游梯度
print('with gradient:', x.grad)

# (2) 高阶导数：create_graph=True 让求导本身也进入计算图
t = torch.tensor(2.0, requires_grad=True)
u = t ** 3
du = torch.autograd.grad(u, t, create_graph=True)[0]   # du/dt = 3t^2
d2u = torch.autograd.grad(du, t)[0]                    # d2u/dt^2 = 6t
print('u=%.1f, du/dt=%.1f, d2u/dt2=%.1f' % (u, du, d2u))
'''),

    ('code', r'''# 梯度记录模式：训练默认记录；验证用 no_grad；纯推理用更彻底的 inference_mode
w = torch.randn(4, 3, requires_grad=True)

with torch.no_grad():
    y1 = w @ torch.ones(3)
print('no_grad        -> requires_grad:', y1.requires_grad)

with torch.inference_mode():
    y2 = w @ torch.ones(3)
print('inference_mode -> requires_grad:', y2.requires_grad)
# no_grad / inference_mode 只控制是否建图，不改变 model.train()/eval() 的行为
'''),

    ('md', r'''
### 2.3 数据加载：`Dataset` 定义单个样本，`DataLoader` 组成 mini-batch

变长序列必须自定义 `collate_fn` 做 padding；`num_workers` 让加载与计算并行，`persistent_workers` 避免每个 epoch 重启 worker，`pin_memory` 加速 Host→GPU 拷贝。
'''),

    ('code', r'''class VariableLengthDataset(Dataset):
    """每个样本是一条长度不同的 1D 序列。"""

    def __init__(self, lengths: list[int]):
        self.lengths = lengths

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, idx: int) -> Tensor:
        return torch.arange(self.lengths[idx], dtype=torch.float32)


def pad_collate_fn(batch: list[Tensor]) -> tuple[Tensor, Tensor]:
    """把变长样本 pad 到批内最大长度，并返回有效位置掩码。"""
    max_len = max(len(x) for x in batch)
    padded = torch.zeros(len(batch), max_len)                     # 用 0 补齐
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)     # True 表示真实 token
    for i, seq in enumerate(batch):
        padded[i, : len(seq)] = seq
        mask[i, : len(seq)] = True
    return padded, mask


ds = VariableLengthDataset([3, 5, 2, 7])
dl = DataLoader(
    ds,
    batch_size=2,
    shuffle=True,                       # 训练集打乱，验证集通常不打乱
    collate_fn=pad_collate_fn,
    num_workers=0,                      # 数据加载异步并行进程数
    pin_memory=torch.cuda.is_available(),  # 放进锁页内存，加速 H2D 拷贝
)
xb, mb = next(iter(dl))
print('padded batch:', tuple(xb.shape), '| valid mask:\n', mb.int())
'''),

    ('md', r'''
### 2.4 `nn.Module`：参数、缓冲区与子模块的容器

`Parameter` 会被优化器更新、进入 `state_dict`；`Buffer` 属于模型状态但不训练（如 running mean），也会随 `.to(device)` 迁移；`persistent=False` 的 buffer 不写进 `state_dict`。
'''),

    ('code', r'''class ScaledLinear(nn.Module):
    """把 nn.Module 的几个核心概念放进同一个类里。"""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        # 参数：需要被优化器更新
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        # 缓冲区：属于状态、不训练，随模型迁移设备
        self.register_buffer('input_mean', torch.zeros(in_features))
        self.register_buffer('tmp_mask', torch.ones(in_features, dtype=torch.bool), persistent=False)
        # 子模块：train()/eval() 会递归切换其行为
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, x: Tensor) -> Tensor:
        x = x - self.input_mean                 # 读取 buffer
        x = x @ self.weight.T + self.bias
        return self.dropout(x)


model = ScaledLinear(4, 2)
print('parameters:', [n for n, _ in model.named_parameters()])
print('buffers   :', [n for n, _ in model.named_buffers()])
print('state_dict keys:', list(model.state_dict().keys()))  # persistent=False 的 tmp_mask 不出现

# 嵌套与顺序容器：子模块的参数、设备、模式都会被递归管理
net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
print('modules:', [type(m).__name__ for m in net.modules()])
'''),

    ('md', r'''
### 2.5 优化器：`zero_grad` → `backward` → `step`，以及参数组

`backward()` 只算梯度，`optimizer.step()` 才改参数；梯度默认累加，所以更新前必须清零（不清零即梯度累积）。参数组允许不同层用不同学习率 / weight decay。
'''),

    ('code', r'''torch.manual_seed(0)
lin = nn.Linear(3, 1)
opt = torch.optim.SGD(lin.parameters(), lr=0.1)
x = torch.randn(8, 3)
y = torch.randn(8, 1)

# 手动验证 step() 确实按 θ ← θ − lr·g 修改了参数
before = lin.weight.detach().clone()
opt.zero_grad(set_to_none=True)
F.mse_loss(lin(x), y).backward()
opt.step()
diff = (before - lin.weight.detach()).abs().max().item()
print('parameter changed by step():', diff > 0)

# 参数组：对 bias 关闭 weight decay（实践中通常只对权重矩阵做衰减）
net = nn.Sequential(nn.Linear(3, 8), nn.ReLU(), nn.Linear(8, 1))
opt2 = torch.optim.AdamW([
    {'params': [p for n, p in net.named_parameters() if n.endswith('weight')], 'weight_decay': 0.01},
    {'params': [p for n, p in net.named_parameters() if n.endswith('bias')], 'weight_decay': 0.0},
], lr=1e-3)
print('param groups:', [(len(g['params']), g['weight_decay']) for g in opt2.param_groups])
'''),

    ('md', r'''
### 2.6–2.7 训练循环模板与 checkpoint

训练模板直接复用 §0.1 的 `train_one_epoch` / `evaluate`。续训时 **只保存模型权重远远不够**：Adam 的一阶 / 二阶矩等优化器状态也必须保存，否则恢复后 loss 曲线会跳变。
'''),

    ('code', r'''torch.manual_seed(0)
train_ds = TensorDataset(torch.randn(256, 8), torch.randint(0, 3, (256,)))
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 3)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

train_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
eval_loss, eval_acc = evaluate(model, train_dl, loss_fn, device)
print(f'train_loss={train_loss:.4f} | eval_loss={eval_loss:.4f} | acc={eval_acc:.2%}')

# ---- 保存完整训练状态（模型 + 优化器 + 进度）----
ckpt_path = Path('mnist-mlp-checkpoint.pt')
ckpt = {
    'epoch': 1,
    'model': model.state_dict(),
    'optimizer': optimizer.state_dict(),   # Adam 的矩估计等状态，续训必需
    'torch_rng': torch.get_rng_state(),    # 可选：恢复随机数状态
}
torch.save(ckpt, ckpt_path)

# ---- 恢复：先重建结构，再 load_state_dict ----
restored = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 3)).to(device)
opt_restored = torch.optim.AdamW(restored.parameters(), lr=1e-3)
# 本地可信文件：weights_only=False 才能完整还原 optimizer 中的 defaultdict 等对象
state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
restored.load_state_dict(state['model'])
opt_restored.load_state_dict(state['optimizer'])
print('resumed from epoch', state['epoch'], '| weights equal:',
      all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters())))
ckpt_path.unlink(missing_ok=True)   # 清理临时文件
'''),
]
