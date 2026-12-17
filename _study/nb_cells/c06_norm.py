CELLS = [
    ('md', r'''
## §6 正则化与归一化

对应原书第 6 章。这里做了两处去重：

1. BatchNorm / LayerNorm / InstanceNorm / GroupNorm 在原书里各写了一份 50 行左右的手工实现，代码几乎一样，只是统计维度不同 → 统一成一个“先 reshape、再对最后一维标准化”的函数；BatchNorm 因为有 running stats 单独保留。
2. 各种 `*1d/*2d/*3d`、`train()/eval()` 行为重复演示的片段删去。
'''),

    ('md', r'''
### 6.2 Dropout：inverted dropout

训练时按保留概率采样 mask，并把保留的激活**除以保留概率**，使输出期望与输入一致；因此推理时只需关闭 dropout，不需要再做缩放。
'''),

    ('code', r'''def inverted_dropout(x: Tensor, p: float, training: bool) -> Tensor:
    """手写 inverted dropout：p 是被丢弃的概率。"""
    if not training or p == 0.0:
        return x
    keep = 1.0 - p
    mask = (torch.rand_like(x) < keep).to(x.dtype)   # 伯努利 mask
    return x * mask / keep                           # 除以保留概率以保持期望不变


x = torch.ones(100_000)
train_out = inverted_dropout(x, p=0.3, training=True)
print('train:  mean =', round(train_out.mean().item(), 4), '| zero ratio =',
      round((train_out == 0).float().mean().item(), 3))
print('eval:   unchanged =', torch.equal(inverted_dropout(x, 0.3, training=False), x))
# 实际使用 nn.Dropout(p)，其行为与上面完全一致；model.eval() 会把它切到推理行为
'''),

    ('md', r'''
### 6.3–6.8 归一化方法的统一视角

五种方法公式几乎一样：`y = γ·(x − μ)/√(σ² + ε) + β`，**唯一区别是“哪些元素放在一起算 μ、σ”**。对 `(N, C, H, W)`：

| 方法 | 统计集合 | 形状技巧 |
|---|---|---|
| BatchNorm | 固定通道，跨 `N, H, W` 统计（另需 running stats） | 对 `(0,2,3)` 维求均值方差 |
| LayerNorm | 固定样本，跨 `C, H, W`（或最后 k 维） | reshape 为 `(N, 1, C·H·W)` |
| InstanceNorm | 固定样本与通道，只看 `H, W` | reshape 为 `(N·C, 1, H·W)` |
| GroupNorm | 每样本分 G 组，组内跨 `C/G, H, W` | reshape 为 `(N, G, C/G·H·W)` |
| RMSNorm | 同 LayerNorm 的统计范围，但不减均值 | `x / √mean(x²)` |

LayerNorm / InstanceNorm / GroupNorm 用**同一份实现**：
'''),

    ('code', r'''def manual_normalize(x: Tensor, kind: str, num_groups: int = 4, eps: float = 1e-5) -> Tensor:
    """一份代码覆盖 LN / IN / GN：先 reshape 让“被统计的维度”落在最后，再统一标准化。"""
    N, C, H, W = x.shape
    if kind == 'ln':                                   # 每个样本内部统计（这里取 (C,H,W)）
        y = x.reshape(N, 1, -1)
    elif kind == 'in':                                 # 每个样本、每个通道只看空间位置
        y = x.reshape(N * C, 1, -1)
    elif kind == 'gn':                                 # 每样本分 G 组，组内共享统计量
        y = x.reshape(N, num_groups, -1)
    else:
        raise ValueError(f'unknown kind: {kind}')

    mean = y.mean(dim=-1, keepdim=True)
    var = y.var(dim=-1, unbiased=False, keepdim=True)   # 标准化用总体方差（有偏）
    y = (y - mean) / torch.sqrt(var + eps)
    return y.reshape(N, C, H, W)


torch.manual_seed(0)
x = torch.randn(4, 8, 6, 6)
print('LayerNorm   diff:', (manual_normalize(x, 'ln') - F.layer_norm(x, (8, 6, 6))).abs().max().item())
print('InstanceNorm diff:', (manual_normalize(x, 'in') - F.instance_norm(x)).abs().max().item())
print('GroupNorm   diff:', (manual_normalize(x, 'gn', 4) - F.group_norm(x, 4)).abs().max().item())
# 注意：nn.GroupNorm(num_groups=1) ≈ LayerNorm(跨 C,H,W)，num_groups=C ≈ InstanceNorm
'''),

    ('md', r'''
### 6.3 BatchNorm：唯一需要 running stats 的归一化

训练时用当前 batch 的统计量归一化，同时用滑动平均更新 `running_mean / running_var`；推理时改用 running 统计量，所以 batch 很小时 BN 不稳定，且同一个样本的输出会受同批其他样本影响。
'''),

    ('code', r'''class ManualBatchNorm2d(nn.Module):
    """手工实现 BatchNorm2d：仿射参数 γ/β + 两个 running buffer。"""

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.weight = nn.Parameter(torch.ones(num_features))    # γ
        self.bias = nn.Parameter(torch.zeros(num_features))     # β
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            mean = x.mean(dim=(0, 2, 3))                        # 固定通道，跨 N,H,W
            var = x.var(dim=(0, 2, 3), unbiased=False)
            with torch.no_grad():                               # running stats 不求导
                self.running_mean.mul_(1 - self.momentum).add_(mean * self.momentum)
                self.running_var.mul_(1 - self.momentum).add_(var * self.momentum)
        else:
            mean, var = self.running_mean, self.running_var     # 推理用滑动平均
        x_hat = (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + self.eps)
        return self.weight[None, :, None, None] * x_hat + self.bias[None, :, None, None]


torch.manual_seed(0)
x = torch.randn(4, 8, 6, 6)
bn_ref, bn_manual = nn.BatchNorm2d(8), ManualBatchNorm2d(8)
print('train-mode diff:', (bn_ref(x) - bn_manual(x)).abs().max().item())
# 细微差别：nn.BatchNorm2d 更新 running_var 时用无偏方差(unbiased=True)，归一化本身用有偏方差；
# 推理前把统计量对齐即可完全一致
bn_ref.load_state_dict(bn_manual.state_dict(), strict=False)
bn_ref.eval(), bn_manual.eval()
print('eval-mode  diff:', (bn_ref(x) - bn_manual(x)).abs().max().item())
'''),

    ('code', r'''def rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """RMSNorm：不做均值中心化，只除以均方根；可学习参数只有逐元素缩放 weight。"""
    scaled = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return scaled if weight is None else scaled * weight


x = torch.randn(4, 16) + 3.0                          # 特意带一个非零均值
out = rms_norm(x)
print('input mean/std : %.3f / %.3f' % (x.mean().item(), x.std().item()))
print('output mean    : %.3f  ← 不保证为 0' % out.mean().item())
print('output rms     : %.3f  ← 稳定在 1 附近' % out.pow(2).mean().sqrt().item())
if hasattr(nn, 'RMSNorm'):
    ref = nn.RMSNorm(16, eps=1e-6)(x)
    print('diff vs nn.RMSNorm:', (rms_norm(x) - ref).abs().max().item())
# 这正是现代 LLM（LLaMA、Qwen 等）用 RMSNorm 的原因：少一次均值计算、无 bias、无 running stats
'''),
]
