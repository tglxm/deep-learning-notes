CELLS = [
    ('md', r'''
## §4 优化算法

对应原书第 4 章。原书为每种优化器各写了一个约 50 行的 `Optimizer` 子类，骨架（遍历参数、取 `.grad`、`with torch.no_grad()`）完全重复。这里把它抽象成统一的 `minimize(step_rule, ...)`，每种优化器只写**更新公式本身**（3–6 行）。

演示问题：`f(θ) = ½‖θ − θ*‖²`，`θ* = (1, 1)`，解析梯度 `g = θ − θ*`。
'''),

    ('code', r'''def minimize(step_rule, init=(-5.0, 2.0), steps=40, lr=0.1):
    """统一的参数更新骨架：返回 θ 的轨迹。step_rule 签名 (theta, grad, state, lr)。"""
    theta = torch.tensor(init)
    target = torch.tensor([1.0, 1.0])
    state: dict = {}
    history = []
    for _ in range(steps):
        grad = theta - target                  # 二次函数梯度 ∇f(θ) = θ − θ*
        theta = step_rule(theta, grad, state, lr)
        history.append(theta.clone())
    return torch.stack(history)


def sgd(theta, grad, state, lr):
    """θ ← θ − η·g"""
    return theta - lr * grad


def momentum(theta, grad, state, lr, mu=0.9, nesterov=False):
    """v ← μv + g；Nesterov 则先在“往前看一步”的位置取梯度。"""
    v = state.get('v', torch.zeros_like(theta))
    g = grad + mu * v if nesterov else grad        # 二次函数下 lookahead 梯度 = g + μv
    v = mu * v + g
    state['v'] = v
    return theta - lr * v


for name, rule in [('SGD', sgd),
                   ('Momentum', lambda th, g, s, lr: momentum(th, g, s, lr)),
                   ('Nesterov', lambda th, g, s, lr: momentum(th, g, s, lr, nesterov=True))]:
    traj = minimize(rule, steps=40, lr=0.1)
    dist = (traj[-1] - torch.tensor([1.0, 1.0])).norm().item()
    print(f'{name:<9} final θ={traj[-1].tolist()}  ‖θ−θ*‖={dist:.2e}')
'''),

    ('code', r'''def adagrad(theta, grad, state, lr, eps=1e-8):
    """按历史梯度平方和缩放：更新越频繁的参数，步长越小。"""
    s = state.get('s', torch.zeros_like(theta)) + grad ** 2
    state['s'] = s                                  # 只增不减 → 后期学习率会趋近 0
    return theta - lr * grad / (torch.sqrt(s) + eps)


def rmsprop(theta, grad, state, lr, rho=0.9, eps=1e-8):
    """把累计和换成指数滑动平均，旧梯度会逐渐被遗忘。"""
    s = rho * state.get('s', torch.zeros_like(theta)) + (1 - rho) * grad ** 2
    state['s'] = s
    return theta - lr * grad / (torch.sqrt(s) + eps)


def adadelta(theta, grad, state, lr=None, rho=0.95, eps=1e-6):
    """同时维护梯度平方与更新量平方的滑动平均，用更新量尺度校准步长。"""
    s = rho * state.get('s', torch.zeros_like(theta)) + (1 - rho) * grad ** 2
    prev_delta = state.get('delta', torch.zeros_like(theta))
    u = rho * state.get('u', torch.zeros_like(theta)) + (1 - rho) * prev_delta ** 2
    delta = -torch.sqrt(u + eps) / torch.sqrt(s + eps) * grad
    state.update(s=s, u=u, delta=delta)
    return theta + delta                             # 已经自带步长，几乎不需要手设 lr


for name, rule in [('Adagrad', adagrad), ('RMSprop', rmsprop), ('Adadelta', adadelta)]:
    traj = minimize(rule, steps=60, lr=0.5 if name == 'Adagrad' else 0.05)
    dist = (traj[-1] - torch.tensor([1.0, 1.0])).norm().item()
    print(f'{name:<9} final θ={traj[-1].tolist()}  ‖θ−θ*‖={dist:.2e}')
'''),

    ('code', r'''def adam_step(theta, grad, state, lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, decoupled=True):
    """Adam / AdamW 合写：decoupled=True 时 weight decay 不进梯度（即 AdamW）。"""
    if wd > 0 and decoupled:
        theta = theta * (1 - lr * wd)                # AdamW：衰减只作用于参数本身
    if wd > 0 and not decoupled:
        grad = grad + wd * theta                     # 经典 Adam + L2：正则混进梯度

    t = state.get('t', 0) + 1                        # 步数，用于偏差修正
    m = b1 * state.get('m', torch.zeros_like(theta)) + (1 - b1) * grad       # 一阶矩：方向
    v = b2 * state.get('v', torch.zeros_like(theta)) + (1 - b2) * grad ** 2  # 二阶矩：尺度
    m_hat = m / (1 - b1 ** t)                        # 修正从 0 初始化导致的早期偏小
    v_hat = v / (1 - b2 ** t)
    state.update(t=t, m=m, v=v)
    return theta - lr * m_hat / (torch.sqrt(v_hat) + eps)


target = torch.tensor([1.0, 1.0])
for name, kw in [('Adam', dict(wd=0.0)),
                 ('Adam+L2', dict(wd=0.2, decoupled=False)),
                 ('AdamW', dict(wd=0.2, decoupled=True))]:
    traj = minimize(lambda th, g, s, lr: adam_step(th, g, s, lr, **kw), steps=60, lr=0.05)
    # 在强正则下：Adam 的 L2 被二阶矩重新缩放，AdamW 才是真正等强度地衰减参数
    print(f'{name:<8} final θ={[round(v, 4) for v in traj[-1].tolist()]}  ‖θ−θ*‖={((traj[-1] - target).norm().item()):.2e}')
'''),

    ('code', r'''def newton_schulz_5(G: Tensor, steps: int = 5, eps: float = 1e-7,
                     coeffs: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)) -> Tensor:
    """用 5 步 Newton–Schulz 迭代近似正交化：把矩阵的奇异值往 1 拉，替代昂贵的 SVD。"""
    a, b, c = coeffs
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)                          # 先归一化，保证迭代数值稳定
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)                       # 五次多项式近似 sign(x)
        X = a * X + B @ X
    return X.T if transposed else X


def muon(W: Tensor, grad: Tensor, state: dict, lr: float,
         mu: float = 0.95, wd: float = 0.1) -> Tensor:
    """Muon：先做动量，再对更新方向做正交化；只适用于 2D 权重矩阵。"""
    W = W * (1 - lr * wd)                             # 解耦 weight decay
    buffer = state.get('buf', torch.zeros_like(W))
    buffer = mu * buffer + grad
    state['buf'] = buffer
    direction = grad + mu * buffer                    # Nesterov 动量
    update = newton_schulz_5(direction)               # 正交化后的更新方向
    return W - lr * update


torch.manual_seed(0)
W = torch.randn(16, 16)
T = torch.randn(16, 16)
state = {}
for step in range(100):
    grad = W - T                                      # 损失 ½‖W−T‖_F² 的梯度
    W = muon(W, grad, state, lr=0.05)
print('Muon final ‖W−T‖_F =', round((W - T).norm().item(), 4))
# 说明：实际训练中 embedding / lm_head / 1D 参数仍用 AdamW，Muon 只用于隐层的二维权重矩阵
'''),

    ('md', r'''
### 4.9 学习率调度器

优化器决定「怎么更新」，scheduler 决定「这一步学习率是多少」。下面用同一起点对比三种常见 schedule。
'''),

    ('code', r'''def lr_curve(name: str, epochs: int = 10) -> list[float]:
    """在固定 10 个 epoch 内记录调度器给出的学习率。"""
    param = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([param], lr=0.1)
    if name == 'StepLR':
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=0.5)
    elif name == 'Cosine':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-3)
    elif name == 'Warmup+Cosine':
        warmup = 3

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup:                         # 前 3 个 epoch 线性升温
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, epochs - warmup)
            return 0.5 * (1 + math.cos(math.pi * progress))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    lrs = []
    for _ in range(epochs):
        opt.step()                                     # 空更新，只推进“epoch”
        lrs.append(round(opt.param_groups[0]['lr'], 4))
        sched.step()                                   # 调度器随 epoch 推进
    return lrs


for name in ('StepLR', 'Cosine', 'Warmup+Cosine'):
    print(f'{name:<14}', lr_curve(name))
# 其余常见调度器：MultiStepLR（指定 epoch 打折）、ExponentialLR（持续指数衰减）、
# ReduceLROnPlateau（指标停滞时再降）、OneCycleLR（先升后降）；以及 SequentialLR 可串联 warmup + cosine
'''),
]
