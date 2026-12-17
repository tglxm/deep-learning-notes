CELLS = [
    ('md', r'''
## §5 卷积神经网络

对应原书第 5 章：用循环从零实现多通道 `conv2d`、池化的前向与反向，再搭出 `SimpleCNN` 与 `LeNet`。原书中 `padding`/`stride` 的整数与二元组转换函数、各种形状校验片段统一收进辅助函数，不重复写出。
'''),

    ('md', r'''
### 5.2–5.3 从零实现 `Conv2d`

张量布局：`x:(N, C_in, H, W)`、`weight:(C_out, C_in, K_h, K_w)`、`out:(N, C_out, H_out, W_out)`；一个卷积核要覆盖全部输入通道，输出尺寸 `(H + 2P − K) // S + 1`。
'''),

    ('code', r'''def _pair(v):
    """把 int 或二元组统一成 (h, w)。"""
    return (v, v) if isinstance(v, int) else (v[0], v[1])


def conv2d_naive(x: Tensor, weight: Tensor, bias: Tensor | None = None,
                 stride: int | tuple[int, int] = 1,
                 padding: int | tuple[int, int] = 0) -> Tensor:
    """四层循环版二维卷积（互相关），支持 batch、多通道、stride、padding。"""
    sh, sw = _pair(stride)
    ph, pw = _pair(padding)
    N, Cin, H, W = x.shape
    Cout, _, Kh, Kw = weight.shape
    Hout = (H + 2 * ph - Kh) // sh + 1
    Wout = (W + 2 * pw - Kw) // sw + 1

    x_pad = F.pad(x, (pw, pw, ph, ph))                # 四周补 0
    out = x.new_zeros(N, Cout, Hout, Wout)
    for n in range(N):
        for k in range(Cout):
            for i in range(Hout):
                for j in range(Wout):
                    # 取出局部窗口，与第 k 个卷积核（全部输入通道）逐元素乘再求和
                    window = x_pad[n, :, i * sh : i * sh + Kh, j * sw : j * sw + Kw]
                    val = (window * weight[k]).sum()
                    if bias is not None:
                        val = val + bias[k]
                    out[n, k, i, j] = val
    return out


torch.manual_seed(0)
x = torch.randn(2, 3, 8, 8)
w = torch.randn(4, 3, 3, 3)
b = torch.randn(4)
ref = F.conv2d(x, w, b, stride=2, padding=1)          # PyTorch 高性能实现作为参照
out = conv2d_naive(x, w, b, stride=2, padding=1)
print('shape:', tuple(out.shape), '| max abs diff vs F.conv2d:',
      (out - ref).abs().max().item())
'''),

    ('md', r'''
### 5.4 池化：Max / Avg 的前向与反向

池化无可学习参数、不混合通道。MaxPool 反传时梯度只回传到前向取到最大值的位置，AvgPool 则把梯度均摊到窗口内每个位置。
'''),

    ('code', r'''def max_pool2d_naive(x: Tensor, kernel_size: int = 2, stride: int = 2):
    """返回 (池化输出, 每个输出位置在窗口内的 argmax 下标)，供反向传播使用。"""
    N, C, H, W = x.shape
    Ho = (H - kernel_size) // stride + 1
    Wo = (W - kernel_size) // stride + 1
    out = x.new_empty(N, C, Ho, Wo)
    argmax = torch.empty(N, C, Ho, Wo, dtype=torch.long)
    for i in range(Ho):
        for j in range(Wo):
            window = x[:, :, i * stride : i * stride + kernel_size,
                         j * stride : j * stride + kernel_size].reshape(N, C, -1)
            vals, idx = window.max(dim=-1)             # 保留局部最强响应
            out[:, :, i, j] = vals
            argmax[:, :, i, j] = idx
    return out, argmax


def max_pool2d_backward(grad_out: Tensor, argmax: Tensor, x_shape, kernel_size: int = 2, stride: int = 2) -> Tensor:
    """把梯度路由回前向取到最大值的位置。"""
    grad_in = torch.zeros(x_shape, dtype=grad_out.dtype)
    N, C, Ho, Wo = grad_out.shape
    for n in range(N):
        for c in range(C):
            for i in range(Ho):
                for j in range(Wo):
                    a = argmax[n, c, i, j].item()
                    r = i * stride + a // kernel_size   # 窗口内下标 → 原图坐标
                    col = j * stride + a % kernel_size
                    grad_in[n, c, r, col] += grad_out[n, c, i, j]
    return grad_in


x = torch.randn(2, 3, 8, 8)
out_np, idx = max_pool2d_naive(x, 2, 2)
ref = F.max_pool2d(x, kernel_size=2, stride=2)
print('forward max diff:', (out_np - ref).abs().max().item())

x_req = x.clone().requires_grad_(True)
g = torch.randn_like(ref)
F.max_pool2d(x_req, 2, 2).backward(g)                  # autograd 的参照梯度
gin = max_pool2d_backward(g, idx, x.shape, 2, 2)
print('backward max diff:', (gin - x_req.grad).abs().max().item())
# AvgPool 的思路相同：前向对窗口取平均，反向把上游梯度均分到窗口内每个位置
'''),

    ('md', r'''
### 5.5–5.6 搭建 CNN：`SimpleCNN` 与 `LeNet`

两种写法对比：`SimpleCNN` 用 `Conv-BN-ReLU-Pool` 块 + 全局平均池化 + 线性头（现代做法，参数量小）；`LeNet` 保留原始的 `Conv-Pool-FC` 结构（早期模板）。
'''),

    ('code', r'''class ConvBlock(nn.Module):
    """Conv3x3 → BatchNorm → ReLU → MaxPool：现代 CNN 的基本单元。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        return self.pool(F.relu(self.bn(self.conv(x))))


class SimpleCNN(nn.Module):
    """两层卷积块 + 全局平均池化 + 线性分类头。"""

    def __init__(self, in_ch=1, num_classes=10, widths=(16, 32)):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(in_ch, widths[0]), ConvBlock(widths[0], widths[1]))
        self.gap = nn.AdaptiveAvgPool2d(1)             # (N, C, H, W) → (N, C, 1, 1)
        self.classifier = nn.Linear(widths[1], num_classes)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        x = self.gap(x).flatten(1)                     # 每个通道汇总成一个特征
        return self.classifier(x)


class LeNet(nn.Module):
    """LeNet-5 的简化版：两次 Conv+Pool，再接三层全连接（输入 1×28×28，padding 保持尺寸）。"""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(), nn.AvgPool2d(2),   # 28→14
            nn.Conv2d(6, 16, kernel_size=5),           nn.Sigmoid(), nn.AvgPool2d(2),   # 10→5
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
            nn.Linear(120, 84),         nn.Sigmoid(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x))


for net in (SimpleCNN(), LeNet()):
    n_params = sum(p.numel() for p in net.parameters())
    logits = net(torch.randn(2, 1, 28, 28))
    print(f'{type(net).__name__:<10} params={n_params:>6}  logits={tuple(logits.shape)}')
# 训练方式与 MLP 完全一致：复用 §0.1 的 train_one_epoch / evaluate
'''),
]
