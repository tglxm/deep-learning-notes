CELLS = [
    ('md', r'''
## §10 高效 Attention：从 IO 瓶颈到 FlashAttention

对应原书第 10 章。原书把 FlashAttention 的实现放在 `dnnlpy.nn.functional`（`flash_attention_v1_forward / backward`），正文只负责调用与对照。为保持本 notebook 自包含，这里给出**无 mask 版前向**的精简参考实现，讲清两件事：算术强度（见 §12.2）与 **online softmax 的分块重标定**。

核心思想：标准 attention 必须把 `N×N` 的分数矩阵 `S` 与概率矩阵 `P` 写回 HBM 再读出来，长序列下 IO 成为瓶颈；FlashAttention 把 Q 分块，一边扫描 K/V 一边增量更新“行最大值 m、归一化分母 l、输出 O”，从不落地完整 `N×N` 矩阵。
'''),

    ('code', r'''def flash_attention_forward(q: Tensor, k: Tensor, v: Tensor, block_size: int = 32) -> Tensor:
    """分块 + online softmax 的注意力前向（无 mask），与标准 attention 数学等价。

    q, k, v: (B, H, N, D)
    """
    B, H, N, D = q.shape
    scale = 1.0 / math.sqrt(D)
    out = q.new_zeros(B, H, N, D)                            # 累计输出（未归一化）
    l = q.new_zeros(B, H, N, 1)                              # 累计分母 Σ exp(s − m)
    m = q.new_full((B, H, N, 1), float('-inf'))              # 当前行最大值

    for start in range(0, N, block_size):
        kj = k[:, :, start : start + block_size]             # 每次只取一块 K/V
        vj = v[:, :, start : start + block_size]
        s = (q @ kj.transpose(-2, -1)) * scale               # 局部块分数 (B, H, N, Bc)

        m_new = torch.maximum(m, s.max(dim=-1, keepdim=True).values)
        alpha = torch.exp(m - m_new)                         # 旧累积结果需要乘的“缩水”因子
        p = torch.exp(s - m_new)                             # 用新最大值计算局部 exp，防溢出
        l = l * alpha + p.sum(dim=-1, keepdim=True)          # 分母重标定后累加
        out = out * alpha + p @ vj                           # 分子同理
        m = m_new

    return out / l                                           # 最后统一除以分母


torch.manual_seed(0)
B, H, N, D = 2, 4, 128, 32
q, k, v = torch.randn(B, H, N, D), torch.randn(B, H, N, D), torch.randn(B, H, N, D)
ref = F.scaled_dot_product_attention(q, k, v)                # 标准（非分块）实现
out = flash_attention_forward(q, k, v, block_size=32)
print('max abs diff vs standard attention:', (out - ref).abs().max().item())
# 复杂度对比：
#   标准实现：显存 O(N²)（保存 S、P），需要多次 HBM 读写
#   FlashAttention：前向显存 O(N)，反向通过“重算”代替保存中间矩阵（用计算换显存）
'''),
]
