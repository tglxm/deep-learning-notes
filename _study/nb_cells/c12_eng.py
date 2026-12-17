CELLS = [
    ('md', r'''
## §12 大模型训练工程

对应原书第 12 章。顺序：显存账本 → roofline 性能模型 → profiling 找瓶颈 → 混合精度 → 梯度累积 → 激活重算 → 现代 attention API → Triton → 分布式（DDP / FSDP）与分布式 checkpoint。
原书中多个“在一个小模型上反复搭训练循环”的演示单元，只保留每种技术最有代表性的那一个。
'''),

    ('md', r'''
### 12.1 显存账本：模型状态 + 激活 + 运行时开销

一个参数在 BF16 训练（Adam）下要背 2B 参数 + 2B 梯度 + 4B 一阶矩 + 4B 二阶矩 = 12 B；如果维护 FP32 主权重再加 4 B。显存不够时，先算这部分再看激活。
'''),

    ('code', r'''def model_state_gib(num_params_b: float, param_bytes=2, grad_bytes=2,
                    master_bytes=0, m_bytes=4, v_bytes=4) -> float:
    """估算模型状态显存（单位 GiB）；num_params_b 以“十亿参数”为单位。"""
    n = num_params_b * 1e9
    items = {
        'parameters (BF16)': n * param_bytes,
        'gradients (BF16)': n * grad_bytes,
        'Adam first moment (FP32)': n * m_bytes,
        'Adam second moment (FP32)': n * v_bytes,
    }
    if master_bytes:
        items['FP32 master weights'] = n * master_bytes
    for k, v in items.items():
        print(f'  {k:<26}{v / 2**30:7.1f} GiB')
    total = sum(items.values()) / 2**30
    print(f'  {"total":<26}{total:7.1f} GiB  ({(param_bytes+grad_bytes+master_bytes+m_bytes+v_bytes)} B/param)')
    return total


print('7B 模型（BF16 + Adam）：')
_ = model_state_gib(7.0)          # 仅“模型状态”就约 78 GiB，单卡装不下，还没算激活
print('7B 模型（+FP32 主权重，如 ZeRO/FSDP 混合精度常见配置）：')
_ = model_state_gib(7.0, master_bytes=4)
# 激活显存还与 batch、序列长度、层数相关：attention 的 QKV、N×N 注意力矩阵、MLP 中间结果，
# 以及 PyTorch 分配器缓存、临时 buffer 等“runtime memory”，所以理论估算只能当下界参考
'''),

    ('md', r'''
### 12.2 FLOPs、Memory 与 Arithmetic Intensity

算术强度 `I = FLOPs / Bytes`，与硬件 ridge point（算力/带宽）比较即可判断算子偏 compute-bound 还是 memory-bound。矩阵乘法强度高、逐元素算子强度极低，所以后者往往“计算量小却慢”。
'''),

    ('code', r'''def arithmetic_intensity(flops: float, n_bytes: float) -> float:
    return flops / n_bytes


# 例 1：BF16 的 M×K 乘 K×N 矩阵：FLOPs = 2MKN；读写 (MK+KN+MN) 个元素，每元素 2 字节
M = K = N = 4096
flops = 2 * M * K * N
bytes_moved = 2 * (M * K + K * N + M * N)
ai_gemm = arithmetic_intensity(flops, bytes_moved)
print(f'GEMM 4096³ : {flops/1e12:.1f} TFLOP, AI = {ai_gemm:.0f} FLOP/Byte  → 通常是 compute-bound')

# 例 2：逐元素加法 y = x + b：N 次加法，读 x、b 写 y，BF16 共 6N 字节
N_elem = 4096 * 4096
ai_add = arithmetic_intensity(N_elem, 6 * N_elem)
print(f'elementwise: FLOPs={N_elem/1e6:.1f}M,  AI = {ai_add:.2f} FLOP/Byte  → 必然是 memory-bound')

# 硬件 ridge point 参考：H100 SXM BF16 ~ 990 TFLOPS / 3.35 TB/s ≈ 295 FLOP/Byte
# 所以 AI 远低于 ridge point 时，优化方向是减少数据搬运（fusion、分块、降低精度），而不是堆算力
'''),

    ('md', r'''
### 12.3 Profiling：先问“时间花在哪”，再改代码

GPU kernel 异步执行：不 `synchronize()` 的简单计时可能只测到 kernel launch 的时间。用 `torch.profiler` 看算子级耗时表，用 timeline 看 CPU 与 GPU 谁在等谁。优化后必须回到同一 benchmark 复测。
'''),

    ('code', r'''torch.manual_seed(0)
prof_model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 256)).to(device)
prof_opt = torch.optim.AdamW(prof_model.parameters(), lr=1e-3)
xb = torch.randn(128, 256, device=device)

def one_step():
    prof_opt.zero_grad(set_to_none=True)
    loss = prof_model(xb).pow(2).mean()
    loss.backward()
    prof_opt.step()

one_step()                                    # 预热：首次运行包含 cuBLAS/内核加载开销
activities = [torch.profiler.ProfilerActivity.CPU]
if device.type == 'cuda':
    activities.append(torch.profiler.ProfilerActivity.CUDA)

with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
    for _ in range(5):
        one_step()
sort_key = 'self_cuda_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
print(prof.key_averages().table(sort_by=sort_key, row_limit=8))

# 只测 GPU 时间：用 Event 包住并 synchronize；想分区域计时可在 train step 里加 record_function('fwd')
if device.type == 'cuda':
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(10):
        one_step()
    end.record()
    torch.cuda.synchronize()                  # 等待 GPU 真正执行完
    print('avg step time: %.3f ms' % (start.elapsed_time(end) / 10))
'''),

    ('md', r'''
### 12.4 Mixed Precision：autocast + loss scaling

`torch.autocast` 让矩阵乘、线性层等算子自动走低精度，而 softmax、loss、规约等保持 FP32；FP16 指数位短、容易 underflow 到 0，因此需要 `GradScaler` 先放大 loss 再反向、更新前 unscale；BF16 动态范围接近 FP32，通常不需要 scaler（但最好同样走一遍 `scaler` 代码保持通用）。
'''),

    ('code', r'''torch.manual_seed(0)
amp_model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
amp_opt = torch.optim.AdamW(amp_model.parameters(), lr=1e-3)

# BF16 在 CUDA / CPU 上都可用；MPS 上用 FP16 并依赖 GradScaler
amp_dtype = torch.bfloat16 if device.type in ('cuda', 'cpu') else torch.float16
use_scaler = device.type == 'cuda' and amp_dtype == torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

xa = torch.randn(64, 32, device=device)
ya = torch.randint(0, 10, (64,), device=device)

with torch.autocast(device_type=device.type, dtype=amp_dtype):   # 只包住 forward（不含 loss 的敏感部分）
    logits = amp_model(xa)
    loss = F.cross_entropy(logits.float(), ya)                   # loss 用 FP32 计算更稳

amp_opt.zero_grad(set_to_none=True)
scaler.scale(loss).backward()                 # 放大梯度再反向（未启用 scaler 时等价于 loss.backward()）
scaler.unscale_(amp_opt)                      # 梯度裁剪前必须先反缩放到真实尺度
torch.nn.utils.clip_grad_norm_(amp_model.parameters(), max_norm=1.0)
scaler.step(amp_opt)                          # 检查 inf/nan，必要时跳过本次更新
scaler.update()                               # 动态调整放大系数
print('loss:', round(loss.item(), 4), '| amp dtype:', amp_dtype, '| scaler enabled:', scaler.is_enabled())
'''),

    ('md', r'''
### 12.5 梯度累积：显存不够时模拟大 batch

每个 micro-batch 都做 forward/backward，但不立刻 `zero_grad/step`。**关键细节**：如果 loss 用默认 mean，最后一个 micro-batch 不满或各 micro-batch token 数不等时权重会错；正确做法是用 `reduction='sum'` 累加后再除以整个大 batch 的 token（或样本）总数。
'''),

    ('code', r'''torch.manual_seed(0)
tiny = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10)).to(device)
tiny_opt = torch.optim.AdamW(tiny.parameters(), lr=1e-3)

accum_steps, micro_bsz = 4, 8
total_targets = accum_steps * micro_bsz          # 一个完整大 batch 的样本数；token-level 同理换成 token 总数

for micro in range(accum_steps):
    xb = torch.randn(micro_bsz, 32, device=device)        # 用随机数据模拟 micro-batch
    yb = torch.randint(0, 10, (micro_bsz,), device=device)
    logits = tiny(xb)
    loss_sum = F.cross_entropy(logits, yb, reduction='sum')   # 不在这里取平均
    (loss_sum / total_targets).backward()                     # 除以整个大 batch 的总量，梯度尺度才对
    if (micro + 1) % accum_steps == 0:
        tiny_opt.step()
        tiny_opt.zero_grad(set_to_none=True)

print('1 optimizer step per', accum_steps, 'micro-batches | effective batch =', total_targets)
# 注意：梯度累积省的是激活显存，不省计算——forward/backward 总量不变，micro-batch 变小还可能降低 GPU 利用率
'''),

    ('md', r'''
### 12.6 Activation Checkpointing：用重算换显存

Backward 需要前向保存的中间激活；checkpoint 在 forward 时不保存中间结果（只留输入），backward 时对该段**重新做一次 forward** 再反传。代价是约多一次前向的计算，收益是激活显存显著下降。推荐 `use_reentrant=False`（支持更复杂场景、与 autograd 行为一致）。
'''),

    ('code', r'''from torch.utils.checkpoint import checkpoint


class MLPBlock(nn.Module):
    """带 LayerNorm 与 SiLU 的残差块：中间激活较长，适合演示重算。"""

    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, intermediate)
        self.fc2 = nn.Linear(intermediate, hidden)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class MLPStack(nn.Module):
    def __init__(self, num_layers: int, hidden: int, intermediate: int, use_ckpt: bool = False):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.blocks = nn.ModuleList([MLPBlock(hidden, intermediate) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(hidden)

    def forward(self, x: Tensor) -> Tensor:
        for blk in self.blocks:
            if self.training and self.use_ckpt:
                x = checkpoint(blk, x, use_reentrant=False)   # 不存中间激活，反向时重算
            else:
                x = blk(x)
        return self.final_norm(x)


torch.manual_seed(0)
net_plain = MLPStack(4, 64, 256, use_ckpt=False).to(device)
net_ckpt = MLPStack(4, 64, 256, use_ckpt=True).to(device)
net_ckpt.load_state_dict(net_plain.state_dict())

x = torch.randn(16, 64, device=device)
net_plain(x).sum().backward()
net_ckpt(x).sum().backward()
diff = max((p.grad - q.grad).abs().max().item() for p, q in zip(net_plain.parameters(), net_ckpt.parameters()))
print('max grad diff (plain vs checkpoint):', diff)    # 结果一致，checkpoint 只是多算一遍前向
'''),

    ('md', r'''
### 12.7 现代 Attention API：优先用 `F.scaled_dot_product_attention`

SDPA 按输入与硬件自动选择 MATH / FLASH / EFFICIENT / cuDNN 等后端；需要固定后端做对比实验时用 `sdpa_kernel`。更复杂的 mask 可用 FlexAttention。
'''),

    ('code', r'''torch.manual_seed(0)
q = torch.randn(2, 4, 512, 32, device=device)
k = torch.randn(2, 4, 512, 32, device=device)
v = torch.randn(2, 4, 512, 32, device=device)

out_auto = F.scaled_dot_product_attention(q, k, v, is_causal=True)   # 自动选后端

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):                               # 强制走朴素数学实现
        out_math = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    print('auto vs MATH max diff:', (out_auto - out_math).abs().max().item())
    # 其它后端：SDPBackend.FLASH_ATTENTION / EFFICIENT_ATTENTION / CUDNN_ATTENTION（仅 CUDA）
    # 比较不同后端性能时，要固定输入形状、dtype，并做 warmup + 多次重复取中位数
except ImportError:
    print('当前 PyTorch 版本没有 sdpa_kernel，跳过后端对比')
# FlexAttention（torch >= 2.5）：用 block_mask 自定义任意稀疏 mask，例如滑动窗口注意力：
#   from torch.nn.attention.flex_attention import flex_attention, create_block_mask
'''),

    ('md', r'''
### 12.8 Triton：什么时候需要自己写 Kernel（可选依赖：`triton`，需要 CUDA GPU）

优先用 PyTorch / cuBLAS / FlashAttention 等成熟实现；只有当 profiler 指出存在大量可融合的小算子、中间张量读写成为瓶颈时，才考虑自定义 kernel。Triton 的基本模型：**一个 program 处理一块数据**，用 `tl.arange` 生成偏移、用 `mask` 处理边界。
'''),

    ('code', r'''try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    print('未安装 triton，跳过本单元')

if triton is not None:
    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)                          # 第几个 program（数据块）
        offsets = pid * BLOCK + tl.arange(0, BLOCK)     # 本块负责的全局下标
        mask = offsets < n_elements                     # 最后一块可能不满，用 mask 防越界
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(out_ptr + offsets, x + y, mask=mask)

    if device.type != 'cuda':
        print('Triton kernel 需要 CUDA GPU，当前设备:', device.type)
    else:
        n = 100_000
        x = torch.randn(n, device='cuda')
        y = torch.randn(n, device='cuda')
        out = torch.empty_like(x)
        BLOCK = 256
        grid = (triton.cdiv(n, BLOCK),)                  # 向上取整得到 program 数量
        add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
        print('triton add correct:', torch.allclose(out, x + y))
# 实战顺序：profiler 定位 → 已有库能否解决 → torch.compile 能否自动融合 → 热点是否稳定值得写 kernel
'''),

    ('md', r'''
### 12.9–12.10 分布式训练与分布式 Checkpoint（需用 `torchrun` 以多进程启动）

- **DDP**：每个 rank 一份完整模型，反向后 All-Reduce 梯度；解决“训练慢”，不解决“模型状态放不下”。
- **ZeRO / FSDP**：把参数、梯度、优化器状态分片到各 rank，前向/反向时按需 All-Gather、用完后释放；PyTorch 中 FSDP2 用 `fully_shard` 逐层包装（推荐），FSDP1 是 `FullyShardedDataParallel` wrapper。
- **分布式 checkpoint**：不能用“rank 0 存完整 state_dict”那一套（FSDP 下 rank 0 手里没有完整参数），要用 `torch.distributed.checkpoint`(DCP)，它按分片保存、加载时支持 resharding（新并行度与原并行度可以不同）。

下面的单元在普通 notebook 进程中自动跳过，只在 `torchrun` 启动的进程里执行：
'''),

    ('code', r'''if int(os.environ.get('RANK', '-1')) >= 0:
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    dist.init_process_group('nccl')                    # CPU 调试可用 'gloo'
    rank, local_rank = dist.get_rank(), int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)

    model_d = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 64)).to(local_rank)

    # --- 方案 A：DDP（模型状态复制，只是数据并行）---
    ddp_model = DDP(model_d, device_ids=[local_rank])

    # --- 方案 B：FSDP2（PyTorch >= 2.4，状态分片；替换上面的包装即可）---
    # from torch.distributed.fsdp import fully_shard
    # for layer in model_d:
    #     fully_shard(layer)          # 先逐层分片
    # fully_shard(model_d)            # 再整体分片
    # ddp_model = model_d

    opt_d = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3)
    xb = torch.randn(8, 64, device=local_rank)
    loss = ddp_model(xb).pow(2).mean()
    opt_d.zero_grad(set_to_none=True)
    loss.backward()                                    # DDP 在此步自动 All-Reduce 梯度
    opt_d.step()

    # --- 分布式 checkpoint：DCP 按分片保存/加载，支持 resharding ---
    # from torch.distributed.checkpoint import save, load
    # state = {'model': ddp_model.state_dict(), 'optimizer': opt_d.state_dict()}
    # save(state, checkpoint_id='ckpt_dir')            # 所有 rank 都调用；各存自己负责的 shard
    # load(state, checkpoint_id='ckpt_dir')            # 可用不同 world size 恢复
    # 更推荐 torch.distributed.checkpoint.stateful.Stateful 把 model + optimizer 统一封装

    if rank == 0:
        print('distributed smoke test ok, world_size =', dist.get_world_size())
    dist.destroy_process_group()
else:
    print('未通过 torchrun 启动（无 RANK 环境变量），跳过分布式单元')
'''),
]
