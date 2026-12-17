CELLS = [
    ('md', r'''
# 《深度学习笔记》代码汇总 · Code Compendium

本 notebook 把 `deep-learning-notes` 仓库 **`zh/` 目录各章节**涉及的核心代码按章节汇总到一起，统一改用标准 `torch` / `numpy` 写法（不依赖 `dnnlpy` 包），并补充中文注释，便于按顺序复现、对照阅读。

**覆盖范围**：第 2、3、4、5、6、9、10、11、12、18 章（第 1 章与第 16 章没有 Python 代码，故不收录）。每章对应一个一级小节，标题保留原书章节号。

**去重与整理原则**（原书里重复出现的内容在此只保留一份）：

| 重复类型 | 处理方式 |
|---|---|
| 每个小节开头的 `import`、随机种子设置、设备选择 | 统一收敛到 §0 公共准备，正文不再重复 |
| 各章重复的训练 / 验证循环 | 在 §0 给出通用 `train_one_epoch` / `evaluate`，后续章节只写差异部分 |
| 各种优化器 50 行左右的 `Optimizer` 子类模板 | §4 抽象出统一的“参数更新函数”骨架，每种优化器只保留 3–6 行的更新规则 |
| BatchNorm / LayerNorm / InstanceNorm / GroupNorm 四份几乎相同的手工实现 | §6 用一份表驱动函数按“统计维度”统一实现 |
| 同一段注意力计算在 cross / self / multi-head / KV cache 中的重复抄写 | §9 只保留一份底层 `scaled_dot_product_attention`，其余复用 |
| 只演示 `print(形状)`、`print(某个属性)` 的碎屑代码 | 合并进所在单元或删去 |

> 原书某些章节的示例依赖 `dnnlpy`（例如 `dnnl.multilayer_perceptron`、`dF.flash_attention_v1_forward`）；这里用等价的标准实现替代，部分较长算法给出精简参考实现，并在小标题中注明。

**运行方式**：按顺序运行即可；标注“可选依赖”的单元在缺少 `torchvision` / `transformers` / `triton` / `vllm` 时会自动跳过或使用替代数据，不影响其他单元。

---
'''),

    ('md', r'''
## §0 公共准备：导入、随机性与设备

所有章节共享的样板代码集中在这里，避免在每个小节重复出现。
'''),

    ('code', r'''# 全书示例的公共导入（后文不再重复写 import）
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 的随机性，使结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)            # CPU 与 CUDA 的默认生成器
    torch.cuda.manual_seed_all(seed)   # 多卡时每个设备都固定


def get_device() -> torch.device:
    """优先使用 GPU，其次 Apple MPS，最后回退到 CPU。"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


set_seed(42)
device = get_device()
print('PyTorch:', torch.__version__, '| device:', device)
'''),

    ('md', r'''
### §0.1 通用训练 / 验证循环

第 2、3、5、11、12 章都需要“遍历 dataloader 做一次 epoch 训练”的循环，这里写一份通用版本，后文只写各章特有部分。
'''),

    ('code', r'''def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    """训练一个 epoch：遍历 batch → 前向 → 反向 → 更新，返回按样本加权平均的 loss。"""
    model.train()                                   # 打开 dropout / BatchNorm 的训练行为
    total_loss, total_samples = 0.0, 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)       # 梯度置 None，清零同时省显存
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()                             # 反向传播，梯度累积到 .grad
        optimizer.step()                            # 按梯度更新参数
        total_loss += loss.item() * len(x)
        total_samples += len(x)
    return total_loss / total_samples


@torch.no_grad()                                    # 验证时不建计算图
def evaluate(model, dataloader, loss_fn, device):
    """评估：切到 eval 模式，返回 (平均 loss, 准确率)。"""
    model.eval()                                    # 关闭 dropout，BN 使用 running 统计量
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(x)
        total_correct += (logits.argmax(dim=-1) == y).sum().item()
        total_samples += len(x)
    return total_loss / total_samples, total_correct / total_samples
'''),
]
