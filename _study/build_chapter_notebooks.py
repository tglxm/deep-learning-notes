#!/usr/bin/env python3
"""把 nb_cells/c*.py 中的 CELLS 按章拆成各自独立的 Jupyter notebook，
输出到 zh/<章节目录>/<chN>-代码汇总.ipynb。

每个章节目录下的 notebook 都自带：
  1. 本章概览（来源小节、原始代码块数、整理后代码单元数）；
  2. 第 0 节公共准备（导入 / 随机种子 / 设备；需要训练循环的章再附 train_one_epoch / evaluate）；
  3. 本章正文单元（与总汇总本相同，跨章的 §0.1 等引用改写为本章内的说法）。

构建时会用 ast.parse 校验每个代码单元，并去掉章内完全相同的重复单元。
"""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ZH = ROOT / "zh"
CELLS_DIR = HERE / "nb_cells"

# dirname, cell 文件, 章号, 章标题, 是否带通用训练/验证循环, 是否带公共导入单元
CHAPTERS = [
    ("ch2-pytorch-introduction", "c02_pytorch", 2, "PyTorch 入门", True, True),
    ("ch3-multi-layer-perceptron", "c03_mlp", 3, "多层感知机（MLP）", True, True),
    ("ch4-optimization-algorithms", "c04_optim", 4, "优化算法", False, True),
    ("ch5-convolutional-neural-network", "c05_cnn", 5, "卷积神经网络", True, True),
    ("ch6-regularization-and-normalization", "c06_norm", 6, "正则化与归一化", False, True),
    ("ch9-attention-and-transformer", "c09_transformer", 9, "Attention 与 Transformer", False, True),
    ("ch10-efficient-attention", "c10_flash", 10, "高效 Attention：从 IO 瓶颈到 FlashAttention", False, True),
    ("ch11-gpt2-from-scratch", "c11_minigpt", 11, "从零实现 GPT-2", False, True),
    ("ch12-llm-training-engineering", "c12_eng", 12, "大模型训练工程", False, True),
    ("ch18-vllm-introduction", "c18_vllm", 18, "vLLM 入门", False, False),
]

CODE_PAT = re.compile(r"^```\{python[^\n]*\}\n(.*?)^```", re.M | re.S)

# 把总汇总本里的跨章引用改成章内引用
REPLACEMENTS = [
    ("§0.1 的", "第 0 节的"),
    ("§0.1", "第 0 节"),
    ("见 §12.2", "见第 12 章 §12.2"),
]

# 公共样板单元在总汇总本里的文字，按章改一下措辞
COMMON_FIXES = [
    ("# 全书示例的公共导入（后文不再重复写 import）",
     "# 本章示例的公共导入（后文各单元格不再重复 import）"),
]


def load_cells(name: str):
    spec = importlib.util.spec_from_file_location(name, CELLS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.CELLS)


def source_stats(chapter_dir: Path):
    """统计该章 qmd 中包含 Python 代码的小节与原始代码块数。"""
    files, blocks = [], 0
    for f in sorted(chapter_dir.glob("*.qmd")):
        n = len(CODE_PAT.findall(f.read_text(encoding="utf-8")))
        if n:
            files.append((f.stem, n))
            blocks += n
    return files, blocks


def to_nb_cells(cells):
    nb_cells = []
    for kind, text in cells:
        lines = [l + "\n" for l in text.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        if kind == "md":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            nb_cells.append({
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": lines,
            })
    return {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_chapter(chapter_dir: str, cell_name: str, num: int, title: str, with_train: bool,
                  with_setup: bool = True):
    common = load_cells("c00_intro")
    # common 结构：下标 0 标题、1 §0 说明、2 导入/种子/设备代码、3 §0.1 说明、4 训练/验证循环
    common_md, common_code, train_md, train_code = common[1:5]

    cells = load_cells(cell_name)
    first_md = cells[0][1].strip("\n")
    # 首单元第一行是 “## §N ...”，改为 “## 本章概览”，标题由页首 header 承担
    lines = first_md.splitlines()
    assert lines[0].startswith("## §"), lines[0]
    lead = "\n".join(["## 本章概览"] + lines[1:]).strip("\n")

    files, n_blocks = source_stats(ZH / chapter_dir)
    src_list = "、".join(f"`{name}.qmd`" for name, _ in files)
    if with_setup:
        note = ("本 notebook 可独立运行，只依赖 `torch` 与 `numpy`（个别小节另需可选依赖，已在对应单元格内用 `try/except` 说明）。\n"
                "> 原书中重复出现的内容只保留一份：小节开头反复写的 `import`、随机种子与设备选择统一放进第 0 节；"
                "重复的训练 / 验证循环使用第 0 节的 `train_one_epoch` / `evaluate`；"
                "完全相同的代码单元只保留第一次出现；只演示 `print(形状)` 的碎屑代码已合并或删去。")
    else:
        note = ("本章是调用示例，不需要 `torch` / `numpy`，运行前需 `pip install vllm openai`；"
                "online 部分还需先启动 `vllm serve` 服务。两个单元格都用 `try/except` 包裹，缺依赖或服务未启动时只打印提示，不影响后续单元。")
    header = f"""# 第 {num} 章 {title} · 代码汇总

> 汇总自 `zh/{chapter_dir}/` 中 {len(files)} 个含代码的小节（共 {n_blocks} 个原始 Python 代码块）：{src_list}。
>
> {note}
"""

    out = [("md", header.rstrip("\n")), ("md", lead)]

    if with_setup:
        out.append(("md", """## 0 公共准备：导入、随机性与设备

所有小节共享的样板代码集中在这里，正文不再重复出现。"""))
        out.append(("code", _fix_common(common_code[1])))
    if with_train:
        out.append(("md", """### 0.1 通用训练 / 验证循环

本章多个小节都要“遍历 dataloader 做一次 epoch 训练 / 评估”，这里写一份通用版本，后文只写本章特有部分。"""))
        out.append(("code", train_code[1]))

    seen, dups = set(), []
    for kind, text in cells[1:]:
        if kind == "code":
            key = "\n".join(l.rstrip() for l in text.splitlines())
            if key in seen:
                dups.append(text.splitlines()[0][:60])
                continue
            seen.add(key)
            ast.parse(text)
        for a, b in REPLACEMENTS:
            text = text.replace(a, b)
        out.append((kind, text.strip("\n")))

    nb = to_nb_cells(out)
    dest = ZH / chapter_dir / f"ch{num}-代码汇总.ipynb"
    dest.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    n_md = sum(1 for k, _ in out if k == "md")
    n_code = len(out) - n_md
    n_lines = sum(len(t.splitlines()) for k, t in out if k == "code")
    print(f"写出 {dest.relative_to(ROOT)}  单元 {len(out)}（md {n_md} / code {n_code}），代码 {n_lines} 行"
          + (f"，去掉重复单元 {len(dups)} 个" if dups else ""))
    return dest


def _fix_common(code: str) -> str:
    for a, b in COMMON_FIXES:
        code = code.replace(a, b)
    return code


def main() -> int:
    for chapter_dir, cell_name, num, title, with_train, with_setup in CHAPTERS:
        build_chapter(chapter_dir, cell_name, num, title, with_train, with_setup)
    # ch1 / ch16 源码无 Python 代码块，不生成 notebook
    for d in ("ch1-introduction", "ch16-llm-inference"):
        assert d not in {c[0] for c in CHAPTERS}
        assert not source_stats(ZH / d)[1], d
    return 0


if __name__ == "__main__":
    sys.exit(main())
