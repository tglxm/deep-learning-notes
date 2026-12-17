#!/usr/bin/env python3
"""把 nb_cells/c*.py 中的 CELLS 组装为 Jupyter notebook（.ipynb，nbformat 4.5）。

每个 c*.py 只声明一个 `CELLS` 列表，元素为 ('md', 文本) 或 ('code', 代码)。
构建时会：
  1. 用 ast.parse 校验每个代码单元语法；
  2. 按出现顺序拼接，写出 notebook；
  3. 统计重复的代码单元（完全相同的单元只保留第一次出现）。
"""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS_DIR = HERE / "nb_cells"
OUT = HERE.parent / "深度学习笔记-代码汇总.ipynb"


def load_cells():
    cells, seen, dups = [], {}, []
    files = sorted(CELLS_DIR.glob("c*.py"))
    for f in files:
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for kind, text in mod.CELLS:
            text = text.strip("\n")
            if kind == "code":
                ast.parse(text)  # 语法校验，报错即定位到文件
                key = "\n".join(line.rstrip() for line in text.splitlines())
                if key in seen:
                    dups.append((f.name, seen[key], text.splitlines()[0][:50]))
                    continue
                seen[key] = f.name
            cells.append((kind, text))
    return cells, dups


def make_ipynb(cells):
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


def main():
    cells, dups = load_cells()
    nb = make_ipynb(cells)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    n_md = sum(1 for k, _ in cells if k == "md")
    n_code = len(cells) - n_md
    n_lines = sum(len(t.splitlines()) for k, t in cells if k == "code")
    print(f"写出 {OUT}")
    print(f"单元 {len(cells)} 个（markdown {n_md} / code {n_code}），代码共 {n_lines} 行")
    if dups:
        print("已自动去掉的重复单元：")
        for name, first, head in dups:
            print(f"  - {name}: {head}（首次出现于 {first}）")


if __name__ == "__main__":
    sys.exit(main())
