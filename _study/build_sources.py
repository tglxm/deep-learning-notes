#!/usr/bin/env python3
"""把 Quarto 书稿 zh/ 按章节合并成 sources/chNN.md + digest，并生成 chapters.json。"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZH = ROOT / "zh"
OUT = Path(__file__).resolve().parent / "dnnl-zh"
SRC = OUT / "sources"

CHAPTERS = [
    ("ch1-introduction", "第 1 章 引言：从函数拟合到神经网络"),
    ("ch2-pytorch-introduction", "第 2 章 PyTorch 入门"),
    ("ch3-multi-layer-perceptron", "第 3 章 多层感知机"),
    ("ch4-optimization-algorithms", "第 4 章 优化算法"),
    ("ch5-convolutional-neural-network", "第 5 章 卷积神经网络"),
    ("ch6-regularization-and-normalization", "第 6 章 正则化与归一化"),
    ("ch9-attention-and-transformer", "第 9 章 Attention 与 Transformer"),
    ("ch10-efficient-attention", "第 10 章 高效 Attention：从 IO 瓶颈到 FlashAttention"),
    ("ch11-gpt2-from-scratch", "第 11 章 从零实现 GPT-2"),
    ("ch12-llm-training-engineering", "第 12 章 大模型训练工程"),
    ("ch16-llm-inference", "第 16 章 LLM 推理基础"),
    ("ch18-vllm-introduction", "第 18 章 vLLM 入门"),
]


def strip_front(text: str):
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            head = text[3:end]
            body = text[end + 4:]
            m = re.search(r"^title:\s*(.+)$", head, re.M)
            title = m.group(1).strip().strip('"').strip("'") if m else ""
            return title, body
    return "", text


def sec_key(name: str):
    m = re.match(r"ch([\d.]+)", name)
    if not m:
        return (999,)
    return tuple(int(p) for p in m.group(1).rstrip(".").split("."))


def clean_body(body: str) -> str:
    body = re.sub(r"^\[!\[\]\(https://colab[^\n]*\n", "", body, flags=re.M)
    body = re.sub(r"\{#[^}]*\}", "", body)
    body = re.sub(r"\{fig-align=[^}]*\}", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def digest_text(title: str, body: str, head_chars: int = 320) -> str:
    """每节：标题 + 三级标题清单 + 开头导语 + 小结段落，用于快速通读。"""
    heads = re.findall(r"^#{2,3}\s+(.+)$", body, re.M)
    blocks = re.split(r"^#{2,3}\s.*$", body, flags=re.M)
    intro = blocks[0].strip() if blocks else ""
    # 小结 / 总结 段落
    tail = ""
    m = re.search(r"^#{2,3}\s*[^\n]*(?:小结|总结)[^\n]*$([\s\S]*?)(?=^#{2,3}\s|\Z)", body, re.M)
    if m:
        tail = m.group(1).strip()
    out = [f"## {title}"]
    if heads:
        out.append("小节：" + " / ".join(h.strip() for h in heads[:14]))
    if intro:
        out.append(intro[:head_chars] + ("…" if len(intro) > head_chars else ""))
    if tail:
        out.append("[小结] " + tail[:head_chars] + ("…" if len(tail) > head_chars else ""))
    return "\n\n".join(out)


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    meta = {"book_title": "深度学习笔记（dnnl）", "author": "jshn9515 / Datawhale",
            "chapters": []}
    for i, (folder, ctitle) in enumerate(CHAPTERS, 1):
        cid = f"{i:02d}"
        files = sorted((ZH / folder).glob("*.qmd"), key=lambda p: sec_key(p.name))
        parts, secs, digests = [], [], []
        for f in files:
            raw = f.read_text(encoding="utf-8")
            stitle, body = strip_front(raw)
            body = clean_body(body)
            secs.append((stitle or f.stem, body))
            parts.append(f"## {stitle}\n\n{body}")
            digests.append(digest_text(stitle or f.stem, body))
        full = "\n\n".join(parts)
        (SRC / f"ch{cid}.md").write_text(f"# {ctitle}\n\n{full}\n", encoding="utf-8")
        (SRC / f"ch{cid}.digest.md").write_text(
            f"# {ctitle}\n\n" + "\n\n".join(digests) + "\n", encoding="utf-8")
        meta["chapters"].append({
            "id": cid, "title": ctitle, "folder": folder,
            "chars": len(full),
            "sections": [{"title": s, "chars": len(b)} for s, b in secs],
            "source": f"sources/ch{cid}.md",
            "digest": f"sources/ch{cid}.digest.md",
        })
        print(f"ch{cid} {ctitle:<40} {len(full):>7} chars  {len(secs)} 节")
    (OUT / "chapters.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TOTAL", sum(c["chars"] for c in meta["chapters"]))


if __name__ == "__main__":
    main()
