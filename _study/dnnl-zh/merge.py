#!/usr/bin/env python3
"""合并 parts/chNN.json 为 study_data.json，并做基本校验。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE

DATA = {
    "book_title": "深度学习笔记：从 MLP 到 vLLM",
    "author": "jshn9515 / Datawhale（deep-learning-notes，简体中文版）",
    "source_note": "整理自仓库 zh/ 章节（Quarto 源文件）· 12 个关卡对应 12 个章节组",
    "overall_summary": (
        "这份笔记把深度学习与 LLM 的主线串成一条可执行的路径：先用“可学习函数 + 损失 + 反向传播 + 梯度下降”"
        "建立训练的基本图景，再用 PyTorch 把这些概念落成工程模板；接着以 MNIST 为例手写 MLP，理解激活、softmax 交叉熵"
        "与线性层反传，然后沿优化器演化走到 AdamW 与 Muon，并用 CNN、正则化与归一化补齐视觉与稳定性两块。"
        "后半段进入序列建模：从 attention、Transformer、位置编码到 KV cache 与三种架构；再从 FlashAttention 的 IO 视角，"
        "到从零训练 MiniGPT、大模型训练工程（显存账本、roofline、混合精度、分布式），最后落到推理引擎与 vLLM。"
        "每一关都配有自测题，适合边读边确认自己是否真的理解。"
    ),
    "overall_takeaways": [
        "训练的一切都可以归约为 forward → loss → backward → update，其余都是在优化这四步的成本与稳定性。",
        "先有显存与性能的账本（参数、激活、算术强度），再谈优化手段，否则容易优化错地方。",
        "Transformer 的每个组件都能用“信息如何流动”解释：QKV 负责检索，mask 负责约束，残差与 norm 负责让深层可训练。",
        "大模型工程的核心矛盾是容量与吞吐：累积、重算、混合精度、分片，本质都是在同一预算下做交换。",
        "推理是 stateful serving：理解 request 生命周期与调度，才看得懂 vLLM 这类引擎的设计。"
    ],
    "chapters": [],
}

for p in sorted((OUT / "parts").glob("ch*.json")):
    DATA["chapters"].append(json.loads(p.read_text(encoding="utf-8")))

# ---- 校验 ----
problems = []
for c in DATA["chapters"]:
    if not c.get("summary"):
        problems.append(f"{c['id']} 缺 summary")
    for i, q in enumerate(c.get("quiz") or []):
        if q.get("type", "choice") == "choice":
            if not q.get("options") or not (0 <= int(q.get("answer", -1)) < len(q["options"])):
                problems.append(f"{c['id']} quiz{i+1} answer 越界")
        elif not q.get("a"):
            problems.append(f"{c['id']} quiz{i+1} 缺答案")
    for qt in c.get("quotes") or []:
        if len(qt) > 100:
            problems.append(f"{c['id']} quote 超 100 字: {len(qt)}")

ids = [c["id"] for c in DATA["chapters"]]
if ids != [f"{i:02d}" for i in range(1, len(ids) + 1)]:
    problems.append(f"章节 id 不连续: {ids}")

out = OUT / "study_data.json"
out.write_text(json.dumps(DATA, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"写出 {out} : {len(DATA['chapters'])} 章，"
      f"{sum(len(c.get('quiz') or []) for c in DATA['chapters'])} 题")
if problems:
    print("问题：")
    for p in problems:
        print("  -", p)
else:
    print("校验通过")
