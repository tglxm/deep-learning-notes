CELLS = [
    ('md', r'''
## §18 vLLM 入门

对应原书第 18 章：对比 offline inference 与 online serving 两种用法，并顺着“Input → EngineCore → Scheduler → Worker → Output”理解 vLLM V1 的执行路径。
本章代码是调用示例，**均需先安装对应包并有可用 GPU**：

- `pip install vllm`（offline 推理）
- online serving 需另开终端先启动服务：`vllm serve Qwen/Qwen3-0.6B --port 8000`，再运行第二个单元
'''),

    ('code', r'''try:
    import vllm

    # Offline inference：加载模型、批量跑完即退出；优化目标是吞吐而非单请求延迟
    llm = vllm.LLM(model='Qwen/Qwen3-0.6B', max_model_len=2048, gpu_memory_utilization=0.8)
    prompts = [
        'Explain Minecraft in one sentence.',
        'Give me one reason to play Minecraft.',
    ]
    params = vllm.SamplingParams(temperature=0.7, max_tokens=64)
    outputs = llm.generate(prompts, sampling_params=params, use_tqdm=False)

    for i, out in enumerate(outputs, start=1):
        # 每个 RequestOutput 对应一条请求：request_id、prompt、outputs[0].text、token_ids 等
        print(f'[{i}] {out.outputs[0].text.strip()}')
except ImportError:
    print('未安装 vllm，跳过（pip install vllm）')
except Exception as exc:                      # 无 GPU / 显存不足 / 模型下载失败等
    print('vLLM 运行失败:', type(exc).__name__, exc)
'''),

    ('md', r'''
### 18.1.2 / 18.1.6 Online Serving：通过 OpenAI 兼容接口访问常驻服务

请求随时到达、彼此共享 GPU，vLLM 内部由 EngineCore 循环完成：接收新请求 → Scheduler 决定本轮每个请求跑几个 token、KV cache 如何分配 → Worker 执行 forward → 回收完成的请求并返回结果。
'''),

    ('code', r'''try:
    from openai import AsyncOpenAI, OpenAI

    MODEL = 'Qwen/Qwen3-0.6B'

    # 同步调用（等价于 curl POST /v1/chat/completions）
    client = OpenAI(base_url='http://127.0.0.1:8000/v1', api_key='EMPTY')   # vLLM 默认不校验 key
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': 'What should I build first in Minecraft survival mode?'}],
        temperature=0.7,
        max_tokens=64,
    )
    print(resp.choices[0].message.content)

    # 异步并发送多条请求：并发度由服务端的 continuous batching 消化
    import asyncio

    aclient = AsyncOpenAI(base_url='http://127.0.0.1:8000/v1', api_key='EMPTY')

    async def ask(prompt: str) -> str:
        r = await aclient.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            temperature=0.7,
            max_tokens=64,
        )
        return r.choices[0].message.content or ''

    prompts = ['How can I survive my first night in Minecraft?',
               'How do I defeat the Ender Dragon in Minecraft?']

    async def main() -> list[str]:
        return await asyncio.gather(*(ask(p) for p in prompts))

    results = asyncio.run(main())                       # notebook 中也可直接 `await main()`
    for i, text in enumerate(results, start=1):
        print(f'[{i}] {text}')
except ImportError:
    print('未安装 openai 客户端，跳过（pip install openai）')
except Exception as exc:
    print('连接 vLLM 服务失败（请先运行: vllm serve Qwen/Qwen3-0.6B --port 8000）:', type(exc).__name__)
'''),
]
