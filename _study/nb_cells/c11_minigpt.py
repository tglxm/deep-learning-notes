CELLS = [
    ('md', r'''
## §11 从零实现 GPT-2

对应原书第 11 章：next-token prediction → GPT block / MiniGPT → 分词器（BPE）→ embedding 与 weight tying → 训练 → 采样生成 → 对比 Hugging Face GPT-2。
tokenizer 一节在训练部分没有接入（训练用字符级编码以便一键运行），原书实际使用 `tokenizers` 库训 byte-level BPE 的代码较长，这里只保留**最小 BPE 算法本身**演示原理。
'''),

    ('md', r'''
### 11.1–11.2 从 Causal GPT Block 到 MiniGPT

decoder-only 结构 = causal self-attention + MLP + LayerNorm + 残差。训练时用 causal mask 让所有位置**并行**预测下一个 token；生成时每步只取最后一个位置的 logits。原书的 GPT block 与 MiniGPT 各写了一段，这里合并在同一单元。
'''),

    ('code', r'''@dataclass
class GPTConfig:
    vocab_size: int = 128
    block_size: int = 128     # 最大上下文长度，也是可学习位置嵌入的行数
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    """多头因果自注意力：Q/K/V 合并成一次投影，softmax 前加下三角 mask。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)   # 一次算出 Q,K,V
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)      # 输出投影
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                            # 各 (B, T, C)
        shape = (B, T, self.n_head, self.head_dim)
        q = q.view(shape).transpose(1, 2)                                # (B, H, T, D)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        # is_causal=True：位置 t 只能看到 ≤ t，训练时所有位置一次并行算完
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)                 # 拼回多头
        return self.dropout(self.proj(y))


class MLP(nn.Module):
    """逐 token 前馈层：d_model → 4·d_model → d_model。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN GPT block：LN → 注意力 → 残差，LN → MLP → 残差。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))          # 残差连接让深层网络易训练
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """decoder-only 语言模型：token 嵌入 + 位置嵌入 → N 个 block → LM head。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.config = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)        # 可学习位置嵌入
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying（11.4 节）：输入嵌入与输出投影共享同一个 (V, D) 矩阵；反向时梯度自动相加
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module):
        """GPT-2 风格初始化：权重 ~ N(0, 0.02)，偏置为 0。"""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        """idx:(B, T) token ids → logits:(B, T, vocab_size)。"""
        B, T = idx.shape
        assert T <= self.config.block_size, '序列长度超过 block_size'
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.token_emb(idx) + self.pos_emb(pos))           # (B, T, D)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))                                # 每个位置都给词表打分


cfg = GPTConfig(vocab_size=128, block_size=64)
m = MiniGPT(cfg)
logits = m(torch.randint(0, 128, (2, 16)))
print('logits:', tuple(logits.shape),
      '| tied weight shared:', m.lm_head.weight is m.token_emb.weight)

# 参数去向（除词表矩阵外）：每层 4 个 d_model² 的注意力投影 + 8 个 d_model² 的 MLP 矩阵
n_params = sum(p.numel() for p in m.parameters())
print('params:', n_params, '| of which tied embedding:', cfg.vocab_size * cfg.d_model)
'''),

    ('md', r'''
### 11.3 Tokenizer：最小 BPE 算法

从字符词表出发，反复统计相邻符号对、合并最高频的一对并记录 `(a, b)`；编码新词时按学习到的合并顺序依次应用。GPT 系列用 **byte-level BPE**，把文本先转成 UTF-8 字节再合并，从而覆盖任意字符、永不出现 `<unk>`。
'''),

    ('code', r'''def train_bpe(text: str, num_merges: int = 40):
    """最简 BPE：返回 (词表, 合并规则列表)。'·' 作为词尾标记，防止跨词合并。"""
    vocab = sorted(set(text) | {'·'})              # 初始词表 = 所有字符 + 词尾标记
    merges: list[tuple[str, str]] = []

    words: dict[tuple[str, ...], int] = {}        # 词元组 → 出现次数
    for w in text.split():
        key = tuple(w) + ('·',)
        words[key] = words.get(key, 0) + 1

    for _ in range(num_merges):
        pair_counts: dict[tuple[str, str], int] = {}
        for tokens, freq in words.items():
            for a, b in zip(tokens, tokens[1:]):
                pair_counts[(a, b)] = pair_counts.get((a, b), 0) + freq
        if not pair_counts:
            break
        (a, b), _ = max(pair_counts.items(), key=lambda kv: kv[1])   # 贪心：合并最高频对
        merges.append((a, b))
        new_words = {}
        for tokens, freq in words.items():
            out, j = [], 0
            while j < len(tokens):
                if j + 1 < len(tokens) and tokens[j] == a and tokens[j + 1] == b:
                    out.append(a + b)             # 命中合并规则
                    j += 2
                else:
                    out.append(tokens[j])
                    j += 1
            new_words[tuple(out)] = new_words.get(tuple(out), 0) + freq
        words = new_words

    return vocab + [a + b for a, b in merges], merges


class BPETokenizer:
    def __init__(self, vocab: list[str], merges: list[tuple[str, str]]):
        self.merges = merges
        self.stoi = {t: i for i, t in enumerate(vocab)}
        self.itos = {i: t for t, i in self.stoi.items()}

    def encode(self, word: str) -> list[int]:
        tokens = list(word) + ['·']
        for a, b in self.merges:                  # 按训练时的合并顺序依次应用
            out, j = [], 0
            while j < len(tokens):
                if j + 1 < len(tokens) and tokens[j] == a and tokens[j + 1] == b:
                    out.append(a + b)
                    j += 2
                else:
                    out.append(tokens[j])
                    j += 1
            tokens = out
        return [self.stoi[t] for t in tokens]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.itos[i] for i in ids).replace('·', ' ')


sample_text = 'low lower lowest new newer newest wide wider widest ' * 5
vocab, merges = train_bpe(sample_text, num_merges=20)
tok = BPETokenizer(vocab, merges)
print('vocab size:', len(vocab), '| first merges:', merges[:6])
ids = tok.encode('lowest')
print('encode("lowest") ->', ids, '| tokens:', [tok.itos[i] for i in ids], '| decode ->', repr(tok.decode(ids)))
'''),

    ('md', r'''
### 11.5 在 TinyStories 上训练

数据管线（原书用 Hugging Face `tokenizers` 训 BPE，这里为可一键运行简化为字符级）：文档 → token 流 → 滑窗采样 → 同一条序列错开一位作为 `(x, y)` → 在 `B×T` 个位置同时算 cross entropy。
'''),

    ('code', r'''def load_texts(max_docs: int = 2000) -> list[str]:
    """优先加载 TinyStories 子集；离线时退回内置玩具语料。"""
    try:
        from datasets import load_dataset

        ds = load_dataset('roneneldan/TinyStories', split=f'train[:{max_docs}]')
        return [t for t in ds['text'] if t.strip()]
    except Exception as exc:
        print('未能加载 TinyStories，改用玩具语料:', exc)
        toy = ('Once upon a time there was a little dog named Max. '
               'Max liked to run in the park with his friend Lily. '
               'One day they found a red ball under the big tree. '
               'They played with the ball until the sun went down. ')
        return [toy * 3] * 200


texts = load_texts()
text = '\n'.join(texts)
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

split = int(0.9 * len(data))
train_data, val_data = data[:split], data[split:]
print(f'chars={len(chars)} tokens={len(data)}')


def get_batch(split: str, batch_size: int = 32, block_size: int = 64):
    """随机采一段连续 token 流：x 是前 block_size 个，y 是右移一位的下一个 token。"""
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


xb, yb = get_batch('train')
print('x:', tuple(xb.shape), '| y is shifted by 1:', bool((xb[0, 1:] == yb[0, :-1]).all()))
'''),

    ('code', r'''torch.manual_seed(0)
cfg = GPTConfig(vocab_size=len(chars), block_size=64, n_layer=2, n_head=4, d_model=128)
model = MiniGPT(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
steps = int(os.environ.get('MINIGPT_STEPS', '150'))   # 可用环境变量调大

for step in range(steps + 1):
    xb, yb = get_batch('train')
    logits = model(xb)                                 # (B, T, V)
    # 每个位置都预测下一个 token：(B,T,V) 拉平后与 (B,T) 标签做交叉熵
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f'step {step:>3}  loss={loss.item():.4f}')
'''),

    ('md', r'''
### 11.6 生成：Temperature、Top-k、Top-p

训练时并行预测所有位置；生成时每步只取**最后一个位置**的 logits。`temperature` 缩放分布陡峭度，`top-k` 保留概率最高的 k 个，`top-p` 保留累计概率达到 p 的最小集合；三者叠加后再用 `multinomial` 采样。
'''),

    ('code', r'''@torch.no_grad()
def generate(model: MiniGPT, idx: Tensor, max_new_tokens: int = 80,
             temperature: float = 1.0, top_k: int | None = None,
             top_p: float | None = None) -> Tensor:
    """自回归生成：idx:(B, T) 前缀 → (B, T + max_new_tokens) 完整序列。"""
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]          # 只保留最近 block_size 个 token
        logits = model(idx_cond)[:, -1, :] / max(temperature, 1e-8)   # 只取最后位置

        if top_k is not None:                                 # top-k：砍掉长尾
            kth = torch.topk(logits, top_k).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float('-inf'))

        probs = F.softmax(logits, dim=-1)

        if top_p is not None:                                 # top-p：按累计概率截断
            sorted_probs, order = torch.sort(probs, descending=True)
            sorted_probs[sorted_probs.cumsum(dim=-1) - sorted_probs > top_p] = 0.0
            probs = torch.zeros_like(probs).scatter_(-1, order, sorted_probs)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        next_id = torch.multinomial(probs, num_samples=1)     # 按分布抽样
        idx = torch.cat([idx, next_id], dim=1)
    return idx


model.eval()
prompt = 'Once upon a time'
ids = torch.tensor([[stoi[c] for c in prompt]], device=device)
out = generate(model, ids, max_new_tokens=80, temperature=0.8, top_k=40, top_p=0.95)
print(''.join(itos[i] for i in out[0].tolist()))
# 经验：temperature→0 等价贪心（稳定但易重复）；top-k 限制词表范围；top-p 随分布形状自适应
'''),

    ('md', r'''
### 11.7 MiniGPT 与 GPT-2：同一种结构，只差规模与初始化（可选依赖：`transformers`）

GPT-2 的 124M → 1.5B 系列只是层数、`d_model`、头数更大，并用大规模语料预训练；初始化使用 std=0.02，且残差分支输出按 `1/√(2·n_layer)` 缩放。下面直接加载 `gpt2` 演示生成。
'''),

    ('code', r'''try:
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    gpt2_tok = GPT2TokenizerFast.from_pretrained('gpt2')
    gpt2 = GPT2LMHeadModel.from_pretrained('gpt2').to(device).eval()
    print('GPT-2 params:', sum(p.numel() for p in gpt2.parameters()))
    enc = gpt2_tok('Deep learning is', return_tensors='pt').to(device)
    with torch.no_grad():
        gen = gpt2.generate(**enc, max_new_tokens=30, do_sample=True,
                            temperature=0.8, top_k=50, top_p=0.95,
                            pad_token_id=gpt2_tok.eos_token_id)
    print(gpt2_tok.decode(gen[0], skip_special_tokens=True))
except ImportError:
    print('未安装 transformers，跳过本单元（pip install transformers）')
'''),
]
