CELLS = [
    ('md', r'''
## §9 Attention 与 Transformer

对应原书第 9 章：从缩放点积注意力到多头、位置编码、Encoder/Decoder 块、Encoder-Decoder 整体与 KV cache，最后接 Hugging Face API。
去重：原书 cross-attention / self-attention / multi-head / KV cache 各写了一遍注意力打分与 softmax，这里只保留**一份**底层 `scaled_dot_product_attention`，其余全部复用。
'''),

    ('md', r'''
### 9.2–9.3 缩放点积注意力与掩码

`softmax(QKᵀ/√d_k)·V`。除以 `√d_k` 是因为若 q、k 各维独立方差为 1，点积方差约为 `d_k`，不缩放会让 softmax 进入饱和区、梯度接近 0。掩码约定：**bool 掩码中 True 表示允许被看到**，False 的位置填 `-inf`。
'''),

    ('code', r'''def scaled_dot_product_attention(q: Tensor, k: Tensor, v: Tensor,
                                 attn_mask: Tensor | None = None,
                                 is_causal: bool = False) -> tuple[Tensor, Tensor]:
    """q:(B, H, Lq, D)  k,v:(B, H, Lk, D)  返回 (输出, 注意力权重)。"""
    scale = 1.0 / math.sqrt(q.size(-1))                 # 1/√d_k
    scores = q @ k.transpose(-2, -1) * scale            # (B, H, Lq, Lk)

    if is_causal:                                       # 下三角：位置 t 只能看到 ≤ t
        Lq, Lk = q.size(-2), k.size(-2)
        causal = torch.tril(torch.ones(Lq, Lk, dtype=torch.bool, device=q.device))
        attn_mask = causal if attn_mask is None else (attn_mask & causal)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float('-inf'))

    weights = F.softmax(scores, dim=-1)                 # 每一行对 key 位置归一化
    return weights @ v, weights


torch.manual_seed(0)
B, H, L, D = 2, 4, 6, 16
q, k, v = torch.randn(B, H, L, D), torch.randn(B, H, L, D), torch.randn(B, H, L, D)
out, w = scaled_dot_product_attention(q, k, v, is_causal=True)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
print('out shape:', tuple(out.shape), '| diff vs F.sdpa:', (out - ref).abs().max().item())
print('causal: 位置 0 的注意力只落在自己 →', w[0, 0, 0, :3].tolist())
# 填充掩码示例：key 的第 5、6 个位置是 padding，不允许任何 query 看到
pad_mask = torch.ones(B, 1, 1, L, dtype=torch.bool)
pad_mask[..., -2:] = False
_, w_pad = scaled_dot_product_attention(q, k, v, attn_mask=pad_mask)
print('pad 位置权重恒为 0:', w_pad[..., -2:].abs().max().item() == 0.0)
'''),

    ('md', r'''
### 9.4 多头注意力

把 `d_model` 切成 `num_heads` 个子空间并行做注意力，再拼接经输出投影融合。实现上不是复制多个完整注意力，而是 reshape/transpose 一次算完。
'''),

    ('code', r'''class MultiHeadAttention(nn.Module):
    """多头注意力：Q/K/V 投影 → 分头 → 缩放点积注意力 → 合并 → 输出投影。"""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % num_heads == 0, 'd_model 必须能被 num_heads 整除'
        self.d_model, self.num_heads = d_model, num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)      # 融合各头的信息
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                attn_mask: Tensor | None = None, is_causal: bool = False):
        B, Lq, _ = query.shape
        Lk = key.size(1)
        # (B, L, D) → (B, L, H, D/H) → (B, H, L, D/H)
        q = self.q_proj(query).view(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)

        out, weights = scaled_dot_product_attention(q, k, v, attn_mask, is_causal)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)   # 合并各头
        return self.out_proj(self.dropout(out)), weights


mha = MultiHeadAttention(d_model=32, num_heads=4)
y, w = mha(torch.randn(2, 5, 32), torch.randn(2, 5, 32), torch.randn(2, 5, 32))
print('MHA out:', tuple(y.shape), '| weights:', tuple(w.shape))
# self-attention 只是 query/key/value 传同一个张量：mha(x, x, x)
# cross-attention 则是 query 来自解码器、key/value 来自编码器输出：mha(dec, enc, enc)
'''),

    ('md', r'''
### 9.5 位置编码：给 attention 补上顺序感

正弦编码 `PE(pos, 2i) = sin(pos / 10000^(2i/d))`、`PE(pos, 2i+1) = cos(…)`，与词嵌入**相加**后送入模型；它让相对位移可被线性表示（`PE(t+k)` 是 `PE(t)` 的线性变换）。
'''),

    ('code', r'''def sinusoidal_pe(max_len: int, d_model: int, device=None) -> Tensor:
    """返回 (max_len, d_model) 的固定正弦位置编码。"""
    pos = torch.arange(max_len, device=device).float().unsqueeze(1)
    i = torch.arange(d_model, device=device).float()
    # 不同维度对应不同波长的几何级数：div_term = 1 / 10000^(2i/d)
    div_term = torch.exp(-math.log(10000.0) * (2 * (i // 2)) / d_model)
    angles = pos * div_term
    pe = torch.zeros(max_len, d_model, device=device)
    pe[:, 0::2] = torch.sin(angles[:, 0::2])       # 偶数维用 sin
    pe[:, 1::2] = torch.cos(angles[:, 1::2])       # 奇数维用 cos
    return pe


torch.manual_seed(0)
pe = sinusoidal_pe(max_len=50, d_model=32)
emb = nn.Embedding(100, 32)
x = emb(torch.randint(0, 100, (2, 10)))           # 同一个 token 在不同位置
z = x + pe[:10]                                   # 相加而非拼接：不增加维度
print('PE shape:', tuple(pe.shape), '| input to attention:', tuple(z.shape))

# 另一个常见做法：可学习位置嵌入（GPT-2 采用这种）
learned_pe = nn.Embedding(1024, 32)               # 最大长度 1024 的位置查表
print('learned PE for first 10 positions:', tuple(learned_pe(torch.arange(10)).shape))

# 相对位置性质验证：<PE(t), PE(t+k)> 只依赖位移 k，与起点 t 无关
def cos_sim(a, b): return F.cosine_similarity(a, b, dim=0).item()
print('sim(t=0, 0+5) =', round(cos_sim(pe[0], pe[5]), 4),
      '| sim(t=7, 7+5) =', round(cos_sim(pe[7], pe[12]), 4))
'''),

    ('md', r'''
### 9.6–9.7 Encoder / Decoder Block

采用 **Pre-LN** 结构：`x = x + Attn(LN(x))`、`x = x + FFN(LN(x))`，残差连接保证梯度可通畅回传。Decoder 多出两件事：自注意力必须是 **causal**（不能偷看未来），以及一个用 decoder 表示查询 encoder 输出的 **cross-attention**。
'''),

    ('code', r'''class FeedForward(nn.Module):
    """Position-wise FFN：逐 token 的两层 MLP，中间维度通常放大 4 倍。"""

    def __init__(self, d_model: int, dim_ff: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.fc2 = nn.Linear(dim_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))    # GELU 激活 + dropout


class EncoderBlock(nn.Module):
    """双向 self-attention + FFN，每个子层前置 LayerNorm、外加残差。"""

    def __init__(self, d_model: int, num_heads: int, dim_ff: int = 256, dropout: float = 0.0):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, key_padding_mask: Tensor | None = None) -> Tensor:
        attn_mask = None
        if key_padding_mask is not None:                 # (B, L) True=有效；转成 (B,1,1,L)
            attn_mask = key_padding_mask[:, None, None, :]
        h = self.norm1(x)                                    # Pre-LN：先归一化再进注意力
        x = x + self.attn(h, h, h, attn_mask=attn_mask)[0]   # h 同时充当 Q、K、V
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """causal self-attention → cross-attention（查 encoder 输出）→ FFN。"""

    def __init__(self, d_model: int, num_heads: int, dim_ff: int = 256, dropout: float = 0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, dim_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, y: Tensor, memory: Tensor, tgt_pad_mask: Tensor | None = None,
                mem_pad_mask: Tensor | None = None) -> Tensor:
        # 1) masked self-attention：is_causal=True 保证位置 t 只看 ≤ t
        h = self.norm1(y)
        causal_mask = None if tgt_pad_mask is None else tgt_pad_mask[:, None, None, :]
        y = y + self.self_attn(h, h, h, attn_mask=causal_mask, is_causal=True)[0]
        # 2) cross-attention：query 来自解码器，key/value 来自编码器 memory
        mem_mask = None if mem_pad_mask is None else mem_pad_mask[:, None, None, :]
        y = y + self.cross_attn(self.norm2(y), memory, memory, attn_mask=mem_mask)[0]
        # 3) 前馈网络
        y = y + self.ffn(self.norm3(y))
        return y


torch.manual_seed(0)
enc = EncoderBlock(32, 4)
dec = DecoderBlock(32, 4)
src = torch.randn(2, 7, 32)
memory = enc(src)
tgt = torch.randn(2, 5, 32)
print('encoder:', tuple(memory.shape), '| decoder:', tuple(dec(tgt, memory).shape))
'''),

    ('md', r'''
### 9.8 Encoder-Decoder 整体与 Teacher Forcing

训练时把目标序列右移一位（`<bos> y_1 … y_{T−1}`）作为 decoder 输入，标签是 `y_1 … y_T`，所有位置可以并行算 loss；推理时没有真实前缀，只能把模型上一步输出拼回去，逐步自回归生成。
'''),

    ('code', r'''class Seq2SeqTransformer(nn.Module):
    """编码器-解码器 Transformer 的最小可用版本（教学用，不含 dropout 细节）。"""

    def __init__(self, src_vocab: int, tgt_vocab: int, d_model: int = 64,
                 num_heads: int = 4, num_layers: int = 2, dim_ff: int = 128, max_len: int = 128):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model)
        self.register_buffer('pe', sinusoidal_pe(max_len, d_model), persistent=False)  # 不进 state_dict
        self.encoder = nn.ModuleList([EncoderBlock(d_model, num_heads, dim_ff) for _ in range(num_layers)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, num_heads, dim_ff) for _ in range(num_layers)])
        self.out_proj = nn.Linear(d_model, tgt_vocab)

    def encode(self, src: Tensor):
        x = self.src_emb(src) * math.sqrt(self.d_model) + self.pe[: src.size(1)]   # 缩放后才与 PE 相加
        for blk in self.encoder:
            x = blk(x)
        return x

    def decode(self, tgt_in: Tensor, memory: Tensor) -> Tensor:
        y = self.tgt_emb(tgt_in) * math.sqrt(self.d_model) + self.pe[: tgt_in.size(1)]
        for blk in self.decoder:
            y = blk(y, memory)                         # 每层 decoder 都做一次 cross-attention
        return self.out_proj(y)

    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        return self.decode(tgt_in, self.encode(src))    # (B, Lt, V) logits


torch.manual_seed(0)
SRC_V, TGT_V = 50, 60
model = Seq2SeqTransformer(SRC_V, TGT_V, d_model=32, num_heads=4, num_layers=2, dim_ff=64)
src = torch.randint(0, SRC_V, (2, 7))                 # 源句
tgt = torch.randint(0, TGT_V, (2, 5))                 # 目标句（首列为 <bos>）

# Teacher forcing：输入右移一位，标签就是不右移的目标
tgt_in, labels = tgt[:, :-1], tgt[:, 1:]
logits = model(src, tgt_in)                           # 一次并行算出所有位置的预测
loss = F.cross_entropy(logits.reshape(-1, TGT_V), labels.reshape(-1))
print('logits:', tuple(logits.shape), '| loss:', round(loss.item(), 4))
'''),

    ('md', r'''
### 9.9 KV Cache：历史 token 的 K/V 一旦算好就不再变

每生成一个 token 都重算整个前缀是巨大浪费。缓存过去 token 的 `K`、`V`（不缓存 `Q`），新 token 只需算自己的 q/k/v，把新 k/v 追加进缓存，再用当前 query 去查询整个缓存。
'''),

    ('code', r'''class CachedSelfAttention(nn.Module):
    """带 KV cache 的因果自注意力（单层）：cache 为 (k_cache, v_cache)。"""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, cache: tuple[Tensor, Tensor] | None = None):
        B, L, _ = x.shape
        shape = (B, L, self.num_heads, self.head_dim)
        q = self.q_proj(x).view(shape).transpose(1, 2)
        k = self.k_proj(x).view(shape).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)

        if cache is not None:                            # 历史上已算好的 K/V 直接拼接
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        # 整段前向需要因果 mask；增量解码只有 1 个新 token，只需查询历史，无需 mask
        is_causal = cache is None and L > 1
        out, _ = scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.out_proj(out), (k, v)                # 返回新的缓存


torch.manual_seed(0)
attn = CachedSelfAttention(32, 4).eval()
seq = torch.randn(1, 6, 32)

# 参照：整段一次性前向
full, _ = attn(seq)

# KV cache：前 4 个 token 预填充(prefill)，再逐步解码最后 2 个 token
out, cache = attn(seq[:, :4])                        # prefill 建立缓存
pieces = [out]
for t in range(4, 6):
    step_out, cache = attn(seq[:, t : t + 1], cache=cache)   # 每步只输入 1 个新 token
    pieces.append(step_out)
inc = torch.cat(pieces, dim=1)
print('cache shape:', tuple(cache[0].shape), '| max diff vs full forward:',
      (inc - full).abs().max().item())
# 代价：K、V 显存随序列长度线性增长，且 batch 中每个请求各有一份缓存
'''),

    ('md', r'''
### 9.11 对接 Hugging Face Transformers API（可选依赖：`transformers`）

`AutoTokenizer` 负责文本 ↔ token ids；`AutoModel*` 按任务头选择不同类：`AutoModelForCausalLM`（decoder-only 生成）、`AutoModelForSequenceClassification`（encoder 分类）等。下面用极小的 `sshleifer/tiny-gpt2` 演示（首次运行需要联网下载）。
'''),

    ('code', r'''try:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained('sshleifer/tiny-gpt2')
    lm = AutoModelForCausalLM.from_pretrained('sshleifer/tiny-gpt2').to(device)
    batch = tok(['Deep learning is'], return_tensors='pt').to(device)
    print('input_ids:', tuple(batch['input_ids'].shape))

    with torch.no_grad():
        out = lm(**batch, use_cache=False)           # 训练/整段前向：use_cache=False
    print('logits:', tuple(out.logits.shape))        # (B, T, vocab)

    gen = lm.generate(batch['input_ids'], max_new_tokens=10, do_sample=False, use_cache=True)  # 推理开启 KV cache
    print('generated:', tok.decode(gen[0], skip_special_tokens=True))
except ImportError:
    print('未安装 transformers，跳过本单元（pip install transformers）')
'''),
]
