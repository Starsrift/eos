"""Stage 1 Algorithm Playground (Zero-Download, Runs on RTX 3070 in ~2s).

Hands-on executable walkthrough of every core LLM algorithm:
1. Mini BPE Tokenizer (pair merging from raw text)
2. RMSNorm + RoPE + GQA Causal Attention + SwiGLU Transformer Block
3. Next-Token Prediction Forward Pass & CrossEntropyLoss (Pre-training vs SFT Loss Mask)
4. One real GPU Training Step (AdamW + Gradient Clipping + Loss drop verification)
5. LoRA Low-Rank Adaptation (frozen base weight W0 + trainable A/B bypass + exact merge)
6. Decoding Algorithms (Temperature + Top-P Nucleus Sampling)
"""

from __future__ import annotations

import math
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Mini BPE (Byte-Pair Encoding) 算法演示
# =============================================================================
def demo_bpe() -> None:
    print("\n" + "=" * 72)
    print("1. 分词算法演示：BPE (Byte-Pair Encoding) 合并高频相邻对")
    print("=" * 72)

    corpus = "low low low lower lower newest newest widest"
    # Represent each word as a tuple of chars + end marker
    words = [list(w) + ["</w>"] for w in corpus.split()]
    print(f"  原始语料: {corpus!r}")
    print(f"  初始字符切分示例: {words[0]}, {words[5]}")

    for step in range(1, 5):
        pairs: Counter[tuple[str, str]] = Counter()
        for w in words:
            for i in range(len(w) - 1):
                pairs[(w[i], w[i + 1])] += 1
        best_pair, freq = pairs.most_common(1)[0]
        merged_tok = "".join(best_pair)

        new_words = []
        for w in words:
            i = 0
            out = []
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best_pair:
                    out.append(merged_tok)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_words.append(out)
        words = new_words
        print(f"  Merge #{step}: 最高频对 {best_pair} (频次={freq}) -> 新 Token {merged_tok!r}")

    print(f"  合并 4 轮后的结果示例: {words[0]}, {words[3]}, {words[5]}")


# =============================================================================
# 2. 现代 Transformer 核心组件: RMSNorm, RoPE, GQA Causal Attention, SwiGLU
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply Rotary Position Embedding (RoPE) to x of shape [B, H, T, head_dim]."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [T, half]
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)

    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated


class GroupedQueryAttention(nn.Module):
    """GQA Attention with RoPE and Causal Mask (matches Qwen2.5 / Llama architecture)."""

    def __init__(self, dim: int, n_q_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        assert dim % n_q_heads == 0 and n_q_heads % n_kv_heads == 0
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_q_heads // n_kv_heads
        self.head_dim = dim // n_q_heads

        self.wq = nn.Linear(dim, n_q_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.wq(x).view(bsz, seq_len, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Inject relative position via RoPE
        q = apply_rope(q)
        k = apply_rope(k)

        # GQA: repeat KV heads to align with Q heads
        k = k.repeat_interleave(self.group_size, dim=1)
        v = v.repeat_interleave(self.group_size, dim=1)

        # Scaled Dot-Product Attention + Causal Mask
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
            diagonal=1,
        )
        attn_weights = F.softmax(scores + causal_mask, dim=-1)
        out = (attn_weights @ v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.wo(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class MiniDecoderLLM(nn.Module):
    """Tiny 2-layer Decoder-only LLM (same math as Qwen2.5/Llama)."""

    def __init__(
        self,
        vocab_size: int = 512,
        dim: int = 128,
        n_layers: int = 2,
        n_q_heads: int = 8,
        n_kv_heads: int = 2,
        mlp_dim: int = 384,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(dim),
                        "attn": GroupedQueryAttention(dim, n_q_heads, n_kv_heads),
                        "norm2": RMSNorm(dim),
                        "mlp": SwiGLUMLP(dim, mlp_dim),
                    }
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        for layer in self.layers:
            h = h + layer["attn"](layer["norm1"](h))
            h = h + layer["mlp"](layer["norm2"](h))
        return self.lm_head(self.final_norm(h))


# =============================================================================
# 3. LoRA 低秩适配算法演示 (含权重合并验证)
# =============================================================================
class LoRALinear(nn.Module):
    """y = W0(x) + (alpha / r) * B(A(x)), freezing W0."""

    def __init__(self, base_linear: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)  # Freeze base weight W0
        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.randn(r, in_f) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))  # Zero-init so step 0 == base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (x @ self.lora_A.T @ self.lora_B.T) * self.scale
        return base_out + lora_out

    def merge_weights(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta_w = (self.lora_B @ self.lora_A) * self.scale
            merged.weight.copy_(self.base.weight + delta_w)
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def demo_transformer_and_training(device: torch.device) -> None:
    print("\n" + "=" * 72)
    print(f"2. Transformer 前向 + 预训练/SFT Loss + GPU 反向传播 ({device})")
    print("=" * 72)

    torch.manual_seed(42)
    vocab_size = 512
    model = MiniDecoderLLM(vocab_size=vocab_size, dim=128, n_layers=2, n_q_heads=8, n_kv_heads=2).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  MiniDecoderLLM 总参数量: {total_params:,} (~{total_params/1e6:.2f}M)")

    # Synthetic batch: B=2, T=16
    tokens = torch.randint(0, vocab_size, (2, 16), device=device)
    x_in = tokens[:, :-1]      # [2, 15]
    y_target = tokens[:, 1:]   # [2, 15] 右移一位作为 Next-Token 标签

    logits = model(x_in)
    print(f"  输入 shape: {tuple(x_in.shape)} -> 输出 Logits shape: {tuple(logits.shape)}")

    # Pre-training Loss: every token predicts next token
    pretrain_loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_target.reshape(-1))
    print(f"  [Pre-training] 初始 Loss = {pretrain_loss.item():.4f} (理论随机猜测 ln({vocab_size}) = {math.log(vocab_size):.4f})")

    # SFT Loss Mask: mask first 8 prompt tokens with -100, compute loss ONLY on assistant response
    sft_labels = y_target.clone()
    sft_labels[:, :8] = -100
    sft_loss = F.cross_entropy(logits.reshape(-1, vocab_size), sft_labels.reshape(-1), ignore_index=-100)
    print(f"  [SFT Loss Mask] 仅对后半段回复算 Loss = {sft_loss.item():.4f} (前 8 个 Prompt Token 设为 -100)")

    # Run 15 training steps with AdamW to verify memorization/convergence
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        out = model(x_in)
        loss = F.cross_entropy(out.reshape(-1, vocab_size), y_target.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(round(loss.item(), 4))

    print(f"  [AdamW 训练 15 步] Loss 变化: {losses[0]} -> {losses[4]} -> {losses[9]} -> {losses[-1]}")


def demo_lora(device: torch.device) -> None:
    print("\n" + "=" * 72)
    print("3. LoRA 低秩微调算法：冻结原权重 + 极小旁路训练 + 无损合并")
    print("=" * 72)

    torch.manual_seed(7)
    base = nn.Linear(1024, 1024, bias=False).to(device)
    lora_layer = LoRALinear(base, r=8, alpha=16.0).to(device)

    base_params = base.weight.numel()
    trainable_params = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad)
    print(
        f"  原始线性层参数: {base_params:,} | "
        f"LoRA(r=8) 可训练参数: {trainable_params:,} "
        f"(仅占 {trainable_params / base_params * 100:.2f}%)"
    )

    x = torch.randn(4, 1024, device=device)
    diff_init = (lora_layer(x) - base(x)).abs().max().item()
    print(f"  初始化 B=0 校验: LoRA 与原层输出最大误差 = {diff_init:.6f} (严格为 0)")

    # Simulate 1 LoRA update step
    opt = torch.optim.AdamW([p for p in lora_layer.parameters() if p.requires_grad], lr=1e-2)
    loss = lora_layer(x).pow(2).mean()
    loss.backward()
    opt.step()

    # Merge LoRA back into single Linear layer (zero inference overhead!)
    merged = lora_layer.merge_weights()
    diff_merged = (lora_layer(x) - merged(x)).abs().max().item()
    print(f"  更新后合并校验: 合并前后输出最大误差 = {diff_merged:.2e} (部署零额外延迟)")


def demo_decoding(device: torch.device) -> None:
    print("\n" + "=" * 72)
    print("4. 推理采样算法：Temperature 与 Top-P (Nucleus) 过滤效果对比")
    print("=" * 72)

    vocab = ["注意力", "机制", "矩阵", "苹果", "香蕉", "乱码"]
    raw_logits = torch.tensor([3.2, 2.5, 1.8, 0.2, -0.5, -2.0], device=device)

    for temp in (0.3, 1.0, 1.8):
        probs = F.softmax(raw_logits / temp, dim=-1).tolist()
        fmt = ", ".join(f"{w}:{p*100:4.1f}%" for w, p in zip(vocab, probs))
        print(f"  Temperature={temp:3.1f} -> {fmt}")

    # Top-P = 0.85 filtering at T=1.0
    probs = F.softmax(raw_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    keep = cum <= 0.85
    keep[0] = True
    # Include the first token that crosses threshold
    first_over = (~keep).nonzero(as_tuple=True)[0]
    if len(first_over) > 0:
        keep[first_over[0]] = True
    kept_words = [vocab[i] for i in range(len(vocab)) if keep[i]]
    print(f"  Top-P=0.85 过滤后保留候选词: {kept_words} (已砍掉尾部低概率噪音)")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"运行设备: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    demo_bpe()
    demo_transformer_and_training(device)
    demo_lora(device)
    demo_decoding(device)
    print("\n[Done] 全部核心算法演示完成！对照讲义: docs/theory/01_大模型核心算法与流程.md")


if __name__ == "__main__":
    main()
