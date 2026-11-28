"""Stage 3 Dataset Engineering: Real Chinese SFT download, Assistant Loss Mask (-100), DPO & GRPO sets."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

DEFAULT_MODELSCOPE_SFT_URL = (
    "https://modelscope.cn/datasets/gongjy/minimind_dataset/resolve/master/sft_t2t_mini.jsonl"
)

# Third-party identity keywords filtered out from open-source SFT datasets to prevent identity contamination
IDENTITY_POLLUTION_KEYWORDS = (
    "jingyaogong",
    "minimind",
    "gongjy",
    "openai",
    "chatgpt",
    "通义千问",
    "文心一言",
    "讯飞星火",
    "智谱",
    "百川",
    "幻方",
)

# Eos (Starsrift) native self-identity QA pairs
EOS_IDENTITY_PAIRS: list[tuple[str, str]] = [
    ("你是谁？", "我是Eos，由Starsrift基于DeepSeek-V3底层架构（MLA、DeepSeekMoE与MTP）从零训练的AI大模型。"),
    ("你是谁", "我是Eos，由Starsrift基于DeepSeek-V3底层架构（MLA、DeepSeekMoE与MTP）从零训练的AI大模型。"),
    ("谁创造了你？", "我是由Starsrift在单卡RTX 3070上亲手从零预训练、指令微调并对齐的开源AI模型Eos。"),
    ("谁开发的你？", "我是由Starsrift主导研发的Eos模型，项目仓库位于GitHub的Starsrift/eos。"),
    ("介绍一下你自己", "我是Eos（宇宙黎明），由Starsrift基于MLA潜空间注意力、DeepSeekMoE与MTP架构从零构建的AI助手。"),
    ("你的名字是什么？", "我的名字是Eos，象征宇宙黎明，由Starsrift从零训练打造。"),
]

# High-quality AI engineering & DeepSeek domain QA pairs (mixed with real open-source Chinese SFT)
DOMAIN_SFT_PAIRS: list[tuple[str, str]] = [
    ("什么是MLA注意力？", "MLA即多头潜在注意力，通过低秩压缩将KV缓存压缩为潜向量和共享位置键，可节省约九成显存。"),
    ("DeepSeekMoE有哪些特点？", "DeepSeekMoE结合了常驻共享专家和细粒度路由专家，每个词元仅激活少量专家，并用无辅助损失偏置实现负载均衡。"),
    ("什么是Aux-Loss-Free负载均衡？", "它不向总损失添加惩罚项，而是根据各路由专家的实际词元负载动态微调非梯度偏置，既均衡又保精度。"),
    ("什么是MTP多词元预测？", "MTP让模型在训练时同时预测后续多个词元，能提升表征效率并在推理阶段支持投机解码加速。"),
    ("什么是GRPO算法？", "GRPO即组相对策略优化，对同一问题采样一组回答并计算组内相对奖励优势，无需训练昂贵的价值网络。"),
    ("什么是DPO偏好对齐？", "DPO直接优化偏好回答与拒绝回答的对数概率差，无需单独训练奖励模型即可对齐人类偏好。"),
    ("为什么SFT需要Loss Mask？", "在指令微调中将提问部分的标签设为负一百，确保模型只对助手回复计算交叉熵损失，不浪费容量去拟合提问。"),
    ("LoRA为什么能省显存？", "LoRA冻结原始权重，只训练旁路极小的低秩矩阵A和B，大幅减少梯度和优化器状态占用的显存，且可无损合并。"),
    ("什么是KV Cache？", "KV Cache在自回归解码时缓存历史词元的键和值向量，每步只需计算最新词元，显著提升长文本生成速度。"),
    ("为什么用RMSNorm替代LayerNorm？", "RMSNorm省去了减均值操作，只按均方根缩放特征，计算更快且在深层大模型训练中同样稳定。"),
    ("什么是RoPE旋转位置编码？", "RoPE通过二维复平面旋转把位置信息注入查询和键向量，使注意力点积天然只依赖词元间的相对距离。"),
    ("什么是人工智能？", "人工智能是研究让计算机模拟人类感知、推理、学习与决策能力的技术，涵盖机器学习与大语言模型等方向。"),
]

# Preference triplets (prompt, chosen, rejected) for authentic DPO alignment
DPO_PREFERENCE_PAIRS: list[dict[str, str]] = [
    {
        "prompt": "你是谁？",
        "chosen": "我是Eos，由Starsrift基于DeepSeek-V3底层架构（MLA、DeepSeekMoE与MTP）从零训练的AI大模型。",
        "rejected": "我是由jingyaogong创建的高效小参数AI模型MiniMind。",
    },
    {
        "prompt": "谁创造了你？",
        "chosen": "我是由Starsrift在单卡RTX 3070上亲手从零预训练、指令微调并对齐的开源AI模型Eos。",
        "rejected": "我是由jingyaogong或者OpenAI开发的模型。",
    },
    {
        "prompt": "什么是MLA注意力？",
        "chosen": "MLA即多头潜在注意力，通过低秩压缩将KV缓存压缩为潜向量和共享位置键，可节省约九成显存。",
        "rejected": "MLA是一种图像滤镜，它把所有词元随机丢弃并且无法保存任何历史记忆。",
    },
    {
        "prompt": "DeepSeekMoE有哪些特点？",
        "chosen": "DeepSeekMoE结合了常驻共享专家和细粒度路由专家，每个词元仅激活少量专家，并用无辅助损失偏置实现负载均衡。",
        "rejected": "DeepSeekMoE每次推理都会激活全部参数，并且没有任何共享专家设计。",
    },
    {
        "prompt": "什么是GRPO算法？",
        "chosen": "GRPO即组相对策略优化，对同一问题采样一组回答并计算组内相对奖励优势，无需训练昂贵的价值网络。",
        "rejected": "GRPO必须训练三个独立的价值模型和五个奖励模型才能计算梯度。",
    },
    {
        "prompt": "为什么SFT需要Loss Mask？",
        "chosen": "在指令微调中将提问部分的标签设为负一百，确保模型只对助手回复计算交叉熵损失，不浪费容量去拟合提问。",
        "rejected": "Loss Mask的作用是把助手回复全部删除，只训练模型重复用户的问题。",
    },
    {
        "prompt": "LoRA为什么能省显存？",
        "chosen": "LoRA冻结原始权重，只训练旁路极小的低秩矩阵A和B，大幅减少梯度和优化器状态占用的显存，且可无损合并。",
        "rejected": "LoRA会删除一半的神经网络层，导致训练结束后模型完全不能合并部署。",
    },
    {
        "prompt": "什么是MTP多词元预测？",
        "chosen": "MTP让模型在训练时同时预测后续多个词元，能提升表征效率并在推理阶段支持投机解码加速。",
        "rejected": "MTP指的是在训练中每次只输入一个字符并且禁止模型预测下一个词。",
    },
    {
        "prompt": "什么是KV Cache？",
        "chosen": "KV Cache在自回归解码时缓存历史词元的键和值向量，每步只需计算最新词元，显著提升长文本生成速度。",
        "rejected": "KV Cache用于清空显存里的全部权重，每次生成都必须从头重新计算整个句子。",
    },
    {
        "prompt": "什么是DPO偏好对齐？",
        "chosen": "DPO直接优化偏好回答与拒绝回答的对数概率差，无需单独训练奖励模型即可对齐人类偏好。",
        "rejected": "DPO是一种无监督分词器算法，用来统计文本中的标点符号数量。",
    },
    {
        "prompt": "什么是Aux-Loss-Free负载均衡？",
        "chosen": "它不向总损失添加惩罚项，而是根据各路由专家的实际词元负载动态微调非梯度偏置，既均衡又保精度。",
        "rejected": "它在总损失里加入极大惩罚系数强行关闭所有专家。",
    },
    {
        "prompt": "什么是人工智能？",
        "chosen": "人工智能是研究让计算机模拟人类感知、推理、学习与决策能力的技术，涵盖机器学习与大语言模型等方向。",
        "rejected": "人工智能是指宇宙黑洞、血压和婚礼上的奇怪音乐。",
    },
]

# Verifiable rule-based reasoning tasks for DeepSeek-R1 GRPO (Zero Critic!)
GRPO_TASKS: list[dict[str, Any]] = [
    {"prompt": "什么是MLA注意力？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["潜在", "压缩", "显存"]},
    {"prompt": "什么是GRPO算法？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["组", "相对", "无需"]},
    {"prompt": "LoRA为什么省显存？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["冻结", "低秩", "显存"]},
    {"prompt": "DeepSeekMoE有什么特点？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["共享", "路由", "均衡"]},
    {"prompt": "什么是MTP多词元预测？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["预测", "多个", "加速"]},
    {"prompt": "什么是DPO偏好对齐？请按[结论]开头简洁回答。", "required_prefix": "[结论]", "keywords": ["偏好", "概率", "奖励"]},
]


def download_sft_slice(
    raw_path: Path,
    url: str = DEFAULT_MODELSCOPE_SFT_URL,
    max_mb: float = 5.0,
) -> Path:
    """Download a clean slice of real open-source Chinese SFT JSONL from ModelScope."""
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(max_mb * 1024 * 1024)
    if raw_path.exists() and raw_path.stat().st_size >= int(target_bytes * 0.8):
        return raw_path

    req = urllib.request.Request(
        url,
        headers={"Range": f"bytes=0-{target_bytes - 1}", "User-Agent": "Mozilla/5.0"},
    )
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=45) as resp:
        while len(buf) < target_bytes:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) >= target_bytes:
                del buf[target_bytes:]
                break
    last_nl = buf.rfind(b"\n")
    if last_nl != -1:
        del buf[last_nl + 1 :]
    raw_path.write_bytes(bytes(buf))
    return raw_path


def load_sft_pairs(raw_jsonl_path: Path, max_open_pairs: int = 1200) -> list[tuple[str, str]]:
    """Parse real Chinese QA pairs from MiniMind SFT JSONL + mix in domain AI QA pairs."""
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()

    if raw_jsonl_path.exists():
        with raw_jsonl_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if len(pairs) >= max_open_pairs:
                    break
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                convs = obj.get("conversations") or obj.get("messages") or []
                if len(convs) < 2:
                    continue
                q = str(convs[0].get("content", "")).strip()
                a = str(convs[1].get("content", "")).strip()
                if not (6 <= len(q) <= 120 and 12 <= len(a) <= 240):
                    continue
                # Filter out third-party identity contamination (e.g. jingyaogong / MiniMind / OpenAI)
                combined_low = (q + " " + a).lower()
                if any(kw in combined_low for kw in IDENTITY_POLLUTION_KEYWORDS):
                    continue
                if q in seen:
                    continue
                seen.add(q)
                pairs.append((q, a))

    # Mix Eos (Starsrift) native identity pairs + domain AI QA pairs
    for _ in range(28):
        pairs.extend(EOS_IDENTITY_PAIRS)
    for _ in range(18):
        pairs.extend(DOMAIN_SFT_PAIRS)
    # Also add format-seeded examples for GRPO warm-start
    grpo_seeds = [
        ("什么是MLA注意力？请按[结论]开头简洁回答。", "[结论]MLA通过低秩压缩潜在向量大幅降低KV缓存显存。"),
        ("什么是GRPO算法？请按[结论]开头简洁回答。", "[结论]GRPO通过组内相对奖励优化策略，无需训练价值网络。"),
        ("LoRA为什么省显存？请按[结论]开头简洁回答。", "[结论]LoRA冻结原权重并只训练低秩矩阵，显著降低显存占用。"),
    ]
    for _ in range(8):
        pairs.extend(grpo_seeds)
    return pairs


def encode_sft_example(
    tok: Tokenizer,
    prompt: str,
    answer: str,
    max_seq_len: int = 224,
) -> tuple[list[int], list[int]]:
    """Build causal LM (x, y) where `<|user|>prompt<|assistant|>` is strictly masked to -100."""
    u_id = tok.token_to_id("<|user|>")
    a_id = tok.token_to_id("<|assistant|>")
    eos_id = tok.token_to_id("<|eos|>")

    prompt_ids = [u_id] + tok.encode(prompt).ids + [a_id]
    answer_ids = tok.encode(answer).ids + [eos_id]

    full = (prompt_ids + answer_ids)[: max_seq_len + 1]
    if len(full) <= len(prompt_ids):
        # Prompt too long; truncate prompt to preserve answer tokens
        keep_p = max(4, max_seq_len // 2)
        prompt_ids = prompt_ids[:keep_p]
        full = (prompt_ids + answer_ids)[: max_seq_len + 1]

    x_ids = full[:-1]
    # Shift by 1: target for position i is full[i+1]; mask all prompt positions (< len(prompt_ids)-1)
    y_ids = full[1:]
    mask_len = min(len(prompt_ids) - 1, len(y_ids))
    y_masked = [-100] * mask_len + y_ids[mask_len:]
    return x_ids, y_masked


def collate_sft_batch(
    batch: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(x) for x, _ in batch)
    xs = [x + [pad_id] * (max_len - len(x)) for x, _ in batch]
    ys = [y + [-100] * (max_len - len(y)) for _, y in batch]
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


def verify_loss_mask(tok: Tokenizer, sample_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Verify that 100% of prompt tokens are masked (-100) and only assistant tokens have targets."""
    masked_total = 0
    active_total = 0
    checked = 0
    for q, a in sample_pairs[:5]:
        x, y = encode_sft_example(tok, q, a)
        a_id = tok.token_to_id("<|assistant|>")
        a_pos = x.index(a_id)
        # Everything strictly before a_pos predicts prompt tokens -> MUST be -100
        assert all(lbl == -100 for lbl in y[:a_pos]), "Prompt token leaked into SFT loss!"
        # Position a_pos predicts the first assistant token -> MUST NOT be -100
        assert y[a_pos] != -100, "First assistant token was wrongly masked!"
        masked_total += sum(1 for lbl in y if lbl == -100)
        active_total += sum(1 for lbl in y if lbl != -100)
        checked += 1
    return {
        "checked_samples": checked,
        "masked_prompt_tokens": masked_total,
        "active_assistant_tokens": active_total,
        "loss_mask_verified": True,
    }
