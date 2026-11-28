"""Train a custom Byte-Level BPE tokenizer from scratch using `tokenizers`."""

from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]

# Built-in domain seed corpus so Stage 2 works out-of-the-box with zero external downloads.
# Users can pass any larger .txt corpus via --corpus to scale up pre-training.
DEFAULT_SEED_CORPUS = [
    "大语言模型的核心任务是根据前文预测下一个词元的概率分布，也就是自回归语言建模。",
    "分词器将自然语言切分为高频子词并映射为整数编号，BPE算法通过不断合并最高频的相邻符号对来构建词表。",
    "在现代解码器架构中，输入词元先经过词嵌入层变为稠密向量，再依次通过多层Transformer模块进行特征提取。",
    "RMSNorm通过均方根缩放来稳定深层网络的激活分布，相比传统LayerNorm省去了减均值步骤，计算更高效。",
    "旋转位置编码RoPE将位置信息通过二维复平面旋转注入查询和键向量，使注意力点积天然只依赖相对位置差。",
    "分组查询注意力GQA让多个查询头共享少量键值头，在保持模型表达能力的同时大幅压缩推理阶段的KV缓存显存。",
    "因果掩码将注意力分数矩阵的上三角设为负无穷，确保模型在预测当前词元时绝对不能偷看未来的正确答案。",
    "SwiGLU前馈网络通过门控机制对每个词元进行非线性变换，在主流大模型中通常占据百分之六十以上的参数量。",
    "预训练阶段使用海量无标注文本计算交叉熵损失，让随机初始化的模型逐步掌握语法规律与世界知识。",
    "指令微调SFT使用高质量问答对话数据，并将用户提问部分的标签设为负一百以忽略损失，只对助手回复计算梯度。",
    "低秩适配LoRA冻结原始权重矩阵，仅在旁路训练两个极小的低秩矩阵A和B，训练结束后可无损合并回原权重。",
    "四比特NF4量化结合LoRA即QLoRA技术，配合梯度检查点与梯度累积，可以在单卡RTX3070上稳定微调十亿级模型。",
    "多模态视觉语言模型先用ViT视觉编码器提取图像块特征，再经投影层对齐到语言空间与文本词元拼接输入。",
    "推理阶段通过KV缓存复用历史键值避免重复计算，并结合温度参数和核采样TopP在确定性与创造性之间取得平衡。",
    "在训练神经网络时，学习率预热搭配余弦退火调度与梯度裁剪能够有效避免早期梯度爆炸并促进后期平滑收敛。",
    "交叉熵损失在随机初始化时接近词表大小的对数，随着反向传播与AdamW优化器不断更新参数，损失会持续下降。",
]


def ensure_seed_corpus(corpus_path: Path, repeat: int = 80) -> Path:
    """Create a starter Chinese AI-engineering corpus file if none is provided."""
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    if not corpus_path.exists():
        lines = []
        for _ in range(repeat):
            lines.extend(DEFAULT_SEED_CORPUS)
        corpus_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return corpus_path


def train_bpe_tokenizer(
    corpus_files: list[Path],
    output_path: Path,
    vocab_size: int = 1024,
    min_frequency: int = 2,
) -> Tokenizer:
    """Train and save a Byte-Level BPE tokenizer from raw text files."""
    tokenizer = Tokenizer(models.BPE(unk_token="<|pad|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train([str(p) for p in corpus_files], trainer=trainer)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    return tokenizer
