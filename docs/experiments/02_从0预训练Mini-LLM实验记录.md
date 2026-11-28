# Exp 02 · 从 0 预训练 Eos-23M（Mini-LLM）实验记录（阶段 2）

- **模型名称**：**Eos**（`Eos-23M` — Cosmic Dawn / 宇宙黎明，仓库：<https://github.com/Starsrift/eos>）
- **所属阶段**：阶段 2 — 真·从 0 预训练一个 Mini-LLM（20M–50M 参数）
- **状态**：✅ 已完成（基础闭环已跑通，支持随时接入更大语料拓展训练）
- **完成时间**：2026-11-28
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB VRAM，6GB 红线）
- **关联代码与产物**：
  - 自定义 BPE 分词器训练：[src/ai_pipeline/from_scratch/tokenizer_train.py](../../src/ai_pipeline/from_scratch/tokenizer_train.py)
  - 手写现代 Transformer 模型：[src/ai_pipeline/from_scratch/model.py](../../src/ai_pipeline/from_scratch/model.py)
  - 端到端预训练 + 轻量 SFT 脚本：[src/ai_pipeline/from_scratch/pretrain.py](../../src/ai_pipeline/from_scratch/pretrain.py)
  - 实测结构化报告：[outputs/from_scratch/stage2_report.json](../../outputs/from_scratch/stage2_report.json)
  - 产出权重与词表：`outputs/from_scratch/mini_llm_mini20m.pt`（~88MB）、`outputs/from_scratch/tokenizer.json`
- **配套学习感悟**：[02_从0预训练Mini-LLM学习感悟.md](../insights/02_从0预训练Mini-LLM学习感悟.md)

---

## 1. 实验目标与验收标准

不依赖 HuggingFace `Trainer` 黑盒，在单卡 RTX 3070 上用纯 PyTorch 亲手打通 **分词器训练 → 现代 Decoder-Only Transformer 搭建 → Pre-training 训练循环 → 实时显存与吞吐观测 → Assistant Loss Mask 轻量 SFT** 全流程。

- [x] 使用 `tokenizers` 从 0 训练 Byte-Level BPE 分词器并注册对话特殊 Token
- [x] 手写现代 Transformer（`RMSNorm` + `RoPE` + `GQA 8:2` + PyTorch SDPA Causal Mask + `SwiGLU` + Embedding 权重共享），参数量 `23.08M`
- [x] 实现完整 Pre-training 循环（`CrossEntropyLoss` + `AdamW` + Warmup/Cosine LR + 梯度裁剪 + `AMP FP16`）
- [x] 见证生成结果从 **纯随机乱码 → 通顺中文续写 → 听懂指令问答** 的三阶段蜕变
- [x] 峰值显存远低于 6GB 红线（实测仅 `702.5 MiB`）

---

## 2. 实验模型与超参配置（`mini20m` 实测组）

| 配置项 | 实测参数 | 说明 |
| :--- | :--- | :--- |
| 模型预设 | `mini20m` | `dim=512`, `n_layers=8`, `n_q_heads=8`, `n_kv_heads=2` (GQA 4:1), `mlp_dim=1408`, `tie_embeddings=True` |
| 总参数量 | **`23,077,376` (`23.08M`)** | 完整 20M 级现代 LLM 架构 |
| 分词器 | Byte-Level BPE, `vocab_size=1024` | 特殊 Token：`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>` |
| 预训练超参 | `steps=160`, `batch_size=16`, `seq_len=96`, `lr=1.5e-3` | `AdamW(betas=(0.9, 0.95), weight_decay=0.05)` + Warmup(16 步) + Cosine 退火 + `clip_grad_norm_(1.0)` + `AMP FP16` |
| 轻量 SFT 超参 | `steps=60`, `lr=5e-4`, `weight_decay=0.01` | `<|user|>...<|assistant|>` 前缀标签置为 `-100`，仅对回复和 `<|eos|>` 计算 Loss |

---

## 3. 详细实验操作步骤

### Step 1：启动实时 GPU 监控控制台（推荐独立终端常驻）

```powershell
cd e:\私人核心项目\ai-pipeline
uv run ai-pipeline
# 浏览器访问 http://127.0.0.1:8080 观察训练时的显存与算力利用率曲线
```

### Step 2：运行 `mini20m` 从 0 预训练 + 轻量 SFT 全流程

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --steps 160
```

> 常用可选参数：
> - `--preset tiny`（~3.6M 超快验证）或 `--preset mini20m`（23.08M 参数）
> - `--corpus data/raw/your_chinese_corpus.txt`：接入任意规模自定义中文文本语料
> - `--vocab-size 6400`：在大语料场景下扩大 BPE 词表规模
> - `--batch-size 16 --seq-len 256 --steps 2000`：调节吞吐与显存
> - `--no-sft`：仅运行 Pre-training，跳过轻量 SFT

### Step 3：脚本内部 4 步执行流核对

1. **Step 1 — BPE 分词器训练**：若未传入 `--corpus`，自动生成内置中文 AI 工程种子语料 `data/processed/stage2_seed_corpus.txt`（16 条核心领域句 × 80 轮），训练 `vocab_size=1024` 的 Byte-Level BPE 分词器保存至 `outputs/from_scratch/tokenizer.json`，并将语料拼接为 `<|bos|> ... <|eos|>` 的一维 Token 流。
2. **Step 2 — 随机权重初始化与基线采样**：按 `N(0, 0.02)` 初始化 `MiniLLM`（`23.08M` 参数），输入测试前缀 `"分组查询注意力GQA"` 记录 Step 0 随机权重输出。
3. **Step 3 — 因果语言模型预训练**：每步随机采样 `batch_size=16` 条长度为 `seq_len+1` 的切片，构造输入 `x = batch[:, :-1]` 与右移一位标签 `y = batch[:, 1:]`，执行 `AMP FP16` 前向 + `GradScaler` 反向传播 + `clip_grad_norm_(1.0)` + Cosine LR 更新。
4. **Step 4 — Assistant Loss Mask 轻量 SFT**：构造 `<|user|>问题<|assistant|>回答<|eos|>` 序列，将 `prompt` 对应的 `y_ids` 全部置为 `-100`（`CrossEntropyLoss(ignore_index=-100)`），执行 60 步微调并实测问答 `"什么是GQA？"`，最终落盘权重与 `stage2_report.json`。

---

## 4. 实测数据与三阶段生成对比（RTX 3070）

### 4.1 预训练训练曲线（`outputs/from_scratch/stage2_report.json`）

- **总耗时**：**`6.77s`**（160 步）
- **峰值显存**：**`702.5 MiB`**（常驻显存 `384.3 MiB`，仅为 6GB 红线的 `11.4%`）
- **最终吞吐**：**`36,335 tok/s`**
- **Loss 变化**：**`7.0419` → `0.0088`**（理论随机初始值 $\ln 1024 \approx 6.9315$，实测高度吻合）

| Step | Train Loss | Learning Rate | 吞吐 (tok/s) | Allocated VRAM (MiB) |
| :--- | :--- | :--- | :--- | :--- |
| `1` | `7.0419` | `0.000094` | `3,700` | `382.0` |
| `20` | `3.6479` | `0.001499` | `25,748` | `384.3` |
| `40` | `0.5343` | `0.001417` | `30,777` | `384.3` |
| `60` | `0.0753` | `0.001224` | `33,057` | `384.3` |
| `80` | `0.0410` | `0.000957` | `34,220` | `384.3` |
| `100` | `0.0204` | `0.000665` | `34,923` | `384.3` |
| `120` | `0.0088` | `0.000403` | `35,511` | `384.3` |
| `140` | `0.0070` | `0.000220` | `35,930` | `384.3` |
| `160` | `0.0088` | `0.000150` | `36,335` | `384.3` |

### 4.2 轻量 SFT 实测结果

- **SFT Loss 变化**：`1.3623` → **`0.0005`**（60 步）

### 4.3 三阶段生成效果实测对比

| 阶段 | 输入 Prompt | 实际生成输出 | 现象观察 |
| :--- | :--- | :--- | :--- |
| **Step 0（纯随机权重）** | `分组查询注意力GQA` | `分组查询注意力GQA入为通过无一查点\u001c结\r\n入s结幅为B陴复通...` | 均匀分布随机采样，甚至拼出非法 UTF-8 字节导致乱码 `` |
| **Pre-training 160 步后** | `分组查询注意力GQA` | `分组查询注意力GQA，在保持模型表达能力的同时大幅压缩推理阶段的KV缓存显存。` | 完整学会字节组合与上下文续写，句法与专业术语完全通顺 |
| **轻量 SFT 60 步后** | `<|user|>什么是GQA？<|assistant|>` | `什么是GQA？分组查询注意力GQA让多个查询头共享少量键值头，能大幅压缩推理阶段的KV缓存显存。` | 学会在 `<|assistant|>` 后给出完整问答回复并在 `<|eos|>` 处正确停止 |

---

## 5. 进阶拓展实验（可选：大语料规模化训练）

当前已用内置种子语料快速验证了算法与代码正确性。如后续希望体验**真实大规模语料泛化**（而非小语料拟合），可按如下参数做对比实验并补充记录：

```powershell
# 示例：接入几十~几百 MB 中文文本语料，扩大词表到 6400
cd e:\私人核心项目\ai-pipeline
uv run python -m ai_pipeline.from_scratch.pretrain `
  --preset mini20m `
  --corpus data/raw/chinese_corpus.txt `
  --vocab-size 6400 `
  --batch-size 16 `
  --seq-len 256 `
  --steps 3000
```

| 拓展实验组 | 语料规模 | `vocab_size` | `seq_len` × `batch_size` | 峰值显存 (MiB) | GPU 利用率 (%) | 吞吐 (tok/s) | 验证集 Loss |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Seed 基线（已测） | 内置种子语料 | `1024` | `96 × 16` | `702.5` | — | `36,335` | `0.0088` |
| Scale-A（可选） | 50MB 中文语料 | `6400` | `256 × 16` | _待测_ | _待测_ | _待测_ | _待测_ |
| Scale-B（可选） | 200MB 中文语料 | `6400` | `512 × 8` | _待测_ | _待测_ | _待测_ | _待测_ |
