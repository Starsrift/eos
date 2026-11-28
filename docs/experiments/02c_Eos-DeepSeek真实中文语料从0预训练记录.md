# Exp 02c · Eos-DeepSeek 真实中文语料从 0 预训练实验记录（分支 `exp/eos-ds-pretrain`）

- **Git 实验分支**：`exp/eos-ds-pretrain`（基于 `main` 切出）
- **模型代号**：**Eos-DeepSeek-29M**（`29.07M` 总参数 / `14.07M` 单 Token 激活参数，`MLA + DeepSeekMoE + Aux-Loss-Free + MTP`）
- **状态**：✅ 2000 步完整预训练已完成（`Step 0 → 500 → 2000` 断点续训验证通过，Best Val PPL = **`42.49`**）
- **完成时间**：2026-11-29
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB VRAM，6GB 红线）
- **关联代码与产物**：
  - 语料拉取与 memmap 构建：[src/ai_pipeline/from_scratch/corpus_builder.py](../../src/ai_pipeline/from_scratch/corpus_builder.py)
  - 生产级预训练器（含 Val PPL / 梯度累积 / 断点续训）：[src/ai_pipeline/from_scratch/pretrain_eos_ds.py](../../src/ai_pipeline/from_scratch/pretrain_eos_ds.py)
  - 单元测试：[tests/test_eos_ds_pretrain.py](../../tests/test_eos_ds_pretrain.py)
  - 实测报告：[outputs/from_scratch/eos_ds_pretrain_report.json](../../outputs/from_scratch/eos_ds_pretrain_report.json)
  - 产出权重与词表：`outputs/from_scratch/eos_ds_best.pt`、`eos_ds_latest.pt`、`eos_ds_tokenizer_6400.json`
- **配套理论与感悟**：
  - 架构理论：[02_DeepSeek-V3架构原理详解.md](../theory/02_DeepSeek-V3架构原理详解.md) · [03_GQA_Dense与DeepSeek-V3架构深度对比.md](../theory/03_GQA_Dense与DeepSeek-V3架构深度对比.md)
  - 学习感悟：[02c_Eos-DeepSeek真实中文语料预训练感悟.md](../insights/02c_Eos-DeepSeek真实中文语料预训练感悟.md)

---

## 1. 数据与词表规模（真实开源中文语料）

- **语料来源**：ModelScope `gongjy/minimind_dataset/pretrain_t2t_mini.jsonl`（流式拉取 `30.00 MB`，耗时 `1.46s`，速度 `20.6 MB/s`）
- **清洗与去重**：MD5 精确去重 + 短句过滤，保留 **`42,286` 篇文档**（`11,380,523` 字符）
- **自定义 BPE 分词器**：从 0 训练 `vocab_size = 6,400` Byte-Level BPE（耗时 `19.13s`）
- **内存映射分片（`uint16 np.memmap`）**：
  - 总 Token 数：**`7,579,443` tokens**（压缩率 **`1.50` 字符/Token**）
  - 训练集（95%）：`7,200,471` tokens · 独立验证集（5%）：`378,972` tokens

---

## 2. 模型与训练超参

| 配置项 | 参数 | 说明 |
| :--- | :--- | :--- |
| 架构 | **DeepSeek-V3 Native** | `dim=384`, `n_layers=6`（1 Dense + 5 MoE）, `n_heads=8`, `MLA (kv_lora_rank=64, rope=16)` |
| 专家配置 | `2 Shared + 8 Routed (Top-2)` | Aux-Loss-Free 动态 Bias (`gamma=0.002`)，零辅助损失 |
| 参数量 | **`29.07M` 总参 / `14.07M` 激活 (`48.4%`)** | 含 `1.74M` MTP（t+2 预测头，`mtp_weight=0.3`） |
| 批次与序列 | `micro_batch=12 × grad_accum=2 × seq_len=256` | 每步 `6,144` tokens，500 步共处理 **`3.07M`** tokens |
| 优化器 | 解耦 `AdamW(lr=1e-3, wd=0.1)` | 1D Norm/Bias 免 Weight Decay + Warmup/Cosine + `AMP FP16` + Grad Clip `1.0` |

---

## 3. RTX 3070 实测曲线（独立验证集 Val Loss & PPL：`Step 0 → 2000`）

- **累计训练步数**：**`2,000` 步**（第一轮 `0→500` 耗时 `162.1s` + 断点续训 `500→2000` 耗时 `515.5s`，累计约 **11.3 分钟**）
- **累计处理 Token**：**`12.29M` 真实中文 Tokens**（`6,144 tok/step`）
- **峰值显存**：**`1,718.9 MiB`**（仅为 6GB 红线的 **`28.0%`**）
- **稳定吞吐**：**`17,913 – 22,906 tok/s`**
- **最终 8 专家均衡分布（%）**：`[12.8, 13.7, 11.8, 12.1, 12.8, 11.2, 13.2, 12.4]`（理想 `12.5%`，`max/mean = 1.09×`，全程零辅助损失）

| Step | 已见 Token | Train Loss (Main / MTP) | Val Loss (未见过文本) | **Val PPL** | 吞吐 (tok/s) | MoE 均衡比 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `0.00M` | — | `8.8326` | **`6,854.1`** | — | — |
| `100` | `0.61M` | `6.4922 / 6.6011` | `6.5028` | `667.0` | `22,409` | `1.21×` |
| `300` | `1.84M` | `5.1242 / 5.3253` | `5.1928` | `180.0` | `19,962` | `1.04×` |
| `500` | `3.07M` | `4.6409 / 4.9110` | `4.7666` | `117.5` | `19,091` | `1.11×` |
| `800` | `4.92M` | `4.4211 / 4.5589` | `4.4829` | `88.5` | `21,837` | `1.10×` |
| `1100` | `6.76M` | `4.0293 / 4.1716` | `4.1315` | `62.3` | `20,996` | `1.03×` |
| `1400` | `8.60M` | `3.7047 / 3.9641` | `3.9297` | `50.9` | `19,394` | `1.05×` |
| `1700` | `10.44M` | `3.4746 / 3.7490` | `3.8305` | `46.1` | `18,474` | `1.09×` |
| `2000` | `12.29M` | **`3.3119 / 3.6241`** | **`3.7492`** | **`42.49`** | `17,913` | **`1.09×`** |

> **关键观察**：
> 1. 困惑度从 **`6,854.1 → 42.49`**（下降 **161 倍**），验证了 `MLA + DeepSeekMoE + MTP` 在真实大规模中文语料上的极佳泛化能力。
> 2. 1500 步之后 Train (`3.31`) 与 Val (`3.75`) 开始出现轻微拉大（因 30MB 语料约 7.2M 训练 Token，已进入第 1.7 个 Epoch），如需进一步降 PPL，可直接将 `--max-mb` 扩大到 `100`–`300` MB。

---

## 4. 未见提示词从 0 生成演变实测

- **Step 0（纯随机权重，PPL = 6854）**：
  > `"人工智能系统以及重点不需要让人感到模春天萝t奔今天是紫人士储超思念 '相污染要求五言乱..."`
- **Step 500（3.07M Token，PPL = 117.5）**：
  > `"在计算机科学中，人工智能将会是社区的……它可以通过人工智能技术、市场、金融、自然语言处理、语音识别、深度学习、图像分析等等。"`
- **Step 2000（12.29M Token，PPL = 42.49）**：
  - Prompt `"人工智能"` →
    > `"人工智能是指在许多领域中的优点，包括提供有益的医疗服务和医疗服务。例如，人工智能（AI）是指让机器能够像人类一样思考和识别人类的行为。"`
  - Prompt `"在计算机科学中"` →
    > `"...什么是人工智能？人工智能是一种能够识别和执行特定任务的技术，它旨在让计算机和用户更高效地"`
  - **现象洞察**：29M 模型在 12M Token 上已清晰习得**定义句式与概念解释能力**，但在具体实体事实（如 `"中国的首都"` 出现实体混淆）上仍会产生幻觉——这直观印证了 **知识容量受参数量与语料覆盖度制约**，也是后续阶段 3（后训练对齐）与阶段 4（RAG）的核心价值所在。

---

## 5. 复现与断点续训命令

```powershell
cd e:\私人核心项目\ai-pipeline

# 从头运行 500 步（30MB 真实语料，6400 词表）
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 500

# 断点续训再跑 1500 步（自动从 eos_ds_latest.pt 恢复权重与优化器状态）
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 1500 --resume
```
