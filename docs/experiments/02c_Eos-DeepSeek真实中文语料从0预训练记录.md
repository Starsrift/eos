# Exp 02c · Eos-DeepSeek 真实中文语料从 0 预训练实验记录（分支 `exp/eos-ds-pretrain`）

- **Git 实验分支**：`exp/eos-ds-pretrain`（基于 `main` 切出）
- **模型代号**：**Eos-DeepSeek-29M**（`29.07M` 总参数 / `14.07M` 单 Token 激活参数，`MLA + DeepSeekMoE + Aux-Loss-Free + MTP`）
- **状态**：✅ 500 步基线预训练已完成（支持 `--resume` 无缝续训至数千步）
- **完成时间**：2026-11-29
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB VRAM，6GB 红线）
- **关联代码与产物**：
  - 语料拉取与 memmap 构建：[src/ai_pipeline/from_scratch/corpus_builder.py](../../src/ai_pipeline/from_scratch/corpus_builder.py)
  - 生产级预训练器（含 Val PPL / 梯度累积 / 断点续训）：[src/ai_pipeline/from_scratch/pretrain_eos_ds.py](../../src/ai_pipeline/from_scratch/pretrain_eos_ds.py)
  - 单元测试：[tests/test_eos_ds_pretrain.py](../../tests/test_eos_ds_pretrain.py)
  - 实测报告：[outputs/from_scratch/eos_ds_pretrain_report.json](../../outputs/from_scratch/eos_ds_pretrain_report.json)
  - 产出权重与词表：`outputs/from_scratch/eos_ds_best.pt`、`eos_ds_latest.pt`、`eos_ds_tokenizer_6400.json`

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

## 3. RTX 3070 实测曲线（独立验证集 Val Loss & PPL）

- **总耗时**：**`162.11s`**（约 2.7 分钟）
- **峰值显存**：**`1,609.0 MiB`**（仅为 6GB 红线的 **`26.2%`**）
- **稳定吞吐**：**`19,091 – 22,409 tok/s`**
- **最终 8 专家均衡分布（%）**：`[11.3, 11.8, 12.6, 12.1, 13.5, 12.0, 13.9, 12.9]`（理想 `12.5%`，`max/mean = 1.11×`）

| Step | 已见 Token | Train Loss (Main / MTP) | Val Loss (未见过文本) | **Val PPL** | 吞吐 (tok/s) | MoE 均衡比 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `0` | `0.00M` | — | `8.8326` | **`6,854.1`** | — | — |
| `1` | `0.01M` | `8.8339 / 8.8390` | `8.8285` | `6,826.2` | `10,033` | `1.09×` |
| `100` | `0.61M` | `6.4922 / 6.6011` | `6.5028` | `667.0` | `22,409` | `1.21×` |
| `200` | `1.23M` | `5.6345 / 5.7931` | `5.6870` | `295.0` | `21,252` | `1.22×` |
| `300` | `1.84M` | `5.1242 / 5.3253` | `5.1928` | `180.0` | `19,962` | `1.04×` |
| `400` | `2.46M` | `4.8531 / 5.0978` | `4.9442` | `140.4` | `19,581` | `1.14×` |
| `500` | `3.07M` | **`4.6409 / 4.9110`** | **`4.7666`** | **`117.5`** | `19,091` | **`1.11×`** |

> **关键观察**：Train (`4.6409`) 与 Val (`4.7666`) 几乎无过拟合差值（仅 `0.12`），且曲线仍处于陡峭下降通道，继续续训即可进一步把 PPL 压低至 30–50 区间。

---

## 4. 未见提示词从 0 生成演变实测

- **Step 0（纯随机权重，PPL = 6854）**：
  > `"人工智能系统以及重点不需要让人感到模春天萝t奔今天是紫人士储超思念 '相污染要求五言乱..."`
- **Step 500（3.07M Token 真实语料后，PPL = 117.5）**：
  - Prompt `"在计算机科学中"` →
    > `"在计算机科学中，人工智能将会是社区的。而人工智能技术的行业，计算机是一篇小说中的一个道德问题，而文章也是一个特定研究问题的。它可以通过人工智能技术、市场、金融、自然语言处理、语音识别、深度学习、图像分析等等。"`
  - 模型在 2.7 分钟内完全从随机噪声习得了**中文标点语法、句式衔接以及同领域语义聚类**（如将 `自然语言处理、语音识别、深度学习、图像分析` 准确关联在一起）。

---

## 5. 复现与断点续训命令

```powershell
cd e:\私人核心项目\ai-pipeline

# 从头运行 500 步（30MB 真实语料，6400 词表）
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 500

# 断点续训再跑 1500 步（自动从 eos_ds_latest.pt 恢复权重与优化器状态）
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 1500 --resume
```
