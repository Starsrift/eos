# Issue 07 · 长序列 Prefill 激活显存暴涨 11.6 倍与 Windows 8GB 显存红线陷阱

- **问题编号**：`Issue-07`
- **所属阶段**：阶段 0 & 阶段 1（RTX 3070 8GB 单卡显存预算实测）
- **状态**：✅ 已量化定界并在全项目落地 6GB（`6144 MiB`）显存红线与防护策略
- **发现日期**：2026-11-28
- **关联代码与配置**：
  - 显存预算配置：[configs/pipeline.yaml](../../../configs/pipeline.yaml) · [configs/base_model.yaml](../../../configs/base_model.yaml)
  - 显存实测脚本：[src/ai_pipeline/labs/stage1_dissect_base.py](../../../src/ai_pipeline/labs/stage1_dissect_base.py)
- **关联记录**：[00_环境搭建与6GB显存预算感悟.md](../../insights/00_环境搭建与6GB显存预算感悟.md) · [01_拆解大模型与核心算法学习感悟.md](../../insights/01_拆解大模型与核心算法学习感悟.md)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

1. **理论估算与真实显存的 11.6 倍落差**：
   - 在 `Qwen2.5-1.5B-Instruct`（4-bit NF4 加载仅占 `1101.7 MiB`）上按 GQA `12:2` 公式算，`seq_len = 2048` 时纯 FP16 KV Cache 理论仅 **`56.0 MiB`**；
   - 但 RTX 3070 实际前向推理测出的显存增量高达 **`650.0 MiB`**，是纯 KV Cache 的 **`11.6` 倍**！
2. **Windows 8GB 卡的隐形 OOM / 共享显存拖死陷阱**：
   - Windows 桌面合成器（DWM）、浏览器与 CUDA 上下文常驻会吃掉 `0.8–1.5 GB` 显存；一旦训练或长上下文瞬时激活冲过 `6.5–7.0 GB`，不仅可能直接 `CUDA OutOfMemoryError`，更隐蔽的是 NVIDIA 驱动会悄悄回落到极慢的**系统共享显存（Shared GPU Memory）**，导致速度暴跌数十倍却不报错。
3. **附带 Windows 环境安装坑**：
   - 阶段 0 在 Windows 跨目录使用 `uv sync` 时可能遇到硬链接（hardlink）权限/跨卷报错，必须显式附加 `--link-mode=copy`。

---

## 2. 最小复现步骤

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python -m ai_pipeline.labs.stage1_dissect_base --skip-fp16
# 对比 outputs/logs/stage1_report.json 中 seq_len=128/512/1024/2048 的理论 KV Cache 与实测显存增量
```

---

## 3. 根因定位与实测证据

### 3.1 显存增长实测表（`Qwen2.5-1.5B-Instruct` 4-bit NF4）

| `seq_len` | 理论 FP16 KV Cache (MiB) | 实测激活 + KV 显存增量 (MiB) | 实际 / 理论倍数 |
| :---: | :---: | :---: | :---: |
| `128` | `3.50` | `48.7` | `13.9×` |
| `512` | `14.00` | `162.4` | `11.6×` |
| `1024` | `28.00` | `324.8` | `11.6×` |
| `2048` | `56.00` | **`650.0`** | **`11.6×`** |

### 3.2 显存到底被谁吃掉了？
- Prefill 并行前向传播时，除了 KV Cache 之外，更庞大的内存大户是：
  1. **全词表输出 Logits 张量**：`Qwen2.5` 词表高达 `151,936`，仅 `seq_len=2048` 一条样本的 FP16 Logits 就占 $2048 \times 151,936 \times 2\text{ B} \approx \mathbf{593\text{ MiB}}$！
  2. **MLP 宽维度中间激活**：SwiGLU 中间层 `intermediate_size = 8960`，反向传播若不开激活重计算（Gradient Checkpointing），显存会成倍暴涨。

---

## 4. 防护方案与落地措施

1. **硬编码 6GB（`6144 MiB`）安全红线**：在 [configs/pipeline.yaml](../../../configs/pipeline.yaml) 设定 `max_model_vram_mb = 6144`（75% 告警、90% 危险），为 Windows 桌面留出 2GB 安全缓冲；
2. **微调显存三件套**：4-bit NF4 双量化 + `gradient_checkpointing=true` + 严格限制 `max_seq_length` 与 `micro_batch`（用梯度累积换等效大 Batch）；
3. **实时 WebSocket 显存遥测**：运行任何训练前常驻 `uv run ai-pipeline` 盯住显存尖峰；
4. **Windows `uv` 同步规范**：统一使用 `uv sync --extra ai --extra dev --link-mode=copy`。

---

## 5. 工程铁律与防复发清单

- [x] **算显存绝不能只算权重 + KV Cache**：大词表模型在长序列下的 **Logits 张量（$B \times T \times V$）** 与 **MLP 激活** 才是瞬时峰值杀手。
- [x] **8GB 显卡的实际安全上限是 6GB**：一旦触及共享显存，吞吐会断崖式掉速。
