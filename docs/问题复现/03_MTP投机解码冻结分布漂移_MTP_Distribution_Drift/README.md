# Issue 03 · MTP 投机解码接受率偏低（11.1%）：后训练冻结导致的分布漂移

- **问题编号**：`Issue-03`
- **所属阶段**：阶段 4 — DeepSeek 原生推理优化与全栈系统工程（分支 `exp/stage4-ds-serving-agent`）
- **状态**：📋 已精确定位根因（功能 `100%` 逐 Token 无损正确，待后续通用 SFT 时解冻 `model.mtp` 一并修复）
- **发现日期**：2026-11-29
- **关联代码**：
  - MTP 投机解码引擎：[src/ai_pipeline/serving/mla_engine.py](../../../src/ai_pipeline/serving/mla_engine.py)
  - 压测脚本：[src/ai_pipeline/serving/benchmark_stage4.py](../../../src/ai_pipeline/serving/benchmark_stage4.py)
  - 阶段 3 LoRA 注入位置：[src/ai_pipeline/posttrain/lora_ds.py](../../../src/ai_pipeline/posttrain/lora_ds.py)
- **关联报告**：[outputs/eval/stage4_serving_benchmark.json](../../../outputs/eval/stage4_serving_benchmark.json) · [04_DeepSeek原生推理优化与全栈系统实验记录.md](../../experiments/04_DeepSeek原生推理优化与全栈系统实验记录.md)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

- **触发操作**：在阶段 4 使用合并后的 `models/exports/eos_ds_29m_merged.pt` 开启主干自带的 **Depth=1 MTP 无损投机解码**，对 `"什么是MLA注意力？"` 生成 `41` 个 Token。
- **实际输出**：
  - 数值与文本正确性完全达标：**`100%` 逐 Token 一致**，前向次数由 `41` 降至 `37`（减少 4 次）；
  - 但草稿接受率仅 **`11.1%`**（提出 `36` 次草稿仅接受 `4` 次，`1.11 tok/forward`），总耗时 `1.7948s`（`22.84 tok/s`），反而慢于单步 MLA Cache 的 `1.6208s`（`25.30 tok/s`）。
- **预期表现**：工业界正常工作的 Depth=1 MTP 投机解码接受率通常应在 **`60%–85%`**，能带来明显的前向步数缩减与净提速。

---

## 2. 最小复现步骤

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python -u -m ai_pipeline.serving.benchmark_stage4
# 查看 outputs/eval/stage4_serving_benchmark.json -> decoding_benchmark.mtp_speculative
```

---

## 3. 根因定位与实测证据

### 3.1 直接原因：阶段 3 后训练“只改主头、冻结 MTP 头”
- 回查阶段 3 的 [lora_ds.py](../../../src/ai_pipeline/posttrain/lora_ds.py)：LoRA 仅注入了主干 54 个 MLA 与 Shared-Expert 线性层（占总参数 `2.01%`），**`model.mtp` 模块全程处于冻结状态，未参与 SFT / DPO / GRPO 更新**。
- 这造成了严重的 **Target-Draft 分布漂移（Distribution Shift）**：
  - **主解码头（Target）**：经过 SFT + DPO + GRPO，输出分布已迁移为“简洁中文指令回答风格”；
  - **MTP 草稿头（Draft）**：仍停留在阶段 2c 预训练结束时的“百科/自由中文续写分布”。
- 投机解码校验阶段要求草稿 Token 与主头 Argmax 严格匹配，两个头“口音”不一致，导致 `88.9%` 的草稿被主头拒收，白白多付了额外的 Draft 验证计算与缓存回滚开销。

### 3.2 实测数据证据（`stage4_serving_benchmark.json`）

| 解码模式 | 逐 Token 一致性 | 前向次数 | 草稿提出 / 接受 | 接受率 | 耗时 / 吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MLA 压缩缓存 | 基准 | `41` | — | — | `1.6208s` / `25.30 tok/s` |
| MTP Depth=1 投机解码 | ✅ `100%` 一致 | `37` | `36 / 4` | **`11.1%`** | `1.7948s` / `22.84 tok/s` |

---

## 4. 修复方向（留待后续通用 SFT 阶段落地）

1. **SFT / 后训练同步微调 MTP 头**：在阶段 3 的 SFT 循环中解冻 `model.mtp`（或为其挂载独立 LoRA），用与主头一致的 `<|assistant|>` 区域构造 $t+2$ 监督损失 `mtp_loss_weight=0.3`；
2. **可选知识蒸馏对齐**：对 DPO/GRPO 完成后的最终主头，用少量在线采样序列对 `model.mtp` 做 KL 蒸馏，使草稿分布精确贴合主头分布，可将接受率提升至 `60%–85%`。

---

## 5. 工程铁律与防复发清单

- [x] **投机解码收益完全取决于 Draft 与 Target 的分布一致性**：冻结 MTP 头只微调主干，必然导致 MTP 接受率雪崩。
- [x] **先验真再求快**：本实现通过严格的逐 Token 一致性测试（`mtp_vs_mla: true`），避免了“提速却默默改变输出分布”的隐蔽 Bug。
