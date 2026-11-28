# Exp 02b · DeepSeek-V3 底层架构复现与对比实验（已合并为 `main` 主干架构）

- **Git 分支归属**：由 `exp/deepseek-v3-arch` 验证通过并合入 **`main` 主干**（作为 Eos 官方默认底座架构）
- **模型代号**：**Eos-DeepSeek-Mini**（`27.01M` 总参数 / `12.0M` 单 Token 激活参数）
- **状态**：✅ 已完成（全部 4 项 DeepSeek-V3 核心架构特性均通过单测与 RTX 3070 实测）
- **完成时间**：2026-11-29
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB VRAM，6GB 红线）
- **关联代码与产物**：
  - 核心架构实现：[src/ai_pipeline/from_scratch/deepseek_v3.py](../../src/ai_pipeline/from_scratch/deepseek_v3.py)
  - 预训练与对比实验脚本：[src/ai_pipeline/from_scratch/train_deepseek.py](../../src/ai_pipeline/from_scratch/train_deepseek.py)
  - 架构单元测试：[tests/test_deepseek_v3.py](../../tests/test_deepseek_v3.py)
  - 实测报告：[outputs/from_scratch/deepseek_v3_report.json](../../outputs/from_scratch/deepseek_v3_report.json)
- **配套理论与感悟**：
  - 架构原理讲义：[02_DeepSeek-V3架构原理详解.md](../theory/02_DeepSeek-V3架构原理详解.md) · [03_GQA_Dense与DeepSeek-V3架构深度对比.md](../theory/03_GQA_Dense与DeepSeek-V3架构深度对比.md)
  - 学习感悟复盘：[02b_DeepSeek-V3架构复现学习感悟.md](../insights/02b_DeepSeek-V3架构复现学习感悟.md)

---

## 1. 复现的 DeepSeek-V3 四大核心底层机制

1. **MLA（Multi-Head Latent Attention + Decoupled RoPE）**：
   - 将 $K, V$ 联合低秩压缩为潜向量 $c_{KV} \in \mathbb{R}^{d_c}$（`kv_lora_rank=64`），并分离出单头共享的 `k_rope`（`qk_rope_head_dim=16`）。
   - 推理 KV Cache 仅需缓存 $c_{KV}$ 与 $k^R$，无需缓存全部多头 $K, V$。
2. **DeepSeekMoE（共享专家 + 细粒度路由专家）**：
   - 第 0 层保持 Dense FFN，第 1–5 层采用 `2` 个常驻**共享专家** + `8` 个细粒度**路由专家**（每 Token 仅激活 `Top-2`）。
3. **Aux-Loss-Free 动态偏置负载均衡**：
   - 路由选专家时使用 `sigmoid(gate(x)) + expert_bias`，计算加权输出时仅使用纯净的 `sigmoid(gate(x))` 归一化权重。
   - 每步优化器更新后根据各专家实际分到的 Token 数，按 $\text{sign}(\bar{L} - L_i) \cdot \gamma$ 调整非梯度 Buffer `expert_bias`，**彻底零辅助损失惩罚**。
4. **MTP（Multi-Token Prediction, Depth=1）**：
   - 主头预测 $x_{t+1}$，MTP 模块融合 `[RMSNorm(h_t) ; RMSNorm(Embed(x_{t+1}))]` 并共享 `lm_head` 预测 $x_{t+2}$，联合损失 $\mathcal{L} = \mathcal{L}_{t+1} + 0.3 \cdot \mathcal{L}_{t+2}$。

---

## 2. RTX 3070 实测对比：`Eos-23M (main)` vs `Eos-DeepSeek-Mini (exp/deepseek-v3-arch)`

| 对比维度 | `main` 基线 (`Eos-23M` GQA Dense) | `exp/deepseek-v3-arch` (`Eos-DeepSeek-Mini`) | 关键结论 |
| :--- | :--- | :--- | :--- |
| **总参数量** | `23.08M` | **`27.01M`**（含 `1.74M` MTP） | 总容量更大 |
| **单 Token 激活参数** | `23.08M` (`100%`) | **`12.0M` (`44.4%`)** | 稀疏专家激活显著降低单 Token FLOPs |
| **KV Cache / Token / 层 (FP16)** | `384 B` (GQA 8:2) / `1536 B` (MHA) | **`160 B` (MLA)** | **比 MHA 省 89.6%，比 GQA 再省 58.3%** |
| **Step 20 主 Loss** | `3.6479` | **`0.2409`**（MTP Loss `0.3320`） | MTP 多词元监督 + MoE 早期收敛极快 |
| **最终预训练 Loss** | `0.0088` (160 步) | **`0.0092`**（MTP `0.0044`，180 步） | 主头与 t+2 预测头同步收敛 |
| **峰值显存 (RTX 3070)** | `702.5 MiB` | **`777.5 MiB`** | 仅为 6GB 红线的 `12.7%` |
| **8 专家负载均衡 (`max/mean`)** | — (Dense) | `1.20× →` **`1.03×`** | 零辅助损失实现近乎完美均衡 |

### 8 个路由专家最终 Token 分配占比（理想均分 `12.5%`）

```text
Expert 0~7 负载(%): [12.5, 12.6, 12.7, 12.5, 12.3, 12.9, 11.9, 12.6]
max / mean = 1.03x（几乎无专家坍塌）
```

---

## 3. 复现命令

```powershell
cd e:\私人核心项目\ai-pipeline
# 已合入 main 主干，直接在 main 运行即可
uv run pytest -v
uv run python -m ai_pipeline.from_scratch.train_deepseek --steps 180
```

---

## 4. 后续 GitHub 分支实验规划规范

当前 **`main` 主干** 已升级为 **DeepSeek-V3 底座架构（MLA + DeepSeekMoE + Aux-Loss-Free + MTP）**；后续所有新方向均基于 `main` 独立开分支实验，验证达标后再决定是否合入 `main`：

| 分支命名 | 实验主题 | 状态 |
| :--- | :--- | :--- |
| `main` | **官方主干**（GPU 实时监控 + `Eos-DeepSeek` MLA/MoE/MTP 底座 + 全流程骨架） | ✅ 主干基线 |
| `exp/stage3-qlora-grpo` | 阶段 3：`Qwen2.5-1.5B` 4-bit QLoRA 微调 + DPO / GRPO 推理对齐实验 | 📋 下一分支 |
| `exp/stage4-vlm-mrope` | 阶段 4：`Qwen2-VL-2B` 多模态与 M-RoPE 实验 | 📋 待切分支 |
| `exp/minimax-lightning` | （可选）MiniMax 混合线性注意力长文本实验 | 🧭 规划中 |
| `exp/eos-scale-corpus` | （可选）Eos-DeepSeek 大语料规模化预训练实验 | 🧭 规划中 |
