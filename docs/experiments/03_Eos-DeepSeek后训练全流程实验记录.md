# Exp 03 · Eos-DeepSeek 后训练全流程实验记录（分支 `exp/stage3-ds-posttrain`）

- **Git 实验分支**：`exp/stage3-ds-posttrain`（基于 `main` 切出）
- **基座模型**：阶段 2 亲自从 0 预训练产出的 **`Eos-DeepSeek-29M`**（`outputs/from_scratch/eos_ds_best.pt`，`Val PPL = 42.49`）
- **状态**：✅ 完整 5 步后训练闭环已跑通并通过 `10/10` 单元测试
- **完成时间**：2026-11-29
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB VRAM，6GB 红线；全程峰值仅 **`1,285.0 MiB`**）
- **关联代码与产物**：
  - MLA + Shared-Expert LoRA 注入与合并：[src/ai_pipeline/posttrain/lora_ds.py](../../src/ai_pipeline/posttrain/lora_ds.py)
  - SFT 数据工程、Loss Mask、DPO/GRPO 构造：[src/ai_pipeline/posttrain/dataset_sft.py](../../src/ai_pipeline/posttrain/dataset_sft.py)
  - 5 步后训练端到端脚本：[src/ai_pipeline/posttrain/stage3_ds_posttrain.py](../../src/ai_pipeline/posttrain/stage3_ds_posttrain.py)
  - 单元测试：[tests/test_stage3_posttrain.py](../../tests/test_stage3_posttrain.py)
  - 四版本评测 JSON 报告：[outputs/eval/stage3_ds_eval.json](../../outputs/eval/stage3_ds_eval.json)
  - 产出权重：`models/adapters/eos_ds_{sft,dpo,grpo}_lora.pt`（仅 `2.31 MB`）→ 无损合并导出 `models/exports/eos_ds_29m_merged.pt`
- **配套理论与感悟**：
  - 对齐理论讲义：[04_后训练对齐原理_SFT_DPO_GRPO.md](../theory/04_后训练对齐原理_SFT_DPO_GRPO.md)
  - 学习感悟复盘：[03_Eos-DeepSeek后训练全流程学习感悟.md](../insights/03_Eos-DeepSeek后训练全流程学习感悟.md)

---

## 1. 全流程 5 步实测汇总（Base → SFT → DPO → GRPO → Merge）

| 阶段 | 核心算法与超参 | 领域 QA 得分 | DPO 偏好胜率 | 平均 LogProb Margin | **GRPO 格式+内容奖励** | 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Base 基座** | 阶段 2 预训练 `eos_ds_best.pt`（PPL 42.49） | `0.056` | `0.0%` | `-106.20` | `0.100` | — |
| **2. LoRA SFT** | 54 层 MLA+SharedExpert (`r=16, alpha=32`)，仅练 **`2.01%`** 参数（595K）+ `-100` Loss Mask | **`1.000`** | **`100.0%`** | `+118.77` | `0.800` | `47.43s` |
| **3. DPO + NLL 锚定 (RPO)** | `beta=0.1, nll_weight=0.25, lr=6e-5`, 20 steps | **`1.000`** | **`100.0%`** | **`+169.95`** | `0.800` | `8.22s` |
| **4. DeepSeek-R1 GRPO** | `G=4` 组采样，**零 Critic**，规则奖励 + `kl_beta=0.08`, 20 steps | **`1.000`** | **`100.0%`** | `+163.22` | **`0.900`** (**9×**) | `120.41s` |
| **5. 无损合并导出** | 54 个 `LoRALinear` 合并回标准 `nn.Linear` | 最大 Logits 误差 **`7.63e-06`** | — | — | 独立权重 `eos_ds_29m_merged.pt` | < 1s |

---

## 2. 本阶段最宝贵的真实踩坑与修复：DPO 似然位移（Likelihood Displacement）

在第一轮纯 DPO 实验中，我们实测复现了大模型对齐中极其著名的 **DPO 似然位移崩塌**，并验证了工业界标准修复方案（**RPO / DPO + SFT-NLL 锚定**）：

| DPO 方案 | 学习率 & 步数 | `chosen_reward` | `rejected_reward` | `margin` | 领域 QA 得分 | 生成流畅度实测 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **对照组（纯 DPO）** | `lr=2.5e-4`, 45 steps | **`-2.6237`**（严重下拉！） | `-14.4437` | `+11.82` | ❌ **`0.111`** | 崩塌复读：`"在深夜在深夜中光夜..."` |
| **修复组（DPO + 0.25×NLL 锚定）** | `lr=6e-5`, 20 steps | **`-0.1612`**（稳定锚定） | `-5.0084` | `+4.85` | ✅ **`1.000`** | 完全保持清晰准确，偏好 Margin 再涨 `+51` |

> **工程启示**：纯 DPO 只优化 $\log \pi(y_w) - \log \pi(y_l)$ 的相对差值，学习率稍大时梯度会同时压低 `chosen` 和 `rejected` 的概率导致流畅度崩溃；加入轻量 `nll_weight=0.25` 的 `chosen` 交叉熵锚定并收紧学习率，即可在拉大偏好边界的同时 **零退化保持语言能力**。

---

## 3. DeepSeek-R1 GRPO（零 Critic 强化学习）关键验证

- **算法核心**：对每道题采样 $G=4$ 条完整回答，直接用可验证规则奖励函数（`[结论]` 格式前缀 0.45 + 核心关键词命中 0.45 + 合理长度 0.10）打分，组内标准化 $A_i = (r_i - \bar{r}) / (\sigma_r + \epsilon)$，省去 PPO 庞大的 Critic 价值网络。
- **泛化效果**：SFT 阶段仅对 3 道题注入 `[结论]` 格式种子，经过 20 步 GRPO 强化学习后，全部 6 道题（含 3 道未在 SFT 见过的格式化题目）的平均规则奖励由 `0.800` 进一步提升至 **`0.900`**，且领域 QA (`1.000`) 与偏好胜率 (`100%`) 零退化。

---

## 4. 复现命令

```powershell
cd e:\私人核心项目\ai-pipeline
git checkout exp/stage3-ds-posttrain
uv run pytest -v
uv run python -u -m ai_pipeline.posttrain.stage3_ds_posttrain
```
