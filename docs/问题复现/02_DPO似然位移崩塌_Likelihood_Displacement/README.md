# Issue 02 · DPO 似然位移崩塌（Likelihood Displacement）

- **问题编号**：`Issue-02`
- **所属阶段**：阶段 3 — 基础模型后训练全流程（分支 `exp/stage3-ds-posttrain`）
- **状态**：✅ 已定位并采用 RPO（DPO + `0.25×` Chosen NLL 锚定）修复
- **发现日期**：2026-11-29
- **关联代码**：
  - 后训练端到端脚本：[src/ai_pipeline/posttrain/stage3_ds_posttrain.py](../../../src/ai_pipeline/posttrain/stage3_ds_posttrain.py)
  - 偏好对数据集：[src/ai_pipeline/posttrain/dataset_sft.py](../../../src/ai_pipeline/posttrain/dataset_sft.py)
- **关联报告与感悟**：
  - [03_Eos-DeepSeek后训练全流程实验记录.md](../../experiments/03_Eos-DeepSeek后训练全流程实验记录.md)
  - [03_Eos-DeepSeek后训练全流程学习感悟.md](../../insights/03_Eos-DeepSeek后训练全流程学习感悟.md)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

- **触发操作**：在 `Eos-DeepSeek-29M` 完成 LoRA SFT（领域 QA 得分已达 `1.000`）后，直接跑第一轮**纯 DPO 偏好对齐**（`lr=2.5e-4, 45 steps, nll_weight=0`）。
- **极具迷惑性的表象**：训练日志里 `margin = +11.82`，单看 Loss 和 Margin 曲线像大获全胜。
- **真实灾难结果**：
  - `chosen_reward` 暴跌至 **`-2.6237`**（好回答的对数概率被严重下拉）；
  - 真实生成直接崩溃复读乱码：`"在深夜在深夜中光夜..."`；
  - 领域 QA 得分从 SFT 后的 `1.000` 断崖崩塌至 **`0.111`**！

---

## 2. 最小复现步骤

```powershell
cd e:\私人核心项目\ai-pipeline

# 在 stage3_ds_posttrain.py 的 DPO 阶段中，将 nll_weight 改为 0.0、lr 调回 2.5e-4、steps=45 后运行即可稳定复现似然位移崩塌；
# 当前默认代码已包含 RPO 修复，直接运行即可验证无退化对齐：
uv run python -u -m ai_pipeline.posttrain.stage3_ds_posttrain
```

---

## 3. 根因定位与实测证据

### 3.1 数学本质（Likelihood Displacement）
标准纯 DPO 损失函数为：

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\Big(\beta \big[(\log \pi_\theta(y_w|x) - \log \pi_{\text{ref}}(y_w|x)) - (\log \pi_\theta(y_l|x) - \log \pi_{\text{ref}}(y_l|x))\big]\Big)$$

该目标**只约束 `chosen` 与 `rejected` 之间的相对差值 $r_w - r_l$**。当学习率偏大或步数偏多时，优化器完全可以走“捷径”——**同时压低 `chosen` 和 `rejected` 的生成概率**（只要 `rejected` 跌得比 `chosen` 更狠，`margin` 依然为正、Loss 依然下降），最终导致好回答本身也跌出流畅语言流形，引发复读崩塌。

### 3.2 RTX 3070 实测对照组证据

| DPO 方案 | 超参配置 | `chosen_reward` | `rejected_reward` | `margin` | 领域 QA 得分 | 真实生成表现 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **对照组（纯 DPO 崩塌）** | `lr=2.5e-4, 45 steps, nll=0` | **`-2.6237`** ❌ | `-14.4437` | `+11.82` | ❌ **`0.111`** | 崩溃复读 `"在深夜在深夜中光夜..."` |
| **修复组（RPO / DPO+NLL）** | `lr=6e-5, 20 steps, nll=0.25` | **`-0.1612`** ✅ | `-5.0084` | `+4.85` | ✅ **`1.000`** | 清晰准确，评测集 Margin 再涨 `+51` 至 **`+169.95`** |

---

## 4. 修复方案与关键改动

1. **引入 RPO（DPO + SFT-NLL 锚定）**：在 DPO Loss 上叠加 `0.25×` 的 `chosen` 回复负对数似然损失，强制锚住好回答的绝对概率不下滑；
2. **大幅收紧对齐学习率与步数**：将 DPO 学习率收紧至 SFT 的约 `1/5`（`lr=6e-5`）并将步数控制在 `20 steps`（耗时 `8.22s`），避免策略过度偏离参考模型 $\pi_{\text{ref}}$。

---

## 5. 修复验证

- 评测报告 [outputs/eval/stage3_ds_eval.json](../../../outputs/eval/stage3_ds_eval.json) 验证：`Base (0.056) → LoRA SFT (1.000, Margin +118.77) → DPO+NLL (1.000, Margin +169.95)`，**零语言退化**且偏好边界进一步拉大 `+51.18`。

---

## 6. 工程铁律与防复发清单

- [x] **跑 DPO 绝不能只盯 `loss` 和 `margin`**：必须同步监控 `chosen_reward`（不能持续转负暴跌）并做真实文本抽检。
- [x] **把 `DPO + 0.25×NLL` + 小学习率作为默认安全起手式**：尤其在小参数模型（29M）或小规模偏好对上，纯 DPO 极易过拟合崩塌。
