# 04 · 后训练对齐原理详解（LoRA SFT · DPO 似然位移与 RPO · DeepSeek-R1 GRPO）

> 配套白盒代码：[lora_ds.py](../../src/ai_pipeline/posttrain/lora_ds.py) · [dataset_sft.py](../../src/ai_pipeline/posttrain/dataset_sft.py) · [stage3_ds_posttrain.py](../../src/ai_pipeline/posttrain/stage3_ds_posttrain.py)  
> 实测记录：[03_Eos-DeepSeek后训练全流程实验记录.md](../experiments/03_Eos-DeepSeek后训练全流程实验记录.md)

---

## 一、后训练三阶段全景：如何把“续写基座”炼成“精准助手”？

预训练模型（如 `Eos-DeepSeek-29M`，`Val PPL = 42.49`）只具备**文本续写统计能力**，直接提问往往会答非所问或复读。后训练通过三道工序完成能力塑形：

```mermaid
flowchart LR
    BASE["1. Pretrained Base\n会续写但不懂指令\n(QA 0.056)"] --> SFT["2. LoRA SFT\n-100 Assistant Loss Mask\n学会问答格式与领域知识\n(QA 1.000)"]
    SFT --> DPO["3. DPO + NLL Anchor (RPO)\n拉开好/坏回答概率边界\n防止似然位移崩塌\n(Margin +118.8 -> +170.0)"]
    DPO --> GRPO["4. DeepSeek-R1 GRPO\n零 Critic 组内相对奖励\n泛化结构化格式约束\n(Reward 0.80 -> 0.90)"]
    GRPO --> MERGE["5. 无损权重合并\nW_merged = W_0 + (α/r)BA\n部署零额外延迟 (误差 7.6e-6)"]
```

---

## 二、MLA + Shared-Expert LoRA：为什么在 DeepSeek 架构上这样插旁路？

在 `DeepSeekV3Mini` 架构中，参数分布在 **MLA 注意力投影层**、**常驻共享专家（Shared Experts）** 与 **稀疏路由专家（Routed Experts）** 三处：
- **为什么优先注入 MLA（`w_dq, w_uq, w_dkv, w_uk, w_uv, w_o`）+ Shared Experts？**
  - MLA 控制全局信息路由与上下文理解，Shared Experts 对每个 Token 100% 激活且承载通用语义；
  - 冻结稀疏路由专家并保持 Aux-Loss-Free 偏置稳定，避免小样本微调破坏专家分工。
- **低秩旁路公式与无损合并**：
  $$
  y = W_0 x + \frac{\alpha}{r} B (A x), \quad W_{\text{merged}} = W_0 + \frac{\alpha}{r} B A
  $$
  在 `Eos-DeepSeek-29M` 上注入 54 个线性层（`r=16, alpha=32`），仅训练 **`595,968`（`2.01%`）** 参数，Adapter 体积仅 `2.31 MB`，合并回标准 `nn.Linear` 后最大 Logits 误差仅 `7.63e-06`，推理零额外开销。

---

## 三、SFT 的核心机制：Assistant Loss Mask（`-100`）

把对话样本拼成 `<|user|>问题<|assistant|>回答<|eos|>` 后，按因果语言模型右移构造 `(x, y)`：
- 将所有提问前缀（`<|user|>...`）以及 Padding 位置的标签设为 **`-100`**；
- PyTorch `F.cross_entropy(..., ignore_index=-100)` 自动跳过这些位置，**只对 `<|assistant|>` 之后的回答与 `<|eos|>` 停止符计算梯度**。
- **意义**：不浪费容量去“背用户的提问方式”，把全部梯度预算集中在“生成准确回复 + 学会在合适时机停止”。

---

## 四、DPO 偏好优化与著名的“似然位移（Likelihood Displacement）”陷阱

### 1. 标准 DPO 损失函数
给定固定参考模型 $\pi_{\text{ref}}$ 与策略模型 $\pi_\theta$，以及偏好对 $(x, y_w, y_l)$（$y_w$ 为好回答，$y_l$ 为坏回答），定义隐式奖励：
$$
r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$
标准 DPO 损失为：
$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\Big(r_\theta(x, y_w) - r_\theta(x, y_l)\Big)
$$

### 2. 为什么纯 DPO 会发生“似然位移崩塌”？
从公式可见，$\mathcal{L}_{\text{DPO}}$ **只关心差值 $r(y_w) - r(y_l)$**，并不强制要求 $r(y_w) \ge 0$！
- 当学习率偏大或步数偏多时，优化器往往走“捷径”：**把 $r(y_w)$ 和 $r(y_l)$ 同时往下压**——只要 $r(y_l)$ 跌得比 $r(y_w)$ 更狠（例如实测中 `chosen_reward = -2.62`、`rejected_reward = -14.44`），`margin = +11.82` 依然很大、DPO Loss 趋近于 0，但好回答本身的对数概率已经被严重破坏，模型开始复读乱码！

### 3. 工业界标准解法：RPO / DPO + SFT-NLL 锚定
在 DPO 损失上叠加一项针对 `chosen` 回答的轻量交叉熵锚定项（`nll_weight = 0.25`）并收紧学习率：
$$
\mathcal{L}_{\text{RPO}} = \mathcal{L}_{\text{DPO}} + \lambda_{\text{nll}} \cdot \mathcal{L}_{\text{CE}}(y_w \mid x)
$$
- $\mathcal{L}_{\text{CE}}(y_w)$ 像船锚一样把好回答的绝对概率牢牢钉在高位（实测 `chosen_reward = -0.16`），同时 $\mathcal{L}_{\text{DPO}}$ 精准压低坏回答（`rejected_reward = -5.01`），实现 **Margin 大幅扩张 + 语言流畅度零退化**。

---

## 五、DeepSeek-R1 核心算法：GRPO（Group Relative Policy Optimization）

### 1. 为什么 GRPO 省掉了昂贵的 PPO Critic 网络？
传统 PPO 需要额外维护一个与策略模型同等大小的 **Value / Critic 网络** 来估计基线 $V(s)$，在单卡 8GB 显卡上显存立刻翻倍。  
**DeepSeek-R1 GRPO** 的核心洞察极其简洁：**对同一个 Prompt 独立采样一组 $G$ 条完整回答 $\{o_1, \dots, o_G\}$，用组内平均奖励直接充当基线！**

$$
A_i = \frac{r_i - \text{mean}(\{r_1, \dots, r_G\})}{\text{std}(\{r_1, \dots, r_G\}) + \epsilon}
$$

### 2. 规则可验证奖励 + KL 散度约束
- 对格式约束、关键词命中、算术/代码正确性等任务，直接用**确定性规则函数**给每条采样打分 $r_i \in [0, 1]$，完全免去训练易被 Reward Hacking 的神经奖励模型；
- 策略更新采用带 KL 惩罚的目标函数（`kl_beta = 0.08`），防止策略偏离参考模型太远导致胡言乱语：
  $$
  \mathcal{L}_{\text{GRPO}} = -\mathbb{E}_{i}\Big[A_i \cdot \log \pi_\theta(o_i \mid x)\Big] + \beta_{\text{KL}} \cdot D_{\text{KL}}\big(\pi_\theta \,\|\, \pi_{\text{ref}}\big)
  $$
- **实践价值**：只需在 SFT 阶段播下极少量格式种子，GRPO 就能通过在线自我探索把结构化输出习惯泛化到未见问题上。
