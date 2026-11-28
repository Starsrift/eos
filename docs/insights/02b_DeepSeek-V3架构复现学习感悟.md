# 阶段 2b 学习感悟 · 亲手把 DeepSeek-V3 核心架构写进 Eos 主干

- **模型代号**：**Eos-DeepSeek-Mini**（`27.01M` 总参数 / `12.0M` 激活参数）
- **对应阶段**：阶段 2b — 主干架构升级（由 `exp/deepseek-v3-arch` 验证通过并合入 `main`）
- **日期**：2026-11-29
- **项目总览**：[学习与实战安排.md](../学习与实战安排.md)
- **对应实验步骤**：[02b_DeepSeek-V3架构复现实验记录.md](../experiments/02b_DeepSeek-V3架构复现实验记录.md)
- **参考理论讲义**：[02_DeepSeek-V3架构原理详解.md](../theory/02_DeepSeek-V3架构原理详解.md) · [03_GQA_Dense与DeepSeek-V3架构深度对比.md](../theory/03_GQA_Dense与DeepSeek-V3架构深度对比.md)

---

## 1. 一句话核心收获

> 以前读 DeepSeek-V3 论文觉得 MLA、细粒度 MoE、无辅助损失均衡和 MTP 离个人开发者很遥远；但用 400 行纯 PyTorch 在 RTX 3070 上亲手跑出 **`160 B` KV Cache（再省 58.3%）**、**`1.03×` 完美专家均衡** 和 **Step 20 Loss 断崖式收敛到 `0.2409`** 后，才真正体会到顶级架构设计之美在于**把数学解耦做到极致**。

---

## 2. 理论与实测的深度对照印证

### 2.1 MLA：不是在“砍头数”，而是在“压潜空间 + 拆位置”
- **理论对比**：在 GQA 时代，想要省 KV Cache 只能减少 KV 头数（`8:2`）；而 MLA 保留全部 8 个逻辑头的表达力，把 $K, V$ 压进 `64` 维的共享潜向量 $c_{KV}$，再单独拆出一个 `16` 维共享 `k_rope`。
- **实测账本**：每层每 Token 的 FP16 KV Cache 从 MHA 的 `1536 B` → GQA 的 `384 B` → MLA 的 **`160 B`**（比 MHA 省 **`89.6%`**，比 GQA 再省 **`58.3%`**）。
- **代码实现顿悟**：写 `MultiHeadLatentAttention` 时发现 `qk_head_dim = 32 + 16 = 48` 与 `v_head_dim = 32` 并不相等——而 PyTorch 原生 `F.scaled_dot_product_attention` 天然支持 $Q/K$ 与 $V$ 拥有不同最后一维，无需手写低效矩阵乘。

### 2.2 Aux-Loss-Free 负载均衡：3 行代码解决 MoE 多年顽疾
- **实验现象**：第 1 步时 8 个路由专家的负载比 `max/mean = 1.20×`；随着每步 `optimizer.step()` 后执行 `update_moe_biases()`，均衡比一路收紧：`1.20× → 1.08× → 1.06× →` **`1.03×`**，最终 8 个专家的 Token 分配占比为：
  `[12.5, 12.6, 12.7, 12.5, 12.3, 12.9, 11.9, 12.6]%`（理论完美均分 `12.5%`！）。
- **核心震撼**：最巧妙的地方在于**“路由决策用 `affinity + bias`，加权输出只用纯净 `affinity`”**——用完全不进计算图的 `register_buffer` 做负反馈调节，既不污染主任务 Loss 梯度，又彻底消灭了专家坍塌。

### 2.3 MTP 多词元预测：为什么 Step 20 的 Loss 比 Dense 快了一个数量级？
- **实测对比**：同样是种子语料，阶段 2 的 `Eos-23M (GQA Dense)` 在 Step 20 时 Loss 还在 `3.6479`；而 `Eos-DeepSeek-Mini` 在 Step 20 时主 Loss 就已经暴跌到 **`0.2409`**（MTP Loss `0.3320`），最终双头同步收敛到 `main=0.0092 / mtp=0.0044`。
- **背后直觉**：因为每一步除了要求 $h_t$ 预测 $x_{t+1}$，还通过 MTP 强制 $h_t$ 协同预测 $x_{t+2}$，相当于给隐状态注入了**双倍稠密的前瞻监督信号**；同时总参数容量更大（`27.01M`）而单 Token 只激活 `12.0M`（`44.4%`），表达效率极高。

### 2.4 实事求是的工程权衡：Python 循环 MoE 的吞吐代价
- **坦诚观察**：在相同 RTX 3070 上，`Eos-DeepSeek-Mini` 虽然单 Token 理论激活参数（`12.0M`）比 Dense（`23.08M`）更少，但实测吞吐约 **`8,124 tok/s`**（Dense 为 `36,335 tok/s`，180 步耗时 `34.03s` vs 160 步 `6.77s`）。
- **根因分析**：这是因为教学白盒版 `DeepSeekMoE` 用 Python `for expert_idx in range(8)` 循环逐个分发 Token 并做 `index_add_`，在小模型上内核启动开销（Kernel Launch Overhead）远大于矩阵乘本身。工业界在大规模 MoE 上会改用 **Grouped GEMM / Triton 融合算子**消除循环开销。看懂这个差异，才算真正理解“理论 FLOPs”与“实际 GPU 吞吐”之间的工程鸿沟。

---

## 3. 沉淀下来的架构演进策略

1. **为什么把 DeepSeek-V3 正式合入 `main` 作为 Eos 官方主干？**
   - 因为 Eos 的愿景是**随硬件升级持续扩容**：今天单卡 8GB 上 `Eos-DeepSeek-Mini` 峰值显存仅 `777.5 MiB`；未来硬件升级到 24GB 或多卡时，这套 `MLA + DeepSeekMoE + Aux-Loss-Free + MTP` 架构可以直接拉大专家数量、维度和上下文长度，天然具备大模型的扩展上限。
2. **确立“分支实验 → 数据验收 → 合入主干”的研发规范**：
   - 本次用 `exp/deepseek-v3-arch` 分支独立开发、跑通单元测试 `tests/test_deepseek_v3.py` 与 RTX 3070 对比实验后再合入 `main`，这套 Git 分支工作流将延续到阶段 3（`exp/stage3-qlora-grpo`）与阶段 4（`exp/stage4-vlm-mrope`）。
