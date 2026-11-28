# 学习感悟与理论复盘索引（Insights Hub）

> 本目录专门存放每个实验阶段完成后的 **“理论结合实践”深度感悟文档**。  
> 核心写作原则：**不抄概念、不堆日志**，而是把“书本/讲义里的公式原理”和“RTX 3070 上亲手跑出来的真实数字与现象”一一对应起来，沉淀成自己的工程直觉。

- **项目总览**：[学习与实战安排.md](../学习与实战安排.md)
- **实验操作目录**：[experiments/README.md](../experiments/README.md)
- **标准写作模板**：[TEMPLATE_学习感悟模板.md](./TEMPLATE_学习感悟模板.md)

---

## 各阶段学习感悟索引

| 阶段 | 状态 | 对应实验记录 | 学习感悟文档 | 核心收获一句话总结 |
| :--- | :--- | :--- | :--- | :--- |
| **阶段 0** | ✅ 已完成 | [00_环境搭建与GPU监控验收.md](../experiments/00_环境搭建与GPU监控验收.md) | [00_环境搭建与6GB显存预算感悟.md](./00_环境搭建与6GB显存预算感悟.md) | 工程化 AI 第一课不是写模型，而是锁定稳定依赖、立住 6GB 显存红线与建立可观测性 |
| **阶段 1** | ✅ 已完成 | [01_基础模型核心算法与拆解实验.md](../experiments/01_基础模型核心算法与拆解实验.md) | [01_拆解大模型与核心算法学习感悟.md](./01_拆解大模型与核心算法学习感悟.md) | 亲眼看到 MLP 占 75% 参数、4-bit 省 62.6% 显存、激活大于 KV Cache 与漏套模板导致“出选择题”，大模型彻底祛魅 |
| **阶段 2** | ✅ 已完成 | [02_从0预训练Mini-LLM实验记录.md](../experiments/02_从0预训练Mini-LLM实验记录.md) | [02_从0预训练Mini-LLM学习感悟.md](./02_从0预训练Mini-LLM学习感悟.md) | 亲手把 23M 随机权重从 Loss `7.04`（$\approx \ln 1024$）训到 `0.0088`，真正打通“字节→概率→语言→对话”的底层直觉 |
| **阶段 2b** | ✅ 已合入 `main` | [02b_DeepSeek-V3架构复现实验记录.md](../experiments/02b_DeepSeek-V3架构复现实验记录.md) | [02b_DeepSeek-V3架构复现学习感悟.md](./02b_DeepSeek-V3架构复现学习感悟.md) | 纯 PyTorch 复现 MLA/DeepSeekMoE/Aux-Loss-Free/MTP，实证 KV 再省 58.3%、专家 `1.03×` 完美均衡与主干架构演进 |
| **阶段 2c** | ✅ 已合入 `main` | [02c_Eos-DeepSeek真实中文语料从0预训练记录.md](../experiments/02c_Eos-DeepSeek真实中文语料从0预训练记录.md) | [02c_Eos-DeepSeek真实中文语料预训练感悟.md](./02c_Eos-DeepSeek真实中文语料预训练感悟.md) | 30MB 真实中文语料 + BPE-6400 跑完 2000 步，`Val PPL` 从 `6,854.1` 降至 `42.49`，跨过“背诵→泛化”分水岭 |
| **阶段 3** | ✅ 已合入 `main` | [03_Eos-DeepSeek后训练全流程实验记录.md](../experiments/03_Eos-DeepSeek后训练全流程实验记录.md) | [03_Eos-DeepSeek后训练全流程学习感悟.md](./03_Eos-DeepSeek后训练全流程学习感悟.md) | 仅练 `2.01%` LoRA 参数跑通 SFT→DPO→GRPO→无损合并，亲历并修复 DPO 似然位移崩塌（RPO+NLL 锚定） |
| **阶段 4** | ✅ 已合入 `main` | [04_DeepSeek原生推理优化与全栈系统实验记录.md](../experiments/04_DeepSeek原生推理优化与全栈系统实验记录.md) | [04_DeepSeek原生推理优化与全栈系统学习感悟.md](./04_DeepSeek原生推理优化与全栈系统学习感悟.md) | 实证 MLA 压缩缓存省 `89.6%` 显存与短序列 Kernel 开销、定位 MTP 冻结漂移（`11.1%`），并上线 RAG/Agent 双引擎控制台 |
