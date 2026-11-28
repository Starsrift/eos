# 03 · GQA Dense vs DeepSeek-V3 架构深度对比

> 本文基于 **Eos** 项目在同一台 **RTX 3070（8GB）** 上亲手实现的两个纯 PyTorch 白盒架构进行逐层、逐公式、逐指标的深度对比：
> - **经典主流代（GQA Dense）**：`Eos-23M` — [src/ai_pipeline/from_scratch/model.py](../../src/ai_pipeline/from_scratch/model.py)（Qwen2.5 / Llama 3 同构）
> - **前沿演进代（DeepSeek-V3）**：`Eos-DeepSeek-Mini` — [src/ai_pipeline/from_scratch/deepseek_v3.py](../../src/ai_pipeline/from_scratch/deepseek_v3.py)（MLA + DeepSeekMoE + Aux-Loss-Free + MTP）

---

## 一、一图看懂两代架构的本质跃迁

如果把 **GQA Dense（Llama 3 / Qwen2.5 时代）** 概括为“把标准 Transformer 打磨到极致的稠密架构”，那么 **DeepSeek-V3** 就是通过**四重解耦**（潜空间与多头解耦、位置与内容解耦、总容量与单步算力解耦、负载均衡与主梯度解耦），打破了稠密模型的显存与扩展上限：

```mermaid
flowchart LR
    subgraph GQA_DENSE["经典代：GQA Dense（Eos-23M / Llama 3 / Qwen2.5）"]
        direction TB
        G1["输入隐状态 h_t"] --> G2["RMSNorm"]
        G2 --> G3["GQA 注意力 (8Q : 2KV)\n直接对完整 K/V 做 RoPE 并缓存"]
        G3 --> G4["残差 + RMSNorm"]
        G4 --> G5["单一稠密 SwiGLU FFN\n100% 参数对每个 Token 全激活"]
        G5 --> G6["单头 Next-Token 损失\n只预测 x_{t+1}"]
    end

    subgraph DS_V3["前沿代：DeepSeek-V3（Eos-DeepSeek-Mini 主干）"]
        direction TB
        D1["输入隐状态 h_t"] --> D2["RMSNorm"]
        D2 --> D3["MLA 潜在注意力 + Decoupled RoPE\n低秩压缩 KV -> 只缓存 c_KV + 共享 k_rope"]
        D3 --> D4["残差 + RMSNorm"]
        D4 --> D5["DeepSeekMoE + Aux-Loss-Free\n2 共享专家 + 8 路由专家(Top-2)\n仅激活 44.4% 参数 · 非梯度动态偏置均衡"]
        D5 --> D6["MTP 多词元预测 (Depth=1)\n主头预测 x_{t+1} + 0.3× 预测 x_{t+2}"]
    end
```

---

## 二、核心维度全景对比表

| 对比维度 | GQA Dense（`Eos-23M`） | DeepSeek-V3（`Eos-DeepSeek-Mini`） | 架构演进意义 |
| :--- | :--- | :--- | :--- |
| **代表开源家族** | Llama 3 / Qwen2.5 / Mistral | DeepSeek-V3 / DeepSeek-R1 | 从“极简稠密”迈向“高压缩稀疏” |
| **注意力机制** | **GQA**（多个 Q 头共享少量 KV 头） | **MLA**（低秩潜向量压缩 + 升维恢复多头） | 不靠牺牲逻辑头数换显存，压缩率更高 |
| **RoPE 注入方式** | 直接旋转全部 $Q, K$ 维度 | **Decoupled RoPE**（`nope` 内容段 + 共享 `rope` 位置段分离） | 避免位置矩阵阻碍推理矩阵吸收 |
| **KV Cache 缓存内容** | 展开后的 $K, V$（按 KV 头数缩减） | 仅缓存极窄的 $c_{KV}$ 与单头共享 $k^R$ | 长上下文显存与带宽压力断崖式下降 |
| **前馈网络 (FFN)** | 单一大 SwiGLU（全量激活 `100%`） | 首层 Dense + 后续层 **DeepSeekMoE**（共享专家 + 细粒度 Top-K 路由） | **参数容量与单 Token 计算量彻底解耦** |
| **MoE 负载均衡** | 无（稠密架构无路由问题） | **Aux-Loss-Free**（非梯度 `expert_bias` 动态负反馈） | 杜绝专家坍塌且零辅助损失干扰主梯度 |
| **训练监督目标** | 标准因果语言建模 $\mathcal{L}_{t+1}$ | **MTP** 联合目标 $\mathcal{L}_{t+1} + \lambda \mathcal{L}_{t+2}$ | 更稠密的前瞻监督 + 推理可解锁投机解码 |
| **实现与调优复杂度** | 低（~240 行纯 PyTorch，小模型吞吐极高） | 中高（~400 行，大规模需融合算子发挥稀疏加速） | 工程门槛换取更高的 Scaling 上限 |

---

## 三、深度拆解 1：注意力与 KV Cache — GQA vs MLA

### 1. 为什么 GQA 会遇到瓶颈？
在标准多头注意力（MHA）中，假设每层有 $H$ 个头、每头维度 $d_h$，每个 Token 必须缓存 $2 \cdot H \cdot d_h$ 个数值（$K$ 和 $V$）。
- **GQA 的做法是“减法”**：把 KV 头数从 $H$ 砍到 $H_{kv}$（如 `8:2` 砍掉 75%），每 Token 缓存 $2 \cdot H_{kv} \cdot d_h$。
- **GQA 的天花板**：如果你继续把 $H_{kv}$ 砍到 `1`（退化成 MQA），压缩率到头了，且多头键值表征多样性受损。

### 2. MLA 怎么做到的“既省显存、又保表达力”？
MLA 不再硬砍逻辑头数，而是利用**低秩压缩（Low-Rank Joint Compression）**把 $K$ 和 $V$ 共同塞进一个紧凑潜向量 $c_{KV} \in \mathbb{R}^{d_c}$：
$$
c_{KV} = \text{RMSNorm}(x W_{DKV}), \quad k_{\text{nope}} = c_{KV} W_{UK}, \quad v = c_{KV} W_{UV}
$$
同时为了防止 RoPE 破坏低秩矩阵的代数结合性，把位置编码拆到独立维度 `qk_rope_head_dim` 上，且所有头**共享同一个单头 $k^R$**：
$$
q = [q_{\text{nope}};\; \text{RoPE}(q_{\text{rope}})], \quad k = [k_{\text{nope}};\; \text{RoPE}(k^R)]
$$
推理生成时，模型**完全不需要缓存展开的 $K$ 和 $V$**，只需要把窄向量 $c_{KV}$ 和单头 $k^R$ 存进 KV Cache！

### 3. 字节级账本（代入 Eos 实测超参，FP16 = 2 Bytes）
在 `dim=384, n_heads=8, head_dim=48` 与 `kv_lora_rank=64, qk_rope_head_dim=16` 条件下：

| 注意力架构 | 每层每 Token 缓存元素数公式 | 实际元素数 | FP16 字节数 | 相对 MHA 压缩 | 相对 GQA 再压缩 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MHA (8:8)** | $2 \times H \times d_h = 2 \times 8 \times 48$ | `768` | `1536 B` | 基准 | — |
| **GQA (8:2)** | $2 \times H_{kv} \times d_h = 2 \times 2 \times 48$ | `192` | `384 B` | `-75.0%` | 基准 |
| **MLA (DeepSeek-V3)** | $d_c + d_{\text{rope}} = 64 + 16$ | **`80`** | **`160 B`** | **`-89.6%`** | **`-58.3%`** |

> **长上下文含义**：在 32K / 128K 长上下文场景下，MLA 直接让同样的显卡塞下 **2.4 倍于 GQA、9.6 倍于 MHA** 的并发请求或序列长度。

---

## 四、深度拆解 2：前馈网络 — Dense SwiGLU vs DeepSeekMoE

### 1. Dense SwiGLU 的强项与死结
我们在阶段 1 拆解 `Qwen2.5-1.5B` 时实测过：**SwiGLU MLP 独自吃掉了 74.89% 的总参数**。
- 在 Dense 架构下，所有知识都堆在同一个大 MLP 里，无论输入是一个简单标点符号还是复杂专业术语，都必须把 100% 的参数全算一遍——**想扩知识容量，推理成本必然线性暴涨**。

### 2. DeepSeekMoE 的“分工制”设计
在 [deepseek_v3.py](../../src/ai_pipeline/from_scratch/deepseek_v3.py) 中，除了第 0 层保留 Dense FFN 稳定浅层特征外，第 1–5 层全部改为：
- **2 个常驻共享专家（Shared Experts）**：每个 Token 都必经，专门消化通用语法、连接词与高频常识，避免路由专家重复学基础能力。
- **8 个细粒度路由专家（Routed Experts），每 Token 仅选 Top-2**：把专家做小做细，提高组合自由度（$\binom{8}{2} = 28$ 种专业组合）。
- **结果**：总参数 `27.01M` 超过 `Eos-23M`，但推理时每个 Token 实际参与计算的激活参数只有 **`12.0M`（`44.4%`）**。

### 3. Aux-Loss-Free 动态偏置 vs 传统辅助损失
- **传统 MoE**：加辅助损失 $\mathcal{L} = \mathcal{L}_{\text{LM}} + \alpha \mathcal{L}_{\text{balance}}$，平衡项的梯度直接和语言建模梯度“打架”，经常掉点。
- **DeepSeek-V3 做法**：路由选人用 `sigmoid(gate(x)) + expert_bias`，但加权求和只用纯净的 `sigmoid(gate(x))`；每步 `optimizer.step()` 后直接按负载误差符号调整非梯度 Buffer：
  $$
  b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{L} - L_i)
  $$
  在 RTX 3070 实测中，8 个路由专家的 `max/mean` 均衡比在 180 步内从 `1.20×` 丝滑收紧至 **`1.03×`**（各专家负载 `11.9%–12.9%`，理想均分 `12.5%`），零梯度干扰。

---

## 五、深度拆解 3：训练目标 — 单步预测 vs MTP 多词元预测

| 维度 | GQA Dense（单步自回归） | DeepSeek-V3（MTP Depth=1） |
| :--- | :--- | :--- |
| **每步切片长度** | `seq_len + 1`（构造 `x`, `y_{t+1}`） | `seq_len + 2`（构造 `x`, `y_{t+1}`, `y_{t+2}`） |
| **损失函数** | $\mathcal{L} = \text{CE}(p_{t+1}, x_{t+1})$ | $\mathcal{L} = \text{CE}(p_{t+1}, x_{t+1}) + 0.3 \cdot \text{CE}(p_{t+2}, x_{t+2})$ |
| **参数与推理成本** | 无额外头 | 训练多 `1.74M`（复用 `lm_head`）；**标准推理可完全丢弃，零推理开销** |
| **进阶价值** | 常规逐词生成 | 训练前瞻规划更强；推理阶段还可直接当草稿头做**投机解码（Speculative Decoding）** |

---

## 六、RTX 3070 同机实测总表（真机数据对比）

数据来源：[stage2_report.json](../../outputs/from_scratch/stage2_report.json) vs [deepseek_v3_report.json](../../outputs/from_scratch/deepseek_v3_report.json)

| 实测指标 | `Eos-23M`（GQA Dense） | `Eos-DeepSeek-Mini`（DeepSeek-V3） | 现象解读 |
| :--- | :--- | :--- | :--- |
| **总参数量** | `23.08M` | **`27.01M`**（含 `1.74M` MTP） | MoE 架构更易扩张总容量 |
| **单 Token 激活参数** | `23.08M` (`100%`) | **`12.0M` (`44.4%`)** | 理论单 Token FLOPs 减半以上 |
| **KV Cache / Token / 层** | `384 B` | **`160 B`** | MLA 比 GQA 再省 **`58.3%`** |
| **Step 1 初始主 Loss** | `7.0419` | `7.0125`（MTP `7.0081`） | 均精准贴合 $\ln(1024) \approx 6.93$ |
| **Step 20 主 Loss** | `3.6479` | **`0.2409`**（MTP `0.3320`） | **MTP 稠密监督 + MoE 带来极速早期收敛** |
| **最终预训练主 Loss** | `0.0088`（160 步） | `0.0092`（MTP `0.0044`，180 步） | 双头同步稳定收敛 |
| **轻量 SFT Loss（60 步）** | `1.3623 → 0.0005` | `1.4661 → 0.0007` | `-100` Loss Mask 均精准学会对话 |
| **RTX 3070 峰值显存** | `702.5 MiB` | `777.5 MiB` | 仅多 `75 MiB`，稳居 6GB 红线 `13%` 以内 |
| **实测训练吞吐** | **`36,335 tok/s`**（`6.77s`） | `8,124 tok/s`（`34.03s`） | **见下方工程权衡分析** |
| **8 专家均衡比 `max/mean`** | — | `1.20× →` **`1.03×`** | Aux-Loss-Free 实战完美生效 |

### 为什么实测吞吐 GQA Dense 反而比 MoE 更快？（关键工程认知）
在 `20M` 级别的小模型上，单次矩阵乘本来就极快（微秒级），GPU 算力并未打满。白盒教学版 `DeepSeekMoE` 使用了 Python `for expert_idx in range(8)` 循环按专家切片并 `index_add_`，**8 次串行小 Kernel 启动开销**主导了单步耗时，导致实测吞吐（`8,124 tok/s`）低于单次大矩阵乘的 Dense（`36,335 tok/s`）。  
而在百兆/十亿级模型 + 工业级 **Grouped GEMM / Triton 融合算子** 环境下，计算密集度反超启动开销，DeepSeekMoE 稀疏激活的吞吐与成本优势才会彻底爆发。

---

## 七、工程选型与随硬件演进指南

| 场景 / 硬件阶段 | 更适合的架构 | 核心理由 |
| :--- | :--- | :--- |
| **极致精简教学 / 端侧极小模型（< 50M）** | **GQA Dense** | 代码极简、无路由开销、原生大矩阵乘在端侧推理最快 |
| **超长上下文（32K–128K） / 高并发部署** | **DeepSeek-V3（MLA）** | KV Cache 比 GQA 再压缩近 60%，显存带宽收益巨大 |
| **随硬件持续扩容（8GB → 24GB → 多卡集群）** | **DeepSeek-V3（MLA + MoE + MTP）** | 可在不爆单 Token 算力的前提下不断增加路由专家数与维度，具备更高的 Scaling 天花板 |

这也是 **Eos** 最终选择**保留 `model.py`（GQA Dense）作为经典对照基线，同时将 `deepseek_v3.py`（DeepSeek-V3）正式立为 `main` 官方演进主干**的根本原因：先在小模型上把最前沿的底层数学和工程细节完全吃透，未来每升级一次显卡，这套主干架构就能直接承载更强的通用能力。
