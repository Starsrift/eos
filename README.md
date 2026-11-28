<div align="center">

# 🌌 Eos

**宇宙黎明 · Cosmic Dawn**  
*一个从零起步、随硬件算力持续进化的全流程 AI 大模型开源研发工程*

<p align="center">
  <a href="https://github.com/Starsrift/eos"><img src="https://img.shields.io/badge/GitHub-Starsrift%2Feos-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.7.1%2Bcu126-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hardware%20Baseline-RTX%203070%208GB%20(6GB%20Budget)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="GPU">
  <img src="https://img.shields.io/badge/Architecture-DeepSeek--V3%20(MLA%20%2B%20MoE%20%2B%20MTP)-blueviolet?style=flat-square" alt="Eos-DeepSeek">
</p>

<p align="center">
  <a href="#-项目愿景与四大核心能力">核心能力</a> ·
  <a href="#-随硬件演进的模型矩阵">演进路线</a> ·
  <a href="#-实测战绩rtx-3070-单卡">实测数据</a> ·
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-项目结构">项目结构</a> ·
  <a href="#-文档与学习体系">文档中心</a>
</p>

</div>

---

> **Eos** 源自古希腊神话中的**黎明女神**，也象征天文学中大爆炸之后第一批恒星点亮黑暗的 **“宇宙黎明（Cosmic Dawn）”**，同时与语言模型生成边界 `<|eos|>` 遥相呼应。  
> 项目的目标不是做一个止步于玩具的 Demo，而是打造一套**全白盒、可复现、可随硬件升级持续成长**的大模型工程底座——从消费级单卡 8GB（RTX 3070）出发，亲手点亮第一个 23M 从零预训练模型，并随着算力升级不断演化出更强的**通用模型、多模态系列与垂直领域专家模型**。

---

## ✨ 项目愿景与四大核心能力

```mermaid
flowchart TB
    ROOT["🌌 Eos · 随硬件算力持续演进的大模型工程"]
    ROOT --> P1["1. 通用模型能力\nEos Base / Instruct"]
    ROOT --> P2["2. 多模态系列能力\nEos-VL (Vision + Language)"]
    ROOT --> P3["3. 垂直领域能力\nDomain SFT / QLoRA / DPO"]
    ROOT --> P4["4. 工程底座与实时监控\nGPU Telemetry + 预算控制 + 评测导出"]

    P1 --> P1D["DeepSeek-V3 底座: MLA · DeepSeekMoE · Aux-Loss-Free · MTP\n从 27M-A12M 起步 → 随算力扩展至 100M / 500M / 1B+"]
    P2 --> P2D["ViT 视觉编码 · Projector 对齐 · LLM 解码\n分辨率显存精控 · 图文理解 / OCR / 表格图表"]
    P3 --> P3D["数据清洗 · Assistant Loss Mask (-100)\n4-bit QLoRA · DPO 偏好对齐 · 防退化评测"]
    P4 --> P4D["1秒级 WebSocket GPU 遥测控制台\n6GB 显存红线守护 · CPU 权重合并 · 量化部署"]
```

### 1. 🧠 通用模型能力（General LLM）
- **纯 PyTorch 白盒双架构实现（已升级 DeepSeek-V3 主干）**：不依赖黑盒训练框架，完整手写两代主流现代大模型架构：
  - **经典 Dense 基线（`Eos-23M`）**：`Byte-Level BPE` + `RMSNorm` + `RoPE` + `GQA` + `SDPA` + `SwiGLU`；
  - **前沿稀疏主干（`Eos-DeepSeek-Mini`）**：完整复现 **DeepSeek-V3** 四大核心——**MLA 多头潜在注意力（Decoupled RoPE）** + **DeepSeekMoE（共享专家 + 细粒度 Top-K 路由专家）** + **Aux-Loss-Free 无辅助损失负载均衡** + **MTP 多词元预测**。
- **完整生命周期**：打通 `Tokenizer 训练 → Pre-training 预训练 → Full SFT 指令微调 → 偏好对齐（DPO / GRPO）` 全流程。
- **随算力平滑扩容**：代码内置可伸缩配置，单卡 8GB 可快速跑通 `Eos-DeepSeek-Mini`（`27.01M` 总参 / `12.0M` 激活），未来升级至 24GB 单卡或多卡节点时，无需重写底层即可无缝扩展专家规模、上下文长度与语料量级。

### 2. 🖼️ 多模态系列能力（Multimodal VLM）
- **三段式图文联合架构**：`Vision Encoder (ViT)` 视觉特征提取 → `Projector / Merger` 跨模态对齐 → `LLM Decoder` 联合自回归生成。
- **单卡友好的视觉预算控制**：通过精确约束图像 `min_pixels / max_pixels`（如 `256×28×28` 至 `512×28×28`）与冻结 ViT 策略，在 6GB 显存红线内跑通 `Qwen2-VL-2B-Instruct` 识图与微调，并为后续自研 **Eos-VL** 多模态系列奠定架构与数据闭环。
- **覆盖场景**：界面截图解析、文档 OCR、表格结构化抽取、技术图表与监控曲线理解。

### 3. 🎯 垂直领域能力（Domain Specialization）
- **面向真实业务的定向强化**：基于开源强基座（`Qwen2.5-1.5B-Instruct` 起步，随硬件平滑切换 3B / 7B / 14B），围绕代码助手、知识问答、结构化抽取等垂直场景走通企业级后训练闭环：
  - **数据工程**：JSONL 规范校验、去重、长度过滤与严格的 **Assistant Loss Mask（`-100`）**；
  - **高效微调与对齐**：4-bit NF4 **QLoRA** + Gradient Checkpointing + **DPO** 偏好对齐；
  - **自动评测与防退化**：领域题 + 通用能力回归题双轨评测，量化对比 `Base vs SFT vs DPO`；
  - **安全导出**：CPU 内存无损合并 LoRA 权重（避免 8GB 显卡 OOM），导出 `safetensors` / GGUF。

### 4. 📊 全栈工程配套与实时 GPU 监控（Infra & Telemetry）
- **1 秒级实时 GPU 遥测 Web 控制台**（FastAPI + WebSocket + NVML）：
  - 实时推送 GPU 算力利用率、显存占用（已用/总量/剩余）、核心温度、实时功耗与上限、风扇转速、核心/显存频率、PCIe 链路及当前占用 GPU 的进程列表；
  - 滚动时间序列折线图，同步展示本机 CPU 与系统内存状态；
  - **显存预算评估器**：自动比对当前剩余显存与基础模型 / 多模态模型的推理及 QLoRA 训练需求；
  - **5 阶段 AI 全流程状态看板**：集中展示数据、底座、训练、评测与导出状态。
- **确定性工程环境**：通过 `uv` + `pyproject.toml` + `uv.lock` 锁定经过实测验证的 CUDA PyTorch 与 HuggingFace 稳定版本组合，避免大版本漂移。

<div align="center">
  <img src="./docs/assets/gpu_monitor_console.png" alt="Eos 实时 GPU 监控与 AI 全流程控制台" width="96%">
  <br>
  <sub><b>Eos 实时 GPU 遥测与全流程 Web 控制台</b>（RTX 3070 8GB 实机运行截图：1 秒级算力/显存/温度/功耗曲线 + 6GB 预算红线动态评估）</sub>
</div>

---

## 🚀 随硬件演进的模型矩阵

> Eos 的核心设计哲学是 **“一套架构，阶梯成长”**——硬件每升级一次，通用能力、多模态分辨率与垂直精度就随之跃迁一个台阶：

| 演进纪元 | 目标硬件算力 | 通用模型路线（Eos LLM） | 多模态路线（Eos-VL） | 垂直领域路线（Domain） | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Epoch 1 · 黎明起点** | 单卡 **8GB VRAM**<br>（当前基线：RTX 3070，6GB 红线） | `Eos-23M (GQA)` → **`Eos-DeepSeek-29M`**（30MB 真实中文语料预训练 `Val PPL 42.49`） | _基础阶段聚焦纯文本 LLM（留待 Epoch 2 展开）_ | **`Eos-DeepSeek-29M`** LoRA SFT → DPO+NLL → **GRPO** → MLA/MTP + RAG/Agent 控制台上线 | ✅ **基础主线已完成（阶段 0–4 全部合入 `main`）** |
| **Epoch 2 · 算力进阶** | 单卡 **16GB–24GB VRAM**<br>（如 RTX 4090 / 3090 / 5090） | **`Eos-100M ~ 300M`**（Dense / Sparse MoE）百兆~GB 级大语料预训练 | 高分辨率多图 VLM 微调 + 探索自研 `Eos-VL` 视觉投影联合训练 | 7B 级基座领域微调 + 长上下文（4K–8K）+ 推理对齐（GRPO） | 🧭 **规划中** |
| **Epoch 3 · 集群跃迁** | **多卡 / 48GB+ VRAM**<br>（本地工作站 / 云端算力节点） | **`Eos-1B+`** 通用语言基座 + 长度外推（YaRN）+ 全链路对齐 | 原生多模态统一架构（图文/文档/多轮视觉推理） | 领域大模型集群化微调 + RAG / Agent 工具调用 + 量化高并发服务 | 🔭 **远期愿景** |

---

## 📈 实测战绩（RTX 3070 单卡）

所有数据均由本机 **NVIDIA GeForce RTX 3070（8GB）** 实测产出，原始 JSON 报告均留档可查：

### 阶段 0：工程底座与实时监控台（✅ 已完成）
- 锁定 `Python 3.13` + `torch==2.7.1+cu126` + `transformers 4.57.x` + `peft 0.17.x` + `bitsandbytes 0.48.x`；
- 1 秒级 WebSocket 实时 GPU 控制台上线（`http://127.0.0.1:8080`），全量 `pytest` 验收通过。

### 阶段 1：核心算法白盒验证 & `Qwen2.5-1.5B-Instruct` 深度拆解（✅ 已完成）
- **参数账本实测（`1.544B`）**：SwiGLU MLP **`74.89%`**（`1156.06M`）· Embedding `15.12%` · GQA Attention `9.99%` · RMSNorm `0.01%`。
- **显存量化实测**：`FP16` 加载 `2944.4 MiB` → **`4-bit NF4`** 加载 **`1101.7 MiB`**，直接节省 **`62.6%`（`1842.7 MiB`）**。
- **手写底层解码实测**：开启 KV Cache 后，36 Token 短序列生成速度由 `10.80 tok/s` 提升至 **`14.08 tok/s`（`1.30×`）**；实证了不套 ChatML 模板会导致 Instruct 模型退化为“试卷续写”。

### 阶段 2 & 2b：`Eos-23M` 与 `Eos-DeepSeek-Mini`（DeepSeek-V3 主干）同机实测对比（✅ 已合入 `main`）

| 对比维度 | `Eos-23M`（GQA Dense 基线） | `Eos-DeepSeek-Mini`（**`main` 主干：MLA + MoE + MTP**） | 核心提升 |
| :--- | :--- | :--- | :--- |
| **总参数量** | `23.08M` | **`27.01M`**（含 `1.74M` MTP 模块） | 更大稀疏知识容量 |
| **单 Token 激活参数** | `23.08M` (`100%`) | **`12.0M` (`44.4%`)** | 稀疏专家显著降低单 Token 计算量 |
| **KV Cache / Token / 层 (FP16)** | `384 B` (GQA 8:2) / `1536 B` (MHA) | **`160 B` (MLA)** | **比 MHA 省 89.6%，比 GQA 再省 58.3%** |
| **Step 20 主 Loss** | `3.6479` | **`0.2409`**（MTP Loss `0.3320`） | MTP 多词元监督带来极速早期收敛 |
| **最终预训练 Loss** | `0.0088` (160 步 / `6.77s`) | **`0.0092`**（MTP `0.0044`，180 步 / `34.03s`） | 主头与 $t+2$ 预测头同步收敛 |
| **轻量 SFT Loss（`-100` 掩码）** | `1.3623 → 0.0005` | **`1.4661 → 0.0007`** | 完整对齐 `<\|user\|>/<\|assistant\|>` 问答 |
| **峰值显存 (RTX 3070)** | `702.5 MiB` | **`777.5 MiB`** | 仅为 6GB 红线的 `12.7%` |
| **8 专家负载均衡 (`max/mean`)** | — (Dense) | `1.20× →` **`1.03×`**（各专家 `11.9%–12.9%`） | Aux-Loss-Free 零惩罚实现近乎完美均衡 |

| 训练阶段 | 输入 Prompt | 自研模型真实生成输出 |
| :--- | :--- | :--- |
| **Step 0（纯随机权重）** | `分组查询注意力GQA` | `分组查询注意力GQA入为通过无一查点...`（非法 UTF-8 乱码） |
| **Pre-train 后** | `分组查询注意力GQA` | `分组查询注意力GQA，在保持模型表达能力的同时大幅压缩推理阶段的KV缓存显存。` |
| **轻量 SFT 后** | `<\|user\|>什么是GQA？<\|assistant\|>` | `什么是GQA？分组查询注意力GQA让多个查询头共享少量键值头，能大幅压缩推理阶段的KV缓存显存。` |

### 阶段 2c：`Eos-DeepSeek-29M` 真实中文语料 2,000 步从 0 预训练（✅ 已合入 `main`）
- **语料与词表**：流式拉取 `30 MB` 开源中文语料（`42,286` 篇文档），从 0 训练 `6,400` 自定义 BPE 词表与 `uint16 np.memmap` 分片（`7.20M` 训练 / `0.38M` 独立验证）。
- **断点续训与泛化**：`Step 0 → 500 → 2000` 累计处理 `12.29M` 真实中文 Token（耗时 `11.3 min`，吞吐 `17.9k–22.9k tok/s`，峰值显存 **`1,718.9 MiB`**，8 专家均衡比 **`1.09×`**），未见验证集 **`Val PPL` 从 `6,854.1` 降至 `42.49`（降幅 161 倍）**。

### 阶段 3：`Eos-DeepSeek-29M` 后训练全流程四版本横评（✅ 已实测，`10/10` 单测）

基于阶段 2c 自研预训练底座 `eos_ds_best.pt`，在单卡 RTX 3070（峰值显存仅 **`1,285.0 MiB`**）跑通 **LoRA SFT → DPO+NLL 锚定（修复似然位移崩塌）→ DeepSeek-R1 GRPO → 无损合并导出**：

| 后训练阶段 | 核心算法与配置 | 领域 QA 得分 | DPO 偏好胜率 | 平均 LogProb Margin | **GRPO 规则奖励** | 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Base 预训练基座** | `eos_ds_best.pt`（`Val PPL = 42.49`） | `0.056` | `0.0%` | `-106.20` | `0.100` | — |
| **2. LoRA SFT** | 54 层 MLA+SharedExpert（仅练 **`2.01%`** 参数）+ `-100` Loss Mask | **`1.000`** | **`100.0%`** | `+118.77` | `0.800` | `47.43s` |
| **3. DPO + NLL 锚定 (RPO)** | `beta=0.1, nll_weight=0.25, lr=6e-5`（规避纯 DPO 似然位移崩塌） | **`1.000`** | **`100.0%`** | **`+169.95`** | `0.800` | `8.22s` |
| **4. DeepSeek-R1 GRPO** | `G=4` 组采样，**零 Critic**，规则奖励 + `kl_beta=0.08` | **`1.000`** | **`100.0%`** | `+163.22` | **`0.900`** (**9×**) | `120.41s` |
| **5. 无损合并导出** | 54 层 `LoRALinear` 合并回 `nn.Linear` → `eos_ds_29m_merged.pt` | 最大 Logits 误差 **`7.63e-06`** | — | — | 部署零额外延迟 | `< 1s` |

### 阶段 4：DeepSeek 原生推理优化、RAG/Agent 与双引擎控制台（✅ 已合入 `main`，`12/12` 单测）
- **显存与缓存实测**：`eos_ds_29m_merged.pt` 权重 FP32 `110.91 MB` → **FP16 `55.46 MB`**；MLA 压缩 KV Cache（41 Tokens）仅占 **`47,040 B`**（对比等效 MHA `451,584 B` **节省 `89.6%`**），与无缓存基线 **`100%` 逐 Token 一致**。
- **MTP 无损投机解码**：Depth=1 投机解码减少前向次数 `41 → 37`（接受率 `11.1%`，`100%` 逐 Token 一致），并实证 SFT 同步微调 MTP 头的重要性。
- **全栈应用上线**：零依赖 BM25 本地知识库索引 **`219`** 个项目文档块 + 3 工具安全 Agent（实时 GPU 监控 / AST 算术 / 文档检索）+ Web 控制台支持 `Eos-DeepSeek-29M` 与 `Qwen2.5-1.5B` 双引擎热切换。

---

## ⚡ 快速开始

### 1. 环境准备与稳定依赖安装

本项目采用 `uv` 管理依赖，已锁定 Windows / Linux 均可复现的 CUDA 12.6 稳定依赖组合：

```powershell
git clone https://github.com/Starsrift/eos.git
cd eos

# 安装稳定版 PyTorch (cu126) + Transformers / PEFT / BitsAndBytes + 开发测试依赖
uv sync --extra ai --extra dev --link-mode=copy
```

### 2. 启动实时 GPU 监控与 AI 全流程控制台

```powershell
uv run ai-pipeline
# 打开浏览器访问 http://127.0.0.1:8080
```

### 3. 运行各阶段核心实验

```powershell
# [阶段 1A] 零下载核心算法白盒验证（BPE / RMSNorm / RoPE / GQA / SwiGLU / LoRA / Top-P，约 2 秒）
uv run python -m ai_pipeline.labs.stage1_core_algorithms

# [阶段 1B] 下载并全维度拆解 Qwen2.5-1.5B-Instruct（分词 / 参数 / FP16 vs NF4 显存 / KV Cache / 手写采样）
uv run python -m ai_pipeline.labs.stage1_dissect_base

# [阶段 2] 从 0 训练 Eos-23M（GQA Dense 基线 + 轻量 SFT）
uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --steps 160

# [阶段 2b · 主干] 从 0 训练 Eos-DeepSeek-Mini（MLA + DeepSeekMoE + Aux-Loss-Free + MTP）
uv run python -m ai_pipeline.from_scratch.train_deepseek --steps 180

# [阶段 2c · 真实中文语料] 30MB 中文语料 + 6400 BPE + memmap 预训练与断点续训
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 500
uv run python -m ai_pipeline.from_scratch.pretrain_eos_ds --max-mb 30 --vocab-size 6400 --steps 1500 --resume

# [阶段 3 · 后训练全流程] 在自研底座上跑通 LoRA SFT -> DPO+NLL -> GRPO -> 四版本评测 -> 无损合并
uv run python -u -m ai_pipeline.posttrain.stage3_ds_posttrain

# [阶段 4 · 推理加速与系统压测] MLA 压缩 KV Cache + MTP 投机解码 + 本地 RAG/Agent 基准验证
uv run python -u -m ai_pipeline.serving.benchmark_stage4

# 运行全部自动化与架构单元测试
uv run pytest -v
```

---

## 🗂️ 项目结构

```text
eos/
├── configs/                                  # 硬件预算与模型配置（严格 6GB 红线）
│   ├── pipeline.yaml                         # 全局路径、服务端口与显存阈值配置
│   ├── base_model.yaml                       # 基础语言模型配置（Qwen2.5-1.5B + 4-bit QLoRA）
│   └── multimodal_model.yaml                 # 多模态模型配置（Qwen2-VL-2B + 分辨率约束）
├── docs/                                     # 知识库与研发日志（原生适配 Obsidian 双链阅读）
│   ├── 学习与实战安排.md                      # 唯一项目总览（路线图与各阶段文档总入口）
│   ├── assets/                               # 控制台运行截图与展示配图
│   ├── theory/                               # 理论原理讲义（01 核心算法、02 DeepSeek-V3、03 GQA vs DS-V3、04 SFT/DPO/GRPO）
│   ├── experiments/                          # 各阶段详细实验步骤、实测数据与实验计划
│   ├── insights/                             # 各阶段“理论结合实践”深度学习感悟与复盘
│   └── 问题复现/                              # 典型故障与数据/训练踩坑复现库（一个问题一个文件夹）
├── src/ai_pipeline/
│   ├── from_scratch/                         # 🌌 Eos 从 0 预训练核心实现（纯 PyTorch 白盒）
│   │   ├── tokenizer_train.py                # 自定义 Byte-Level BPE 分词器训练
│   │   ├── model.py                          # GQA Dense 基线（Eos-23M）
│   │   ├── pretrain.py                       # Dense 基线预训练 + 轻量 SFT
│   │   ├── deepseek_v3.py                    # DeepSeek-V3 主干（MLA + DeepSeekMoE + Aux-Loss-Free + MTP）
│   │   ├── train_deepseek.py                 # Eos-DeepSeek-Mini 预训练与对比基准
│   │   ├── corpus_builder.py                 # 真实中文语料流式拉取、去重、BPE-6400 与 uint16 memmap 构建
│   │   └── pretrain_eos_ds.py                # 生产级断点续训与 Val PPL 监控预训练器
│   ├── posttrain/                            # 🎯 Eos-DeepSeek 白盒后训练全流程（阶段 3）
│   │   ├── lora_ds.py                        # MLA + Shared-Expert LoRA 注入与无损合并
│   │   ├── dataset_sft.py                    # Assistant Loss Mask (-100)、DPO 偏好对与 GRPO 规则题集
│   │   └── stage3_ds_posttrain.py            # LoRA SFT -> DPO+NLL (RPO) -> DeepSeek-R1 GRPO -> 四版本评测与导出
│   ├── serving/                              # ⚡ DeepSeek 原生推理引擎与 RAG/Agent（阶段 4）
│   │   ├── mla_engine.py                     # MLA 压缩 KV Cache 与 MTP Depth=1 无损投机解码
│   │   ├── rag_agent.py                      # 零依赖 BM25 本地文档 RAG 与安全 Agent 工具路由
│   │   └── benchmark_stage4.py               # 推理显存/吞吐与 RAG/Agent 端到端基准脚本
│   ├── labs/                                 # 算法验证与开源模型拆解实验室
│   ├── models/                               # 基础 LLM 与多模态 VLM 统一封装与显存注册表
│   ├── monitor/                              # NVML / nvidia-smi 实时 GPU 与系统遥测引擎
│   ├── pipeline/                             # 数据校验 → QLoRA 微调 → 自动评测 → CPU 合并导出
│   ├── config.py                             # YAML 配置加载器
│   └── server.py                             # FastAPI + WebSocket 监控与控制台后端
├── web/                                      # 实时 GPU 状态曲线与 AI 全流程 Web 控制台前端
├── data/                                     # 原始数据、清洗数据与 SFT 示例数据
├── models/                                   # 本地模型权重、LoRA Adapters 与合并导出产物（已 gitignore）
├── outputs/                                  # 实验结构化报告与轻量分词器产物（大权重已 gitignore）
└── tests/                                    # 自动化测试套件
```

---

## 📚 文档与学习体系

本项目遵循 **“总览统筹 → 理论打底 → 逐步实操 → 复盘感悟”** 的闭环沉淀方式，全部文档统一维护在 `docs/` 下：

- **项目总览**：[docs/学习与实战安排.md](./docs/学习与实战安排.md)
- **理论讲义**：[01_大模型核心算法与流程.md](./docs/theory/01_大模型核心算法与流程.md) · [02_DeepSeek-V3架构原理详解.md](./docs/theory/02_DeepSeek-V3架构原理详解.md) · [03_GQA_Dense与DeepSeek-V3架构深度对比.md](./docs/theory/03_GQA_Dense与DeepSeek-V3架构深度对比.md) · [04_后训练对齐原理_SFT_DPO_GRPO.md](./docs/theory/04_后训练对齐原理_SFT_DPO_GRPO.md)
- **实验步骤与计划目录**：[docs/experiments/README.md](./docs/experiments/README.md)（含已完成阶段 0–4 实测全记录、实验计划与标准模板）
- **理论结合实践感悟**：[docs/insights/README.md](./docs/insights/README.md)（沉淀每个阶段从理论公式到真实 GPU 现象的深度复盘）
- **问题复现分区**：[docs/问题复现/README.md](./docs/问题复现/README.md)（一个问题一个独立文件夹，收录真实踩坑复现脚本、根因证据与修复单测）

---

## 🗺️ 近期迭代清单（Roadmap）

- [x] **阶段 0**：工程骨架、CUDA 稳定依赖锁、6GB 显存红线与 1 秒级实时 GPU 监控控制台
- [x] **阶段 1**：核心算法零下载白盒验证 + `Qwen2.5-1.5B-Instruct` 全维度拆解实测
- [x] **阶段 2**：`Eos-23M` 从 0 预训练（自定义 BPE + GQA Dense + AMP + 轻量 SFT）
- [x] **阶段 2b**：**DeepSeek-V3 主干架构升级**（MLA + DeepSeekMoE + Aux-Loss-Free + MTP，验收合入 `main`）
- [x] **阶段 2c**：`Eos-DeepSeek-29M` 真实中文语料从 0 预训练（`6400` BPE + memmap，2000 步 `Val PPL 6854 → 42.49`）
- [x] **阶段 3**（`exp/stage3-ds-posttrain`）：`Eos-DeepSeek-29M` 后训练全流程（Assistant Loss Mask + `2.01%` LoRA SFT + DPO+NLL 修复似然位移 + DeepSeek-R1 GRPO + 四版本评测 + 无损合并导出）
- [x] **阶段 4**（`exp/stage4-ds-serving-agent`）：DeepSeek 原生推理加速（MLA 压缩缓存省 `89.6%` + MTP 无损投机解码）、基础模型双引擎 Web 对话控制台、BM25 本地 RAG（219 块）与 3 工具安全 Agent
- [ ] **远期算力升级演进**：随硬件升级逐步推进更大语料预训练、`Eos-100M+`、通用 SFT + MTP 同步微调、多模态与长上下文推理对齐
