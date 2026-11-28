<div align="center">

# 🌌 Eos

**宇宙黎明 · Cosmic Dawn**  
*一个从零起步、随硬件算力持续进化的全流程 AI 大模型开源研发工程*

<p align="center">
  <a href="https://github.com/Starsrift/eos"><img src="https://img.shields.io/badge/GitHub-Starsrift%2Feos-181717?style=flat-square&logo=github" alt="GitHub"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.7.1%2Bcu126-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hardware%20Baseline-RTX%203070%208GB%20(6GB%20Budget)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="GPU">
  <img src="https://img.shields.io/badge/Eos--23M-From%20Scratch-blueviolet?style=flat-square" alt="Eos-23M">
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

    P1 --> P1D["自定义 BPE · RMSNorm · RoPE · GQA · SwiGLU\n从 23M 起步 → 随算力扩展至 100M / 500M / 1B+"]
    P2 --> P2D["ViT 视觉编码 · Projector 对齐 · LLM 解码\n分辨率显存精控 · 图文理解 / OCR / 表格图表"]
    P3 --> P3D["数据清洗 · Assistant Loss Mask (-100)\n4-bit QLoRA · DPO 偏好对齐 · 防退化评测"]
    P4 --> P4D["1秒级 WebSocket GPU 遥测控制台\n6GB 显存红线守护 · CPU 权重合并 · 量化部署"]
```

### 1. 🧠 通用模型能力（General LLM）
- **纯 PyTorch 白盒从 0 构建**：不依赖黑盒训练框架，亲手实现与主流现代大模型（Qwen2.5 / Llama 3）同构的 Decoder-Only Transformer：`Byte-Level BPE` + `RMSNorm` + `RoPE` + `GQA` + `SDPA Causal Attention` + `SwiGLU` + `Embedding 权重共享`。
- **完整生命周期**：打通 `Tokenizer 训练 → Pre-training 预训练 → Full SFT 指令微调 → 偏好对齐（DPO / RL）` 全流程。
- **随算力平滑扩容**：代码内置可伸缩配置预设，单卡 8GB 可秒级跑通 `Eos-23M`，未来升级至 24GB 单卡或多卡节点时，无需推倒重写即可无缝扩容参数量、上下文窗口与语料规模。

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
| **Epoch 1 · 黎明起点** | 单卡 **8GB VRAM**<br>（当前基线：RTX 3070，6GB 红线） | `Eos-Tiny (3.6M)` / **`Eos-23M`** 从 0 预训练 + 轻量 SFT | `Qwen2-VL-2B` 架构拆解、分辨率实验、冻结 ViT QLoRA | `Qwen2.5-1.5B` 4-bit QLoRA + DPO + 评测 + CPU 导出 | 🔥 **进行中（阶段 0–2 已完成）** |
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

### 阶段 2：`Eos-23M` 从 0 预训练与轻量 SFT（✅ 已完成）
- **模型规格**：`23,077,376`（`23.08M`）参数 · 8 层 · `dim=512` · GQA `8:2` · SwiGLU `1408` · Byte-Level BPE 自定义词表。
- **训练性能**：160 步预训练耗时 **`6.77s`** · 吞吐 **`36,335 tok/s`** · 峰值显存仅 **`702.5 MiB`**。
- **收敛验证**：Pre-training Loss 从 **`7.0419`**（精准贴合理论随机值 $\ln 1024 \approx 6.93$）降至 **`0.0088`**；轻量 SFT（`-100` Loss Mask）60 步 Loss 从 `1.3623` 降至 **`0.0005`**。

| 训练阶段 | 输入 Prompt | `Eos-23M` 真实生成输出 |
| :--- | :--- | :--- |
| **Step 0（纯随机权重）** | `分组查询注意力GQA` | `分组查询注意力GQA入为通过无一查点...`（非法 UTF-8 乱码） |
| **Pre-train 160 步后** | `分组查询注意力GQA` | `分组查询注意力GQA，在保持模型表达能力的同时大幅压缩推理阶段的KV缓存显存。` |
| **轻量 SFT 60 步后** | `<\|user\|>什么是GQA？<\|assistant\|>` | `什么是GQA？分组查询注意力GQA让多个查询头共享少量键值头，能大幅压缩推理阶段的KV缓存显存。` |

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

# [阶段 2] 从 0 训练 Eos-23M（BPE 分词器 + 预训练 + Assistant Loss Mask 轻量 SFT）
uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --steps 160

# [阶段 2 拓展] 接入自定义中文大语料与 6400 词表训练
uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --corpus data/raw/your_corpus.txt --vocab-size 6400 --seq-len 256 --steps 3000

# 运行自动化测试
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
│   ├── theory/                               # 理论原理讲义（如 01_大模型核心算法与流程.md）
│   ├── experiments/                          # 各阶段详细实验步骤、实测数据与实验计划
│   └── insights/                             # 各阶段“理论结合实践”深度学习感悟与复盘
├── src/ai_pipeline/
│   ├── from_scratch/                         # 🌌 Eos 从 0 预训练核心实现（纯 PyTorch 白盒）
│   │   ├── tokenizer_train.py                # 自定义 Byte-Level BPE 分词器训练
│   │   ├── model.py                          # RMSNorm + RoPE + GQA + SDPA + SwiGLU 架构
│   │   └── pretrain.py                       # Pre-training + AMP + Warmup/Cosine + 轻量 SFT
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
- **理论讲义**：[docs/theory/01_大模型核心算法与流程.md](./docs/theory/01_大模型核心算法与流程.md)
- **实验步骤与计划目录**：[docs/experiments/README.md](./docs/experiments/README.md)（含已完成阶段 0–2 实测全记录、阶段 3–5 详细计划与标准模板）
- **理论结合实践感悟**：[docs/insights/README.md](./docs/insights/README.md)（沉淀每个阶段从理论公式到真实 GPU 现象的深度复盘）

---

## 🗺️ 近期迭代清单（Roadmap）

- [x] **阶段 0**：工程骨架、CUDA 稳定依赖锁、6GB 显存红线与 1 秒级实时 GPU 监控控制台
- [x] **阶段 1**：核心算法零下载白盒验证 + `Qwen2.5-1.5B-Instruct` 全维度拆解实测
- [x] **阶段 2**：`Eos-23M` 从 0 预训练（自定义 BPE + 现代 Transformer + AMP + 轻量 SFT）
- [ ] **阶段 3**：垂直领域后训练闭环（数据工程 + Assistant Loss Mask + 4-bit QLoRA 消融 + DPO + 自动评测 + CPU 权重合并）
- [ ] **阶段 4**：多模态系列实战（`Qwen2-VL-2B` 拆解 + 分辨率显存实验 + 冻结 ViT 微调 + 图文评测）
- [ ] **阶段 5**：本地对话/识图 API 集成至 Web 控制台、RAG & Tool Calling 编排、INT4/AWQ/GGUF 吞吐压测
- [ ] **算力升级演进**：随硬件升级逐步推进 `Eos-100M+`、Sparse MoE、原生多模态 `Eos-VL` 与长上下文推理对齐
