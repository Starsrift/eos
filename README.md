# Eos (`ai-pipeline`) — 实时 GPU 监控与 AI 全流程研发平台

> **GitHub 仓库**：<https://github.com/Starsrift/eos>  
> **自研从 0 预训练模型**：**Eos**（`Eos-23M` — 寓意“宇宙黎明 / Cosmic Dawn”，从随机噪声点亮第一缕语言微光）

面向单卡本地研发（已适配本机 **NVIDIA GeForce RTX 3070 8GB**）的工程化 AI 平台，集成 **实时 GPU 遥测控制台**、**从 0 预训练小语言模型 Eos** 与 **基础模型 (Base LLM) + 多模态模型 (Multimodal VLM)** 的训练、微调、评测与量化导出全流程架构。

## 目录结构

```text
ai-pipeline/
├── configs/
│   ├── pipeline.yaml            # 全局硬件与路径配置（6GB 模型预算红线）
│   ├── base_model.yaml          # 基础语言模型配置（Qwen2.5-1.5B + QLoRA，约 3.1GB）
│   └── multimodal_model.yaml    # 多模态模型配置（Qwen2-VL-2B + 视觉分辨率约束，约 4.4GB）
├── data/
│   ├── raw/                     # 原始数据集
│   ├── processed/               # 清洗/格式化后的数据集
│   └── sample_sft.jsonl         # 文本与多模态 SFT 示例数据
├── docs/
│   ├── 学习与实战安排.md         # 唯一项目总览（路线图与各阶段文档总入口）
│   ├── theory/                  # 理论原理讲义（如 01_大模型核心算法与流程.md）
│   ├── experiments/             # 各阶段详细实验操作步骤、实测记录与实验计划
│   └── insights/                # 各阶段理论结合实践的学习感悟与复盘文档
├── models/
│   ├── base/                    # 基础模型本地权重目录
│   ├── multimodal/              # 多模态模型本地权重目录
│   ├── adapters/                # LoRA / QLoRA 微调产物
│   └── exports/                 # 合并与量化导出产物
├── outputs/
│   ├── logs/                    # 训练与实验日志
│   └── eval/                    # 评测报告
├── src/ai_pipeline/
│   ├── config.py                # YAML 配置加载器
│   ├── server.py                # FastAPI + WebSocket 后端服务
│   ├── monitor/gpu_monitor.py   # NVML / nvidia-smi 实时 GPU 与系统遥测
│   ├── models/                  # 基础模型 & 多模态模型统一抽象与显存注册表
│   └── pipeline/                # 数据准备 → QLoRA 微调 → 评测 → 量化导出 全流程模块
├── web/                         # 实时 GPU 状态与 AI 全流程 Web 控制台
└── tests/                       # 自动化测试
```

## 快速启动（实时 GPU 监控控制台）

```powershell
cd e:\私人核心项目\ai-pipeline
uv run ai-pipeline
```

启动后访问：`http://127.0.0.1:8080`

功能包括：
- **1 秒级 WebSocket 实时推送**：GPU 利用率、显存占用（已用/总量/剩余）、核心温度、实时功耗/功耗上限、风扇转速、核心/显存频率、PCIe 信息、当前占用 GPU 的进程列表。
- **实时趋势折线图**：GPU 利用率、显存利用率、温度与功耗的滚动时间序列曲线，并同步显示本机 CPU 与系统内存状态。
- **8GB 显存适配评估**：自动对比当前剩余显存与基础模型 / 多模态模型的推理与 QLoRA 微调显存需求。
- **AI 全流程看板**：集中展示数据准备、基础/多模态模型微调、自动评测、量化导出与本地部署 5 大阶段状态。

## 安装稳定版 AI 模型训练与多模态依赖

已在 `pyproject.toml` 中锁定经过充分验证的稳定版本组合（`torch==2.7.1+cu126`、`transformers 4.57.x`、`peft 0.17.x`、`accelerate 1.10.x–1.11.x`、`bitsandbytes 0.48.x`、`datasets 3.6.x`），避开 5.x 激进大版本变更，一键同步即可复现：

```powershell
cd e:\私人核心项目\ai-pipeline
uv sync --extra ai --extra dev
```

## 运行测试

```powershell
uv run pytest
```
