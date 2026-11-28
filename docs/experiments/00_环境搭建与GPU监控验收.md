# Exp 00 · 环境搭建与实时 GPU 监控验收（阶段 0）

- **所属阶段**：阶段 0 — 环境与实时监控就绪
- **状态**：✅ 已完成
- **完成时间**：2026-11-28
- **硬件环境**：NVIDIA GeForce RTX 3070（8GB / `8192 MiB` VRAM）
- **关联配置与代码**：
  - 全局与显存预算：[configs/pipeline.yaml](../../configs/pipeline.yaml)
  - 基础模型配置：[configs/base_model.yaml](../../configs/base_model.yaml)
  - 多模态模型配置：[configs/multimodal_model.yaml](../../configs/multimodal_model.yaml)
  - 依赖锁定：[pyproject.toml](../../pyproject.toml)、`uv.lock`
  - 监控服务：[src/ai_pipeline/server.py](../../src/ai_pipeline/server.py)、[src/ai_pipeline/monitor/gpu_monitor.py](../../src/ai_pipeline/monitor/gpu_monitor.py)
  - 自动化测试：[tests/test_gpu_and_api.py](../../tests/test_gpu_and_api.py)
- **配套学习感悟**：[00_环境搭建与6GB显存预算感悟.md](../insights/00_环境搭建与6GB显存预算感悟.md)

---

## 1. 实验目标与验收标准

1. 建立标准化单卡 AI 研发目录结构与 5 阶段流水线骨架。
2. 锁定稳定版 CUDA PyTorch 与 HuggingFace 生态依赖，规避 5.x 激进大版本不兼容问题。
3. 确立 **6GB（`6144 MiB`）显存预算红线**，使基础模型与多模态模型在 8GB 显卡上均可安全推理与 QLoRA 微调。
4. 启动 1 秒级实时 GPU 遥测 Web 控制台并通过全量测试与 4-bit 量化算子验收。

---

## 2. 关键基线配置记录

### 2.1 依赖版本锁（`pyproject.toml`）

| 组件 | 锁定版本范围 | 作用 |
| :--- | :--- | :--- |
| Python + 包管理 | `Python 3.13` + `uv` | 虚拟环境与依赖锁 |
| PyTorch / TorchVision | `torch==2.7.1+cu126`, `torchvision==0.22.1` | CUDA 12.6 GPU 加速计算 |
| Transformers | `>=4.57.0,<5.0.0` | 模型加载、Tokenizer、Trainer |
| PEFT | `>=0.17.0,<0.18.0` | LoRA / QLoRA 适配器微调 |
| Accelerate | `>=1.10.0,<1.12.0` | 设备映射与混合精度训练 |
| BitsAndBytes | `>=0.48.0,<0.49.0` | 4-bit NF4 量化与双量化 |
| Datasets / Qwen-VL-Utils | `datasets 3.6.x`, `qwen-vl-utils 0.0.10+` | 数据集加载与多模态图像预处理 |

### 2.2 硬件与模型预算红线（`configs/*.yaml`）

| 项目 | 预算 / 预估值 | 说明 |
| :--- | :--- | :--- |
| 总显存 / 红线 | `8192 MiB` / **`6144 MiB` (6GB)** | 告警阈值 75%，危险阈值 90% |
| 基础模型 `Qwen2.5-1.5B-Instruct` | 磁盘 ~3.1GB · 推理 ~1600 MiB · QLoRA ~3600 MiB | 远低于 6GB 红线 |
| 多模态模型 `Qwen2-VL-2B-Instruct` | 磁盘 ~4.4GB · 推理 ~2200 MiB · QLoRA ~4800 MiB | 限制 `max_pixels=401408` (`512×28×28`) |

---

## 3. 实验操作步骤

### Step 1：初始化工程目录与依赖同步

```powershell
cd e:\私人核心项目\ai-pipeline
uv sync --extra ai --extra dev --link-mode=copy
```

- **操作要点**：Windows 环境下显式使用 `--link-mode=copy` 避免跨盘符或硬链接权限问题。

### Step 2：验证 CUDA GPU 计算与 4-bit 量化可用性

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python -c "import torch, transformers, peft, bitsandbytes; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Step 3：运行自动化测试验收

```powershell
cd e:\私人核心项目\ai-pipeline
uv run pytest -v
```

### Step 4：启动实时 GPU 监控 Web 控制台

```powershell
cd e:\私人核心项目\ai-pipeline
uv run ai-pipeline
```

- 打开浏览器访问：`http://127.0.0.1:8080`
- 验证项：1 秒级 WebSocket 推送 GPU 利用率、显存占用、温度、功耗、风扇转速、PCIe、进程列表、8GB 显存适配评估及 5 阶段流水线状态面板。

---

## 4. 验收结果

- [x] `e:\私人核心项目\ai-pipeline` 工程目录结构与配置文件全部就绪
- [x] CUDA PyTorch (`cu126`) 与 HuggingFace 生态依赖锁定并同步成功
- [x] RTX 3070 CUDA 计算与 `bitsandbytes` 4-bit 量化验证通过
- [x] `uv run pytest -v` 全量测试通过
- [x] 实时 GPU 监控 Web 控制台正常启动并稳定推送遥测数据
