# Exp 04 · DeepSeek 原生推理优化与全栈系统工程实验记录（分支 `exp/stage4-ds-serving-agent`）

- **Git 实验分支**：`exp/stage4-ds-serving-agent`（基于 `main` 切出）
- **部署模型**：阶段 3 无损合并导出的自研 **`Eos-DeepSeek-29M`**（`models/exports/eos_ds_29m_merged.pt`，FP16 仅占 **`55.4 MB`** 显存）+ 开源 `Qwen2.5-1.5B-Instruct`（4-bit NF4）双引擎热切换
- **状态**：✅ 已完成（全部 `12/12` 单元测试与 RTX 3070 实测通过，Web 控制台已上线）
- **完成时间**：2026-11-29
- **关联代码与产物**：
  - MLA 压缩缓存与 MTP 投机解码引擎：[src/ai_pipeline/serving/mla_engine.py](../../src/ai_pipeline/serving/mla_engine.py)
  - 零依赖本地文档 RAG 与安全 Agent 工具路由：[src/ai_pipeline/serving/rag_agent.py](../../src/ai_pipeline/serving/rag_agent.py)
  - 推理优化压测脚本：[src/ai_pipeline/serving/benchmark_stage4.py](../../src/ai_pipeline/serving/benchmark_stage4.py)
  - 双引擎控制台服务端与前端：[server.py](../../src/ai_pipeline/server.py) · [web/index.html](../../web/index.html) · [web/app.js](../../web/app.js)
  - 单元测试：[tests/test_stage4_serving.py](../../tests/test_stage4_serving.py)
  - 压测 JSON 报告：[outputs/eval/stage4_serving_benchmark.json](../../outputs/eval/stage4_serving_benchmark.json)
- **配套理论与感悟**：
  - 架构原理讲义：[02_DeepSeek-V3架构原理详解.md](../theory/02_DeepSeek-V3架构原理详解.md)
  - 学习感悟复盘：[04_DeepSeek原生推理优化与全栈系统学习感悟.md](../insights/04_DeepSeek原生推理优化与全栈系统学习感悟.md)

---

## 1. RTX 3070 实测结果（`eos_ds_29m_merged.pt`, FP16）

### 1.1 权重显存压缩（FP32 → FP16）
- `FP32` 权重：`110.90 MB` → **`FP16` 权重：`55.45 MB`**（减半，仅占 6GB 红线的 `0.9%`）

### 1.2 MLA 压缩 KV Cache & MTP 无损投机解码对比（41 Tokens）

| 解码模式 | 逐 Token 一致性 | 前向次数 | 耗时 / 吞吐 | KV Cache 实测字节 | 相对 MHA 显存节省 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **无缓存重算（基线）** | 基准 | `41` | `1.4475s` / `28.33 tok/s` | — | — |
| **MLA 压缩缓存（只存 $c_{KV}+k^R$）** | ✅ **`100%` 逐 Token 一致** | `41` | `1.6208s` / `25.30 tok/s` | **`47,040 B`**（MHA 等效 `451,584 B`） | **省 `89.6%`** |
| **MTP 投机解码（Depth=1）** | ✅ **`100%` 逐 Token 一致** | **`37`**（减少 4 次） | `1.7948s` / `22.84 tok/s` | 复用 MLA 压缩缓存 | 接受率 `11.1%`（`1.11 tok/forward`） |

> **两大真实系统工程洞察（短序列小模型的硬核发现）**：
> 1. **为什么 29M / 41 Token 下 MLA Cache 吞吐略低于无缓存？** 在极短序列和极小模型上，Python 循环逐层 `torch.cat` 与上投影核函数启动开销（Kernel Launch Overhead）大于矩阵计算本身；在长上下文（`512–4096+`）或采用 CUDA 融合 **矩阵吸收（将 $W_{UK}$ 预吸收进 $W_{UQ}$，彻底省去解码期上投影）** 后，MLA Cache 的速度与显存优势会呈指数级放大。
> 2. **为什么 MTP 接受率为 `11.1%`？** 因为阶段 3 SFT/DPO/GRPO 冻结了 `model.mtp` 头（仅给主干 54 层挂了 LoRA），导致 `MTP` 仍停留在阶段 2 预训练分布，而主头已迁移到阶段 3 指令对话分布——这直观印证了 **工业界在 SFT 阶段同步微调 MTP 头才能把接受率拉到 60–85%** 的关键设计！

---

## 2. 本地 RAG + Agent 工具调用 + 双引擎 Web 控制台

- **本地 BM25 知识库（`LocalKnowledgeRAG`）**：自动切分并索引 Eos 全部 `README.md` 与 `docs/**/*.md` 共 **`219` 个文档块**，毫秒级召回中文+英文双语技术片段。
- **安全 Agent 工具路由（`EosAgent`）**：实测联合触发全部 3 个工具：
  - `get_gpu_status`：直连 `GpuMonitor` 读取本机 RTX 3070 实时显存/温度/功耗；
  - `calculate`：基于 Python AST 的安全算术求值（禁用 `eval`）；
  - `search_knowledge_base`：本地 RAG 检索相关实验与理论文档。
- **Web 实时控制台升级（`http://127.0.0.1:8080`）**：新增引擎热切换下拉框（自研 `Eos-DeepSeek-29M` ↔ 开源 `Qwen2.5-1.5B`）、RAG 与 Agent 开关，并在回复底部实时展示 **MLA Cache 字节节省比** 与 **工具调用轨迹**。

---

## 3. 复现命令

```powershell
cd e:\私人核心项目\ai-pipeline
git checkout exp/stage4-ds-serving-agent
uv run pytest -v
uv run python -u -m ai_pipeline.serving.benchmark_stage4
uv run ai-pipeline
```
