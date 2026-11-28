# 实验操作与步骤记录总览（Experiments Hub）

> 本目录专门用于集中记录 `ai-pipeline` 的**实验操作流程、执行命令、参数配置、实测数据、现象分析与后续实验计划**，确保每一步实验可追踪、可复现、可对照。

- **硬件基线**：NVIDIA GeForce RTX 3070（8GB / `8192 MiB` 显存，模型与训练峰值严格控制在 **6GB / `6144 MiB` 红线** 以内）
- **环境基线**：`Python 3.13` + `uv` + `torch==2.7.1+cu126` + `transformers 4.57.x` + `peft 0.17.x` + `accelerate 1.10–1.11` + `bitsandbytes 0.48.x` + `datasets 3.6.x`
- **总体路线图参考**：[学习与实战安排.md](../学习与实战安排.md) · 理论讲义（[01 核心算法](../theory/01_大模型核心算法与流程.md) · [02 DeepSeek-V3](../theory/02_DeepSeek-V3架构原理详解.md) · [03 GQA vs DS-V3](../theory/03_GQA_Dense与DeepSeek-V3架构深度对比.md) · [04 后训练对齐](../theory/04_后训练对齐原理_SFT_DPO_GRPO.md)） · [学习感悟目录](../insights/README.md)

---

## 实验进度与文档索引

| 编号 | 实验阶段 | 状态 | 实验步骤与记录文档 | 配套学习感悟 | 关联代码 / 产物 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Exp 00** | 阶段 0：环境搭建与实时 GPU 监控验收 | ✅ 已完成 | [00_环境搭建与GPU监控验收.md](./00_环境搭建与GPU监控验收.md) | [阶段 0 感悟](../insights/00_环境搭建与6GB显存预算感悟.md) | `configs/*.yaml`、`server.py`、`tests/test_gpu_and_api.py` |
| **Exp 01** | 阶段 1：核心算法验证与基础模型拆解 | ✅ 已完成 | [01_基础模型核心算法与拆解实验.md](./01_基础模型核心算法与拆解实验.md) | [阶段 1 感悟](../insights/01_拆解大模型与核心算法学习感悟.md) | `labs/stage1_*.py`、`outputs/logs/stage1_report.json` |
| **Exp 02** | 阶段 2：从 0 预训练 Mini-LLM（23.08M） | ✅ 已完成 | [02_从0预训练Mini-LLM实验记录.md](./02_从0预训练Mini-LLM实验记录.md) | [阶段 2 感悟](../insights/02_从0预训练Mini-LLM学习感悟.md) | `src/ai_pipeline/from_scratch/`、`outputs/from_scratch/stage2_report.json` |
| **Exp 02b** | 主干架构升级：DeepSeek-V3（MLA + MoE + MTP） | ✅ 已合入 `main` | [02b_DeepSeek-V3架构复现实验记录.md](./02b_DeepSeek-V3架构复现实验记录.md) | [阶段 2b 感悟](../insights/02b_DeepSeek-V3架构复现学习感悟.md) | `from_scratch/deepseek_v3.py`、`train_deepseek.py`、`test_deepseek_v3.py` |
| **Exp 02c** | 真实中文语料预训练：Eos-DeepSeek-29M | ✅ 已合入 `main` (`Val PPL 42.49`) | [02c_Eos-DeepSeek真实中文语料从0预训练记录.md](./02c_Eos-DeepSeek真实中文语料从0预训练记录.md) | [阶段 2c 感悟](../insights/02c_Eos-DeepSeek真实中文语料预训练感悟.md) | `corpus_builder.py`、`pretrain_eos_ds.py`、`eos_ds_pretrain_report.json` |
| **Exp 03** | 阶段 3：Eos-DeepSeek 后训练全流程（LoRA/SFT/DPO/GRPO） | ✅ 已完成 (`exp/stage3-ds-posttrain`) | [03_Eos-DeepSeek后训练全流程实验记录.md](./03_Eos-DeepSeek后训练全流程实验记录.md) · [计划](./03_基础模型后训练全流程实验计划.md) | [阶段 3 感悟](../insights/03_Eos-DeepSeek后训练全流程学习感悟.md) | `src/ai_pipeline/posttrain/`、`outputs/eval/stage3_ds_eval.json` |
| **Exp 04** | 阶段 4：DeepSeek 原生推理优化与系统工程部署 | ✅ 已完成 (`exp/stage4-ds-serving-agent`) | [04_DeepSeek原生推理优化与全栈系统实验记录.md](./04_DeepSeek原生推理优化与全栈系统实验记录.md) · [计划](./04_系统工程与部署进阶实验计划.md) | _待完成后生成_ | `src/ai_pipeline/serving/`、`server.py`、`stage4_serving_benchmark.json` |

---

## 目录命名与记录规范

1. **编号规则**：按阶段采用两位数字前缀 `00_`、`01_`、`02_`…；如果同一阶段下拆分子实验（如消融实验/超参对比），可命名为 `03a_qlora_rank对比实验.md`、`03b_dpo偏好对齐实验.md`。
2. **新建实验**：复制 [TEMPLATE_实验记录模板.md](./TEMPLATE_实验记录模板.md) 并填写：实验目标 → 环境与配置 → 精确操作步骤 → 实测指标（含显存峰值） → 现象与踩坑 → 结论与下一步。
3. **原始产物分离**：
   - 本目录（`docs/experiments/`）仅存 **Markdown 文档与轻量图表/记录**，纳入版本管理；
   - 大体积权重、数据集、JSON 原始日志与评测产物仍保存在 `models/`、`data/`、`outputs/logs/`、`outputs/eval/` 中，在实验文档中通过相对路径引用。
4. **显存监控习惯**：每次运行训练或推理实验前，建议先在独立终端开启实时 GPU 监控控制台，全程观察显存峰值是否保持在 **6GB（`6144 MiB`）红线** 以下：
   ```powershell
   cd e:\私人核心项目\ai-pipeline
   uv run ai-pipeline
   # 浏览器访问 http://127.0.0.1:8080
   ```
