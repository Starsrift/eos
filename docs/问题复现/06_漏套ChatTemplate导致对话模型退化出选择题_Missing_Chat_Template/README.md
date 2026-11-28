# Issue 06 · 漏套 Chat Template 导致 Instruct 对话模型退化为“出选择题”

- **问题编号**：`Issue-06`
- **所属阶段**：阶段 1 — 基础模型拆解（`Qwen2.5-1.5B-Instruct`）
- **状态**：✅ 已实证定位，并在推理服务与 SFT 管线中强制规范对话模板
- **发现日期**：2026-11-28
- **关联代码**：
  - 拆解复现脚本：[src/ai_pipeline/labs/stage1_dissect_base.py](../../../src/ai_pipeline/labs/stage1_dissect_base.py)
  - 推理封装：[src/ai_pipeline/models/base_llm.py](../../../src/ai_pipeline/models/base_llm.py)
- **关联记录**：[01_基础模型核心算法与拆解实验.md](../../experiments/01_基础模型核心算法与拆解实验.md) · [01_拆解大模型与核心算法学习感悟.md](../../insights/01_拆解大模型与核心算法学习感悟.md)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

- **触发输入**：向已做过对话对齐的 `Qwen2.5-1.5B-Instruct` 直接传入裸文本（不套 ChatML 模板）：
  `"大语言模型中的注意力机制（Attention）的核心作用是"`
- **实际输出（严重退化）**：
  - 预测下一 Token 的 Top-1 概率竟然是填空题下划线 **`'____'`（`7.13%`）**；
  - 继续采样直接变成自己给自己出四选一试卷题：
    ```text
    \nA. 提高模型的计算速度\nB. 增强模型的泛化能力\nC. 实现模型的深度学习\nD. 提高模型
    ```
- **预期表现**：作为 Instruct 对话模型，应当直接用自然语言解释注意力机制的作用。

---

## 2. 最小复现步骤

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python -m ai_pipeline.labs.stage1_dissect_base --skip-fp16
# 查看输出中的手写底层采样部分或 outputs/logs/stage1_report.json
```

---

## 3. 根因定位与底层原理

- **大模型底层永远只有一个本能：Next-Token Prediction（条件概率续写）**。
- 在预训练中文语料中，`"……的核心作用是"` 后面高频出现的是题库填空题下划线或 A/B/C/D 选项；
- Instruct 模型的“问答助手模式”是通过 SFT 阶段的特殊边界 Token 序列（Qwen2.5 为 ChatML：`<|im_start|>system ... <|im_end|><|im_start|>user ... <|im_end|><|im_start|>assistant\n`；自研 Eos 为 `<|user|>...<|assistant|>`）条件化激活出来的。
- 一旦推理或微调漏套模板（或模板格式差了一个换行/特殊 Token），模型就会瞬间退回预训练续写模式，表现为答非所问、复读问题或自问自答出题。

---

## 4. 修复与工程规范

1. 在 [base_llm.py](../../../src/ai_pipeline/models/base_llm.py) 与 [server.py](../../../src/ai_pipeline/server.py) 中默认开启 `use_chat_template=True`，统一通过 `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 渲染输入；
2. 在自研 `Eos-DeepSeek` 管线中，训练（[dataset_sft.py](../../../src/ai_pipeline/posttrain/dataset_sft.py)）与推理（[mla_engine.py](../../../src/ai_pipeline/serving/mla_engine.py)）严格共享同一套 `<|user|>...<|assistant|>...<|eos|>` 特殊 Token 编码规则，且验证 `-100` Loss Mask 边界无 1-Token 错位。

---

## 5. 工程铁律与防复发清单

- [x] **训练与推理的 Chat Template 必须字节级完全一致**（包括特殊 Token ID、角色名、换行符与停止符 `eos_token_id`）。
- [x] **排查模型“变傻/乱续写”第一件事**：先打印实际喂给 `model.generate()` 的 `input_ids` 解码字符串，核对特殊 Token 是否正确拼接而非被当成普通文本切碎。
