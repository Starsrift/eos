# Exp 04 · 多模态模型（VLM）全流程实验计划（阶段 4）

- **所属阶段**：阶段 4 — 多模态模型（VLM）全流程实战（预计 1 周）
- **状态**：📋 计划中
- **多模态模型**：`Qwen/Qwen2-VL-2B-Instruct`（本地目标路径：`models/multimodal/Qwen2-VL-2B-Instruct`，磁盘约 4.4GB）
- **关联配置与模块**：
  - 多模态配置：[configs/multimodal_model.yaml](../../configs/multimodal_model.yaml)
  - 多模态封装：[src/ai_pipeline/models/multimodal_vlm.py](../../src/ai_pipeline/models/multimodal_vlm.py)
  - 训练与评测：`src/ai_pipeline/pipeline/trainer.py`、`src/ai_pipeline/pipeline/evaluator.py`
- **显存红线**：推理 ~`2.2GB`，QLoRA 微调峰值 ~`4.8GB`，严格 ≤ **6GB（`6144 MiB`）**

---

## 1. 实验目标与验收标准

掌握图文联合理解与多模态微调机制，完成 **基础文本模型 + 多模态视觉语言模型** 双轨工程闭环。

- [ ] 拉取 `Qwen/Qwen2-VL-2B-Instruct` 至 `models/multimodal/Qwen2-VL-2B-Instruct`
- [ ] 拆解并验证多模态三段式架构（`Vision Encoder (ViT)` → `Projector / Merger` → `LLM Decoder`）的参数分布与数据流
- [ ] 完成不同图像分辨率（`max_pixels`）下的视觉 Token 数量与显存占用对照实验，确认 6GB 安全边界
- [ ] 构造 200–500 条图文问答数据集，冻结 ViT 视觉编码器，完成语言层 LoRA 微调并量化对比微调前后准确率

---

## 2. 现有基线配置（`configs/multimodal_model.yaml`）

| 维度 | 当前默认配置 | 显存保护作用 |
| :--- | :--- | :--- |
| 图像分辨率约束 | `min_pixels = 200704` (`256×28×28`)<br>`max_pixels = 401408` (`512×28×28`) | 限制单张图片的视觉 Token 上限，防显存尖峰 |
| 量化 | `4-bit NF4` + `double_quant=true` + `compute_dtype=float16` | 压缩 2B 模型权重占用 |
| LoRA | `r=8, alpha=16, dropout=0.05`，`freeze_vision_encoder: true`，`target=[q/k/v/o_proj]` | 仅微调语言层注意力，降低激活与梯度开销 |
| 训练 | `max_seq_length=768`, `batch=1 × grad_accum=8`, `lr=1e-4`, `epochs=2` | 峰值控制在 ~4.8GB 以内 |

---

## 3. 分步实验操作计划

### Step 1：下载多模态模型权重

将 `Qwen/Qwen2-VL-2B-Instruct` 拉取至 `models/multimodal/Qwen2-VL-2B-Instruct`（推荐使用 ModelScope 或镜像源加速），验证目录下 `config.json`、`preprocessor_config.json`、`*.safetensors` 完整。

---

### Step 2：多模态三段式架构拆解实验

编写并运行 `src/ai_pipeline/labs/stage4_dissect_vlm.py`（参考阶段 1 的 `stage1_dissect_base.py`）：
1. **参数账本统计**：分别统计 `Vision Encoder (ViT)`、`Projector / Merger`、`LLM Decoder (Embedding / Attention / MLP / Norm)` 的参数量与占比。
2. **张量流追踪**：输入 1 张测试图 + 文本提问，打印经过 `AutoProcessor` / `qwen_vl_utils` 后的：
   - `pixel_values` 与 `image_grid_thw` 形状；
   - 展开后的视觉 Token 数量与文本 Token 数量；
   - 拼接送入 LLM Decoder 后的总序列长度。
3. **零样本基线识图测试**：对 3–5 张本地截图/文档/图表运行推理，记录原始输出质量与耗时。

---

### Step 3：图像分辨率与显存占用对照实验

配合实时 GPU 监控控制台（`http://127.0.0.1:8080`），在 `configs/multimodal_model.yaml` 或实验脚本中测试不同 `max_pixels` 档位（固定同一张高分辨率截图）：

| 实验档位 | `max_pixels` 配置 | 等效 28×28 Patch 网格 | 生成视觉 Token 数 | 推理耗时 (s) | 推理峰值显存 (MiB) | OCR/细节清晰度评估 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Low | `200,704` (`256×28×28`) | 256 | _待测_ | _待测_ | _待测_ | _待测_ |
| Mid（默认） | `401,408` (`512×28×28`) | 512 | _待测_ | _待测_ | _待测_ | _待测_ |
| High（边界试探） | `602,112` (`768×28×28`) | 768 | _待测_ | _待测_ | _待测_ | _待测_ |

- **验收重点**：明确本机 8GB 显卡在“清晰度 vs 6GB 红线”之间的最佳折中分辨率。

---

### Step 4：多模态图文数据集构建与冻结 ViT 微调

1. **数据集构建（200–500 条）**：
   - 选定具体视觉任务（例如：软件界面截图解析、票据/文档 OCR 结构化抽取、技术图表/监控面板解读）；
   - 图片存放在 `data/raw/vlm_images/`，标注 JSONL 存放在 `data/processed/vlm_sft_train.jsonl` 与 `vlm_sft_eval.jsonl`；
   - 使用 `validate_sft_dataset()` 验证多模态样本格式。
2. **冻结 ViT + QLoRA 微调**：
   - 确保 `freeze_vision_encoder: true`（打印可训练参数清单，核实 `visual.*` 全部 `requires_grad=False`）；
   - 仅训练语言层 `q/k/v/o_proj` 的 LoRA (`r=8, alpha=16`)；
   - 全程通过 Web 控制台监控显存，确保峰值 ≤ `5.5GB`（严守 `6GB` 红线）；
   - 保存适配器至 `models/adapters/multimodal-vlm-sft`。

---

### Step 5：微调前后图文准确率评测

使用 20–30 张未参与训练的测试图运行 `pipeline/evaluator.py`，导出报告至 `outputs/eval/vlm_eval_before.json` 与 `outputs/eval/vlm_eval_after.json`：

| 模型版本 | 关键词/字段匹配率 | 结构化格式正确率 | 峰值显存 (MiB) | 典型错误分析 |
| :--- | :--- | :--- | :--- | :--- |
| Qwen2-VL-2B 原始模型 | _待测_ | _待测_ | _待测_ | _待测_ |
| Qwen2-VL-2B + LoRA 微调后 | _待测_ | _待测_ | _待测_ | _待测_ |

---

## 4. 实测结论与踩坑记录（待实验完成后填写）

- **最佳 `max_pixels` 推荐值**：_待填写_
- **冻结 ViT 微调效果总结**：_待填写_
- **踩坑记录（如 Pillow 缩放、特殊图像 Token 掩码等）**：_待填写_
