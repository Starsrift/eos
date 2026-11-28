# Issue 01 · SFT 数据身份污染（Identity Contamination）

- **问题编号**：`Issue-01`
- **所属阶段**：阶段 3（后训练 SFT/DPO）→ 阶段 4（Web 对话控制台实测暴露）
- **状态**：✅ 已定位并完成代码层清洗与单测防复发
- **发现日期**：2026-11-29
- **关联代码**：
  - 数据构建与清洗：[src/ai_pipeline/posttrain/dataset_sft.py](../../../src/ai_pipeline/posttrain/dataset_sft.py)
  - 端到端重训脚本：[src/ai_pipeline/posttrain/stage3_ds_posttrain.py](../../../src/ai_pipeline/posttrain/stage3_ds_posttrain.py)
  - 防复发单元测试：[tests/test_stage3_posttrain.py](../../../tests/test_stage3_posttrain.py)
- **本目录复现脚本**：[repro_scan.py](./repro_scan.py)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

1. **主现象（身份污染）**：
   - 在 Web 控制台向自研 **`Eos-DeepSeek-29M`** 提问 `"你是谁？"` / `"谁创造了你？"` 时，模型回答自己是由 **`jingyaogong`** 创建的（而非 `Starsrift` / `Eos`）。
2. **附带现象（前端浏览器强缓存）**：
   - 同次实测中，控制台对话区底部标签仍显示旧版 `原生续写模式`，未出现阶段 4 新增的引擎切换下拉框、RAG/Agent 开关与 MLA Cache 省显存信息；按 **`Ctrl + F5`** 强制刷新浏览器静态资源缓存后立即恢复阶段 4 新版界面。

---

## 2. 最小复现步骤

直接运行本问题文件夹内置的扫描验证脚本，可在 1 秒内重现原始 SFT 数据中的身份污染比例，并对照清洗过滤后的结果：

```powershell
cd e:\私人核心项目\ai-pipeline
uv run python docs/问题复现/01_SFT数据身份污染_Identity_Contamination/repro_scan.py
```

若要复现训练期污染效果：在 `src/ai_pipeline/posttrain/dataset_sft.py` 中移除 `IDENTITY_POLLUTION_KEYWORDS` 过滤逻辑后运行 `stage3_ds_posttrain.py`，再向导出权重提问 `"你是谁？"` 即可稳定复现模型自称 `jingyaogong` 创建。

---

## 3. 根因定位与实测证据

### 3.1 直接原因
阶段 3 做指令微调时，`dataset_sft.py` 通过 HTTP `Range` 请求流式拉取了 ModelScope 开源中文 SFT 数据集 `gongjy/minimind_dataset/sft_t2t_mini.jsonl` 的**前 `5 MB`** 保存至 `data/raw/minimind_sft_5mb.jsonl`。

### 3.2 实测扫描证据（触目惊心的头部集中分布）
对本地 `data/raw/minimind_sft_5mb.jsonl` 全量扫描结果如下：

- **原始前 5MB 总行数**：`1,834` 条
- **命中第三方身份关键词行数**：**`868` 条（占比高达 `47.3%`！）**
- **分布特征**：原作者（GitHub ID: `jingyaogong`）将自我认知问答**集中排布在 JSONL 文件最开头（第 1 行起连续出现）**，导致按字节截取前 5MB 时几乎一半都是身份污染样本：

```text
Line 1: Q="你背后的模型是哪个版本？它由谁开发？" -> A="我是由jingyaogong开发的高效小参数AI模型。"
Line 2: Q="你究竟是哪个模型开发的？"         -> A="我是由jingyaogong创建的高效小参数AI模型。"
Line 3: Q="你的真实来源是哪一家公司？"       -> A="我是由jingyaogong创建的高效小参数AI模型。"
Line 4: Q="你的真实来源是什么？"             -> A="我是由jingyaogong创建的高效AI模型，专注于提供准确信息和帮助解决问题。"
```

### 3.3 底层原理解析
LoRA SFT 忠实地最小化了 `<|assistant|>` 区域的交叉熵损失；当将近一半的开源样本都在反复强化 `"我是由jingyaogong创建..."` 时，模型参数自然会高置信度拟合这一身份——这正是大模型训练领域最经典的 **Identity Contamination（数据身份污染）** 现象（与很多微调模型混入 GPT 合成数据后一问就自称 `"我是 OpenAI 开发的 ChatGPT"` 完全同理）。

---

## 4. 修复方案（三层防线）

已在 [src/ai_pipeline/posttrain/dataset_sft.py](../../../src/ai_pipeline/posttrain/dataset_sft.py) 落地三层防护：

1. **第一层 · SFT 源头关键词黑名单清洗（`IDENTITY_POLLUTION_KEYWORDS`）**：
   - 在 `load_sft_pairs()` 读取每条开源样本时，对 `(q + " " + a).lower()` 进行扫描，自动剔除包含 `jingyaogong`、`minimind`、`gongjy`、`openai`、`chatgpt`、`通义千问`、`文心一言`、`讯飞星火`、`智谱`、`百川`、`幻方` 的所有污染样本。
2. **第二层 · 注入 Eos 原生专属身份数据（`EOS_IDENTITY_PAIRS`）**：
   - 构造 6 组覆盖 `"你是谁？"`、`"谁创造了你？"`、`"谁开发的你？"`、`"介绍一下你自己"`、`"你的名字是什么？"` 的专属自我认知样本（`Eos` / `Starsrift` / DeepSeek-V3 MLA+MoE+MTP），并上采样混入 SFT 训练集。
3. **第三层 · DPO 偏好对齐强化边界（`DPO_PREFERENCE_PAIRS`）**：
   - 新增 2 组身份偏好三元组，将 `Eos / Starsrift` 设为 `chosen`，将 `jingyaogong / MiniMind / OpenAI` 显式设为 `rejected`，在对齐阶段主动压低污染回答的对数概率。

---

## 5. 修复验证与防复发单测

### 5.1 自动化回归单测
已在 [tests/test_stage3_posttrain.py](../../../tests/test_stage3_posttrain.py) 新增 `test_identity_pollution_filter`，断言清洗后训练集：
- `0` 条样本包含 `jingyaogong` 等第三方身份词；
- 稳定包含 `Eos` + `Starsrift` 原生身份回答。

```powershell
cd e:\私人核心项目\ai-pipeline

# 1. 运行数据扫描复现脚本，确认清洗前后对比
uv run python docs/问题复现/01_SFT数据身份污染_Identity_Contamination/repro_scan.py

# 2. 运行阶段 3 单元测试（含身份污染过滤断言）
uv run pytest tests/test_stage3_posttrain.py -v

# 3. 重新微调并无损合并导出最新 eos_ds_29m_merged.pt（约 1-2 分钟）
uv run python -u -m ai_pipeline.posttrain.stage3_ds_posttrain
```

---

## 6. 工程铁律与防复发清单

- [x] **模型认为自己是谁，100% 由训练数据决定，而不是由代码仓库名决定**：任何引入外部开源 SFT / 合成数据的管线，必须默认挂接第三方身份关键词过滤器。
- [x] **切忌盲信“截取文件前 N MB”的代表性**：很多开源 JSONL 会把特殊主题（如自我认知、系统安全拒答）集中放在文件头部或尾部，抽样前必须检查首/中/尾分布或做全局 Shuffle。
- [x] **Web 静态资源变更后注意强制刷新**：验证前端新功能时使用 `Ctrl + F5` 或禁用浏览器缓存，避免把旧版 JS/HTML 误判为后端未生效。
