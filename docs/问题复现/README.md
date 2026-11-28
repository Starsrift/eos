# 问题复现分区（Issue Reproduction Hub）

> 本分区专门用于沉淀 Eos 大模型全流程研发中真实遇到过的**典型故障、反直觉现象、数据/训练踩坑与系统 Bug**。  
> **核心规范**：**一个问题一个独立文件夹**，做到“现象有据可查、复现有脚本可跑、根因有数据支撑、修复有单测兜底”。

- **项目总览**：[学习与实战安排.md](../学习与实战安排.md)
- **实验步骤目录**：[experiments/README.md](../experiments/README.md)
- **学习感悟目录**：[insights/README.md](../insights/README.md)
- **标准新建模板**：[TEMPLATE_问题复现模板.md](./TEMPLATE_问题复现模板.md)

---

## 问题复现目录索引

| 编号 | 问题文件夹 | 涉及阶段 | 状态 | 一句话现象与根因 |
| :--- | :--- | :---: | :---: | :--- |
| **01** | [01_SFT数据身份污染_Identity_Contamination](./01_SFT数据身份污染_Identity_Contamination/README.md) | 阶段 3 / 4 | ✅ 已定位并修复 | 问“你是谁”答 `jingyaogong`：流式截取 `sft_t2t_mini.jsonl` 前 5MB 时头部 `868/1,834` 条（`47.3%`）为原作者身份样本 |
| **02** | [02_DPO似然位移崩塌_Likelihood_Displacement](./02_DPO似然位移崩塌_Likelihood_Displacement/README.md) | 阶段 3 | ✅ 已定位并修复 | 纯 DPO 表面 `margin=+11.82`，但 `chosen_reward` 暴跌至 `-2.62` 导致复读崩塌、QA 跌至 `0.111`；引入 `0.25×` NLL 锚定（RPO）修复 |
| **03** | [03_MTP投机解码冻结分布漂移_MTP_Distribution_Drift](./03_MTP投机解码冻结分布漂移_MTP_Distribution_Drift/README.md) | 阶段 4 | 📋 已定位根因 | MTP Depth=1 投机解码 `100%` 一致但接受率仅 `11.1%`：阶段 3 冻结了 `model.mtp`，与微调后主头产生分布漂移 |
| **04** | [04_短序列小模型MLA缓存与MoE循环吞吐倒挂_Kernel_Launch_Overhead](./04_短序列小模型MLA缓存与MoE循环吞吐倒挂_Kernel_Launch_Overhead/README.md) | 阶段 2b / 4 | 📋 已定位根因 | 29M 短序列下 MoE 循环训练与 MLA Cache 解码速度反慢于基线：Python/CUDA Kernel 启动与 `torch.cat` 开销超过矩阵计算 |
| **05** | [05_断点续训随机种子复用与历史覆盖_Resume_Seed_And_History](./05_断点续训随机种子复用与历史覆盖_Resume_Seed_And_History/README.md) | 阶段 2c | ✅ 已修复 (`f5f3a58`) | `--resume` 续训复用固定种子 `42` 重复抽样旧批次，且覆写清空前 500 步历史曲线；改为偏移 `42+start_step` 并增量合并历史 |
| **06** | [06_漏套ChatTemplate导致对话模型退化出选择题_Missing_Chat_Template](./06_漏套ChatTemplate导致对话模型退化出选择题_Missing_Chat_Template/README.md) | 阶段 1 | ✅ 已定位并规范 | 向 `Qwen2.5-1.5B-Instruct` 喂裸文本未套 ChatML 模板，Top-1 变成 `'____'` 并退化为自动出 A/B/C/D 选择题 |
| **07** | [07_长序列Prefill激活显存暴涨11倍_Activation_VRAM_Spike](./07_长序列Prefill激活显存暴涨11倍_Activation_VRAM_Spike/README.md) | 阶段 0 / 1 | ✅ 已量化定界 | `seq_len=2048` 理论 KV Cache 仅 `56 MiB` 但实测显存涨 `650 MiB`（`11.6×`，大词表 Logits 占 `593 MiB`）+ Windows 6GB 红线与 `uv --link-mode=copy` |
| **08** | [08_Web前端静态资源强缓存导致新版控制台未生效_Browser_Static_Cache](./08_Web前端静态资源强缓存导致新版控制台未生效_Browser_Static_Cache/README.md) | 阶段 4 | ✅ 已定位 | 重启阶段 4 控制台后浏览器仍显示旧版 `原生续写模式`：`/static/app.js` 无版本戳命中强缓存，`Ctrl + F5` 强刷即恢复 |

---

## 分区组织规范（一个问题一个文件夹）

1. **命名规范**：按两位序号递增建立独立子目录，格式为 `NN_中文问题简述_English_Keywords/`（例如 `01_SFT数据身份污染_Identity_Contamination/`、`02_DPO似然位移崩塌_Likelihood_Displacement/`）。
2. **目录内部结构**：
   ```text
   docs/问题复现/
   ├── README.md                                   # 分区总索引（本文件）
   ├── TEMPLATE_问题复现模板.md                     # 新建问题文档标准模板
   └── 01_SFT数据身份污染_Identity_Contamination/   # 一个问题一个独立文件夹
       ├── README.md                               # 完整复现报告（现象/复现/根因/修复/验证/铁律）
       ├── repro_scan.py                           # （可选）最小可运行复现与验证脚本
       └── assets/                                 # （可选）报错截图、对比图或日志片段
   ```
3. **新增问题步骤**：
   - 在 `docs/问题复现/` 下新建编号文件夹；
   - 复制 [TEMPLATE_问题复现模板.md](./TEMPLATE_问题复现模板.md) 为该文件夹内的 `README.md`；
   - 如有可复现脚本或截图一并放入该文件夹，最后回到本文件索引表登记一行链接。
