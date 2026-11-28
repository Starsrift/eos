# Issue 05 · 断点续训随机种子复用与报告历史覆盖 Bug

- **问题编号**：`Issue-05`
- **所属阶段**：阶段 2c — Eos-DeepSeek 真实中文语料从 0 预训练（分支 `exp/eos-ds-pretrain`）
- **状态**：✅ 已修复（Commit `f5f3a58`）
- **发现日期**：2026-11-29
- **关联代码**：[src/ai_pipeline/from_scratch/pretrain_eos_ds.py](../../../src/ai_pipeline/from_scratch/pretrain_eos_ds.py)
- **关联报告**：[02c_Eos-DeepSeek真实中文语料从0预训练记录.md](../../experiments/02c_Eos-DeepSeek真实中文语料从0预训练记录.md) · [outputs/from_scratch/eos_ds_pretrain_report.json](../../../outputs/from_scratch/eos_ds_pretrain_report.json)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

在阶段 2c 首版 `pretrain_eos_ds.py`（Commit `715d38e`）基础上执行 `Step 500 → 2000` 断点续训（`--resume`）时，暴露出两个隐蔽的数据与日志 Bug：

1. **随机种子复用（数据批次重抽）**：每次启动进程时都固定设置了 `torch.manual_seed(42)` 与 `np.random.seed(42)`，但 `--resume` 恢复权重后**没有推进随机数种子**，导致续训的第 501–1000 步重新抽取与前 500 步完全一模一样的 memmap 随机起始偏移！
2. **历史曲线被覆盖丢失**：续训结束后将 `report["history"] = history` 直接覆写到 `outputs/from_scratch/eos_ds_pretrain_report.json`，导致前 500 步（`Step 1 → 500`）的 Loss / Val PPL 历史记录全部被抹掉。

---

## 2. 最小复现步骤

```powershell
# 查看修复该 Bug 的真实 Git 提交 diff：
git -C e:\私人核心项目\ai-pipeline show f5f3a58 -- src/ai_pipeline/from_scratch/pretrain_eos_ds.py
```

---

## 3. 根因定位

- **随机状态未持久化也未偏移**：`eos_ds_latest.pt` 中保存了 `model`、`optimizer`、`step`、`best_val_loss`，但未保存 RNG State，也没有随 `start_step` 动态偏移 `np.random.seed`，导致 `_sample_batch()` 每次重启都从同一个伪随机序列头部开始采样。
- **报告文件无增量合并**：`run_eos_ds_pretrain()` 每次新建空列表 `history = []`，写盘时直接覆盖原 JSON，未先加载已有 `prev_history`。

---

## 4. 修复方案与关键改动（Commit `f5f3a58`）

在 [pretrain_eos_ds.py](../../../src/ai_pipeline/from_scratch/pretrain_eos_ds.py) 的 `--resume` 分支中：

```python
if resume and latest_ckpt.exists():
    state = torch.load(latest_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    start_step = int(state.get("step", 0))
    best_val_loss = float(state.get("best_val_loss", float("inf")))
    # 1. 推进随机种子，确保续训采样全新 memmap 批次
    torch.manual_seed(42 + start_step)
    np.random.seed(42 + start_step)
    # 2. 载入既有训练历史，防止报告覆写丢数据
    if report_path.exists():
        prev_history = json.loads(report_path.read_text(encoding="utf-8")).get("history", [])
```

写盘时改为 `"history": prev_history + history`。

---

## 5. 修复验证

- 断点续训 `Step 500 → 2000` 完整保留了 `Step 1 → 2000` 全部历史曲线记录（详见 [eos_ds_pretrain_report.json](../../../outputs/from_scratch/eos_ds_pretrain_report.json)），新批次下 `Val PPL` 从 `117.52` 持续平滑下降至 **`42.49`**。

---

## 6. 工程铁律与防复发清单

- [x] **断点续训不只是恢复 `model` 和 `optimizer`**：必须同步处理 **RNG 随机种子 / DataLoader 偏移量**（或持久化 RNG State）以及 **实验日志的增量追加**，否则续训会在不知不觉中重复训练同一批数据。
