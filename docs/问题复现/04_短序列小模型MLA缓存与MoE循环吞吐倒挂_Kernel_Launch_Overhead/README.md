# Issue 04 · 短序列小模型下 MLA 缓存与 MoE 循环的吞吐倒挂（Kernel Launch Overhead）

- **问题编号**：`Issue-04`
- **所属阶段**：阶段 2b（DeepSeekMoE 训练）& 阶段 4（MLA Cache 解码）
- **状态**：📋 已定位并量化拆解（教学白盒 PyTorch 实现的预期硬件特性，明确工业级融合算子优化路线）
- **发现日期**：2026-11-29
- **关联代码**：
  - DeepSeekMoE 循环分发：[src/ai_pipeline/from_scratch/deepseek_v3.py](../../../src/ai_pipeline/from_scratch/deepseek_v3.py)
  - MLA 压缩缓存解码：[src/ai_pipeline/serving/mla_engine.py](../../../src/ai_pipeline/serving/mla_engine.py)
  - 压测脚本：[src/ai_pipeline/serving/benchmark_stage4.py](../../../src/ai_pipeline/serving/benchmark_stage4.py)
- **关联感悟**：[02b_DeepSeek-V3架构复现学习感悟.md](../../insights/02b_DeepSeek-V3架构复现学习感悟.md) · [04_DeepSeek原生推理优化与全栈系统学习感悟.md](../../insights/04_DeepSeek原生推理优化与全栈系统学习感悟.md)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象（两处同源的“理论更省、实测更慢”倒挂）

1. **阶段 2b · MoE 训练吞吐倒挂**：
   - `Eos-DeepSeek-Mini` 单 Token 激活参数仅 **`12.0M`**（比阶段 2 Dense 模型 `Eos-23M` 的 `23.08M` 少近一半），但在同一张 RTX 3070 上训练吞吐只有 **`8,124 tok/s`**，远低于 Dense 的 **`36,335 tok/s`**（180 步耗时 `34.03s` vs Dense 160 步 `6.77s`）。
2. **阶段 4 · MLA 压缩 KV Cache 短序列吞吐倒挂**：
   - 生成 `41` Tokens 时，`MLA 压缩 KV Cache` 实打实把缓存压到 `47,040 B`（比等效 MHA `451,584 B` **节省 `89.6%`**），且 `100%` 逐 Token 一致；
   - 但端到端速度为 **`25.30 tok/s`**（`1.6208s`），反而略慢于每步重算全序列的无缓存基线 **`28.33 tok/s`**（`1.4475s`，`0.89×`）。

---

## 2. 最小复现步骤

```powershell
cd e:\私人核心项目\ai-pipeline

# 复现阶段 4 MLA Cache vs Uncached 41-token 吞吐对比
uv run python -u -m ai_pipeline.serving.benchmark_stage4

# 复现阶段 2b MoE vs 阶段 2 Dense 训练吞吐对比
uv run python -m ai_pipeline.from_scratch.pretrain --preset mini20m --steps 160
uv run python -m ai_pipeline.from_scratch.train_deepseek --steps 180
```

---

## 3. 根因定位与实测证据

两处现象共享同一个 GPU 系统底层根因：**在极小模型（`27M–29M`）和极短序列（`41–96` Tokens）上，GPU 远未达到算力饱和，真正的瓶颈是 Python 调度 + CUDA Kernel Launch Overhead + 小张量内存拷贝，而非 FLOPs！**

1. **MoE 倒挂根因**：白盒教学实现中使用了 Python `for expert_idx in range(8)` 循环逐个挑选路由到该专家的 Token、执行小矩阵乘再 `index_add_` 写回。单层 8 个小 Kernel 启动开销远大于单次大矩阵 GEMM，把激活参数减少 50% 的理论红利吃光了。
2. **MLA Cache 倒挂根因**：
   - 每生成一个新 Token 都要在 6 层里执行 `torch.cat` 拼接动态缓存（产生新显存分配与拷贝）；
   - 解码期没有做矩阵吸收，每步仍需把缓存的 $c_{KV}$ 重新上投影回 $K_{\text{nope}}$ 与 $V$；
   - 在 `41` Token 这么短的序列下，无缓存基线一次大矩阵前向的并行效率极高，反而比 41 次零碎缓存拼接 + 上投影更快。

---

## 4. 工业级优化方案（理论路线）

1. **消除 `torch.cat`**：改为预分配定长 **Static KV Cache**（直接按索引 `cache[:, :, pos] = new_kv` 原地写入），配合 `torch.compile(mode="reduce-overhead")` / CUDA Graph 消除 Python 调度开销；
2. **MLA 矩阵吸收（Matrix Absorption）**：离线把上投影权重 $W_{UK}$ 预乘吸收进查询投影 $W_{UQ}$，解码阶段直接让 $q_{\text{absorbed}}$ 与压缩潜向量 $c_{KV}$ 做点积，彻底省去每步 KV 上投影；
3. **MoE 融合算子**：在更大规模 MoE 模型上改用 **Grouped GEMM / MegaBlocks / Triton 融合内核** 替代 Python 逐专家循环；
4. **长上下文压测**：将序列长度拉升至 `512–4096+` 后，无缓存 $O(T^2)$ 重算的算力开销将迅速爆炸，MLA Cache 的速度与显存双优势会全面逆转胜出。

---

## 5. 工程铁律与防复发清单

- [x] **理论 FLOPs ≠ 实际 GPU 吞吐**：小张量场景下，Kernel 启动次数与内存拷贝次数往往比浮点运算量更致命。
- [x] **性能优化必须带场景边界做 Benchmark**：41 Token 与 4096 Token 是两个完全不同的性能区间，必须实测数据说话，切忌凭直觉宣称“加了缓存一定更快”。
