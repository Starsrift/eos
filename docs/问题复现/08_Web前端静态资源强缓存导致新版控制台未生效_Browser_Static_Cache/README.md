# Issue 08 · Web 前端静态资源强缓存导致阶段 4 新版控制台未生效

- **问题编号**：`Issue-08`
- **所属阶段**：阶段 4 — 双引擎 Web 控制台服务化（分支 `exp/stage4-ds-serving-agent`）
- **状态**：✅ 已定位（即时解法 `Ctrl + F5` 强刷；记录根因与长久缓存破坏建议）
- **发现日期**：2026-11-29
- **关联代码**：
  - Web 页面入口：[web/index.html](../../../web/index.html)
  - 前端脚本与样式：[web/app.js](../../../web/app.js) · [web/styles.css](../../../web/styles.css)
  - 静态挂载服务：[src/ai_pipeline/server.py](../../../src/ai_pipeline/server.py)
- **返回索引**：[问题复现分区总览](../README.md)

---

## 1. 问题现象

- **触发操作**：阶段 4 后端与前端升级合入并重启 `uv run ai-pipeline` 后，在浏览器刷新 `http://127.0.0.1:8080`。
- **实际输出**：页面底部状态标签仍停留在旧版的 **`原生续写模式`**，看不到阶段 4 新增的：
  - 引擎热切换下拉框（`Eos-DeepSeek-29M` ↔ `Qwen2.5-1.5B`）；
  - 本地 RAG / Agent 工具开关；
  - MLA Cache 显存节省与工具调用轨迹展示。
- **预期表现**：刷新后立即展示阶段 4 新版双引擎控制台界面。

---

## 2. 最小复现步骤

1. 在旧版前端打开过 `http://127.0.0.1:8080`；
2. 更新 `web/index.html`、`web/app.js`、`web/styles.css` 并重启 `uv run ai-pipeline`；
3. 在浏览器按普通刷新（`F5`），浏览器直接命中磁盘缓存的旧 `/static/app.js` 与 `/static/styles.css`；
4. 按 **`Ctrl + F5`**（强制忽略缓存刷新）后，阶段 4 新版界面立刻正常出现。

---

## 3. 根因定位

查看 [web/index.html](../../../web/index.html#L7) 与底部脚本引用：

```html
<link rel="stylesheet" href="/static/styles.css" />
<script src="/static/app.js"></script>
```

1. 静态资源 URL **未带版本号查询参数**（如 `?v=0.4.0`），且 FastAPI 默认 `StaticFiles` 未对开发态前端返回 `Cache-Control: no-cache`；
2. 浏览器复用此前缓存的旧版 `app.js`，造成“后端已经升级成阶段 4、前端仍在跑旧逻辑”的错觉。

---

## 4. 解决方案与长久防复发建议

- **临时验证解法**：前端迭代后使用 **`Ctrl + F5`**（或打开 DevTools → Network 勾选 `Disable cache`）强制重新拉取静态资源；
- **长久工程改进（后续迭代可选）**：
  1. 在 `web/index.html` 中为静态资源加上版本戳（如 `/static/app.js?v=4.0`）；
  2. 或在 `server.py` 中为 `/` 与 `/static/*` 响应头附加 `Cache-Control: no-cache, must-revalidate`。

---

## 5. 工程铁律与防复发清单

- [x] **排查 Web 控制台“改了代码却没生效”第一步**：先按 `Ctrl + F5` 并看 DevTools Network 的 `app.js` 状态码是否为 `200`（而非 `304 / from disk cache`）。
