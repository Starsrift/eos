(() => {
  const $ = (id) => document.getElementById(id);

  let ws = null;
  let reconnectTimer = null;
  let lastHistory = [];

  function setWsState(state, label) {
    const pill = $("ws-status");
    pill.className = `pill pill-${state}`;
    $("ws-status-text").textContent = label;
  }

  function formatNum(val, digits = 0) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    return Number(val).toFixed(digits);
  }

  function drawLineChart(canvasId, history, seriesList, yMaxOverride = null) {
    const canvas = $(canvasId);
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    const w = rect.width;
    const h = rect.height;
    const pad = { top: 14, right: 14, bottom: 26, left: 40 };
    const plotW = w - pad.left - pad.right;
    const plotH = h - pad.top - pad.bottom;

    ctx.clearRect(0, 0, w, h);

    // Determine Y scale
    let yMax = yMaxOverride || 100;
    if (!yMaxOverride && history.length > 0) {
      let peak = 10;
      for (const s of seriesList) {
        for (const pt of history) {
          const v = pt[s.key];
          if (typeof v === "number" && v > peak) peak = v;
        }
      }
      yMax = Math.ceil((peak * 1.15) / 10) * 10;
    }

    // Grid lines
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "#8b9bb4";
    ctx.font = "11px Cascadia Mono, Consolas, monospace";
    ctx.lineWidth = 1;

    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const ratio = i / ticks;
      const y = pad.top + plotH * (1 - ratio);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();

      const labelVal = Math.round(yMax * ratio);
      ctx.fillText(String(labelVal), 6, y + 4);
    }

    if (!history || history.length < 2) {
      ctx.fillStyle = "#8b9bb4";
      ctx.fillText("采集实时曲线中...", pad.left + 12, pad.top + plotH / 2);
      return;
    }

    // X-axis time labels (start / mid / end)
    const labelIdx = [0, Math.floor(history.length / 2), history.length - 1];
    labelIdx.forEach((idx, pos) => {
      const x = pad.left + (idx / Math.max(history.length - 1, 1)) * plotW;
      const txt = history[idx]?.time || "";
      const offset = pos === 2 ? -48 : pos === 1 ? -24 : 0;
      ctx.fillText(txt, x + offset, h - 6);
    });

    // Plot each series
    for (const s of seriesList) {
      const points = [];
      history.forEach((pt, idx) => {
        const v = pt[s.key];
        if (typeof v !== "number") return;
        const x = pad.left + (idx / Math.max(history.length - 1, 1)) * plotW;
        const clamped = Math.max(0, Math.min(yMax, v));
        const y = pad.top + plotH * (1 - clamped / yMax);
        points.push([x, y]);
      });

      if (points.length < 2) continue;

      // Area fill
      const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
      grad.addColorStop(0, s.fillTop);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.beginPath();
      ctx.moveTo(points[0][0], pad.top + plotH);
      points.forEach(([x, y]) => ctx.lineTo(x, y));
      ctx.lineTo(points[points.length - 1][0], pad.top + plotH);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();

      // Stroke
      ctx.beginPath();
      points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }

  function renderTelemetry(data) {
    $("last-update").textContent = data.time_label || "--:--:--";

    // Host system
    if (data.system) {
      const s = data.system;
      $("host-cpu").textContent = `${formatNum(s.cpu_percent, 1)}% (${s.cpu_cores_logical}T)`;
      $("host-cpu-bar").style.width = `${Math.min(100, s.cpu_percent)}%`;
      $("host-ram").textContent = `${formatNum(s.ram_used_gb, 1)} / ${formatNum(s.ram_total_gb, 1)} GB`;
      $("host-ram-bar").style.width = `${Math.min(100, s.ram_percent)}%`;
      $("host-disk").textContent = `${formatNum(s.disk_used_gb, 0)} / ${formatNum(s.disk_total_gb, 0)} GB`;
      $("host-disk-bar").style.width = `${Math.min(100, s.disk_percent)}%`;
    }

    const gpus = data.gpus || [];
    if (gpus.length === 0) {
      $("gpu-badge").textContent = "未检测到 NVIDIA GPU";
      return;
    }

    const gpu = gpus[0];
    $("gpu-badge").textContent = `${gpu.name} · ${Math.round(gpu.memory_total_mb / 1024)}GB · ${data.backend.toUpperCase()}`;

    // KPI 1: Utilization
    $("gpu-util").textContent = formatNum(gpu.utilization_gpu_pct, 0);
    $("gpu-util-bar").style.width = `${Math.min(100, gpu.utilization_gpu_pct)}%`;
    $("gpu-pstate").textContent = gpu.pstate || "--";
    $("mem-ctrl-util").textContent = `${formatNum(gpu.utilization_memory_pct, 0)}%`;
    $("clock-gfx").textContent = gpu.clock_graphics_mhz ? `${gpu.clock_graphics_mhz} MHz` : "-- MHz";

    // KPI 2: VRAM
    $("vram-pct").textContent = formatNum(gpu.memory_used_pct, 1);
    const vramBar = $("vram-bar");
    vramBar.style.width = `${Math.min(100, gpu.memory_used_pct)}%`;
    vramBar.className = `progress-fill ${
      gpu.status === "critical" ? "accent-rose" : gpu.status === "warning" ? "accent-amber" : "accent-violet"
    }`;
    const vramTag = $("vram-status-tag");
    if (gpu.status === "critical") {
      vramTag.className = "tag tag-crit";
      vramTag.textContent = "高负载告警";
    } else if (gpu.status === "warning") {
      vramTag.className = "tag tag-warn";
      vramTag.textContent = "显存紧张";
    } else {
      vramTag.className = "tag tag-ok";
      vramTag.textContent = "健康";
    }
    $("vram-used").textContent = `${formatNum(gpu.memory_used_mb, 0)} / ${formatNum(gpu.memory_total_mb, 0)} MiB`;
    $("vram-free").textContent = `${formatNum(gpu.memory_free_mb, 0)} MiB`;

    // KPI 3: Temperature
    $("gpu-temp").textContent = formatNum(gpu.temperature_c, 0);
    $("temp-bar").style.width = `${Math.min(100, ((gpu.temperature_c || 0) / 95) * 100)}%`;
    $("fan-speed-tag").textContent = gpu.fan_speed_pct !== null ? `风扇 ${formatNum(gpu.fan_speed_pct, 0)}%` : "风扇 自动";
    $("driver-ver").textContent = gpu.driver_version || "--";
    $("cuda-ver").textContent = gpu.cuda_version || "--";

    // KPI 4: Power
    $("gpu-power").textContent = formatNum(gpu.power_draw_w, 1);
    const pwrPct = gpu.power_draw_w && gpu.power_limit_w ? (gpu.power_draw_w / gpu.power_limit_w) * 100 : 0;
    $("power-bar").style.width = `${Math.min(100, pwrPct)}%`;
    $("power-limit").textContent = gpu.power_limit_w ? `${formatNum(gpu.power_limit_w, 0)} W` : "-- W";
    $("clock-mem").textContent = gpu.clock_memory_mhz ? `${gpu.clock_memory_mhz} MHz` : "-- MHz";
    $("pcie-tag").textContent = gpu.pcie_link || "PCIe";

    // Processes
    const procs = gpu.processes || [];
    $("proc-count").textContent = `${procs.length} 个活动进程`;
    const tbody = $("gpu-processes-body");
    if (procs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-cell">当前无显存占用进程（或 Windows WDDM 未报告每进程显存）</td></tr>`;
    } else {
      tbody.innerHTML = procs
        .slice(0, 8)
        .map(
          (p) => `
        <tr>
          <td class="mono">${p.pid}</td>
          <td>${p.name}</td>
          <td><span class="tag ${p.process_type === "compute" ? "tag-ok" : ""}">${p.process_type}</span></td>
          <td class="right mono">${p.used_memory_mb > 0 ? `${p.used_memory_mb} MiB` : "WDDM"}</td>
        </tr>`
        )
        .join("");
    }

    // Charts
    lastHistory = data.history || [];
    renderCharts();

    // Models
    if (data.models) {
      renderModels(data.models);
    }

    // Chat model status synced over WebSocket
    if (data.chat_status) {
      renderChatStatus(data.chat_status);
    }
  }

  let chatBusy = false;

  function renderChatStatus(st) {
    const badge = $("chat-model-badge");
    const btnLoad = $("btn-load-model");
    const btnUnload = $("btn-unload-model");
    if (!badge || !btnLoad || !btnUnload) return;

    const busy = Boolean(st.busy || chatBusy);
    if (busy) {
      badge.className = "tag tag-warn";
      badge.textContent = `推理/加载中 · ${st.model_name}`;
    } else if (st.loaded) {
      badge.className = "tag tag-ok";
      badge.textContent = `已加载 (${st.quantization}) · ${st.vram_allocated_mb} MiB`;
    } else {
      badge.className = "tag";
      badge.textContent = `未加载 · ${st.model_name}`;
    }
    const selected = $("ctrl-engine")?.value || "eos_deepseek";
    const sameEngineLoaded = Boolean(st.loaded && st.active_engine === selected);
    btnLoad.disabled = busy || sameEngineLoaded;
    btnLoad.textContent = st.loaded && !sameEngineLoaded ? "切换并加载" : "加载到 GPU";
    btnUnload.disabled = busy || !Boolean(st.loaded);
    const btnSend = $("btn-send-chat");
    if (btnSend) btnSend.disabled = busy;
  }

  function appendChatMessage(role, text, metaText = "", toolLines = []) {
    const box = $("chat-messages");
    if (!box) return;
    const empty = box.querySelector(".chat-empty");
    if (empty) empty.remove();

    const div = document.createElement("div");
    div.className = `chat-msg ${role}`;
    div.textContent = text;
    if (toolLines && toolLines.length > 0) {
      const tb = document.createElement("div");
      tb.className = "chat-tool-box mono";
      tb.textContent = toolLines.join("\n");
      div.appendChild(tb);
    }
    if (metaText) {
      const meta = document.createElement("div");
      meta.className = "chat-msg-meta mono";
      meta.textContent = metaText;
      div.appendChild(meta);
    }
    box.appendChild(div);
    box.scrollTop = box.scrollHeight;
  }

  function initChatControls() {
    const btnLoad = $("btn-load-model");
    const btnUnload = $("btn-unload-model");
    const btnClear = $("btn-clear-chat");
    const engineSelect = $("ctrl-engine");
    const form = $("chat-form");
    const input = $("chat-input");

    const selectedEngine = () => engineSelect?.value || "eos_deepseek";

    if (engineSelect) {
      engineSelect.addEventListener("change", async () => {
        try {
          const res = await fetch("/api/chat/status");
          if (res.ok) renderChatStatus(await res.json());
        } catch (_) {}
      });
    }

    if (btnLoad) {
      btnLoad.addEventListener("click", async () => {
        chatBusy = true;
        renderChatStatus({ loaded: false, busy: true, model_name: selectedEngine() });
        try {
          const res = await fetch("/api/chat/load", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ engine: selectedEngine() }),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "加载失败");
          appendChatMessage(
            "assistant",
            `模型 ${data.model_name} (${data.quantization}) 已加载至 RTX 3070，可观察上方显存曲线变化。`,
            `加载耗时 ${data.load_sec ?? 0}s · 模型显存 ${data.vram_allocated_mb} MiB`
          );
        } catch (err) {
          appendChatMessage("assistant", `加载失败: ${err.message}`);
        } finally {
          chatBusy = false;
        }
      });
    }

    if (btnUnload) {
      btnUnload.addEventListener("click", async () => {
        chatBusy = true;
        try {
          const res = await fetch("/api/chat/unload", { method: "POST" });
          const data = await res.json();
          appendChatMessage(
            "assistant",
            "模型已从 GPU 卸载并清空 CUDA 缓存，上方显存曲线将随之回落。",
            `剩余模型显存 ${data.vram_allocated_mb} MiB`
          );
        } finally {
          chatBusy = false;
        }
      });
    }

    if (btnClear) {
      btnClear.addEventListener("click", () => {
        const box = $("chat-messages");
        if (box) {
          box.innerHTML = `<div class="chat-empty">对话已清空，输入新问题开始双引擎与 RAG/Agent 测试。</div>`;
        }
      });
    }

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (input) {
          input.value = btn.getAttribute("data-prompt") || "";
          input.focus();
        }
      });
    });

    if (form && input) {
      form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const prompt = input.value.trim();
        if (!prompt || chatBusy) return;

        input.value = "";
        appendChatMessage("user", prompt);
        chatBusy = true;
        renderChatStatus({ loaded: true, busy: true, model_name: selectedEngine() });

        try {
          const payload = {
            prompt,
            engine: selectedEngine(),
            temperature: parseFloat($("ctrl-temp")?.value || "0.2"),
            top_p: parseFloat($("ctrl-topp")?.value || "0.9"),
            max_new_tokens: parseInt($("ctrl-maxtok")?.value || "160", 10),
            use_chat_template: Boolean($("ctrl-template")?.checked),
            enable_rag: Boolean($("ctrl-rag")?.checked),
            enable_tools: Boolean($("ctrl-tools")?.checked),
          };
          const res = await fetch("/api/chat/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "推理失败");

          const toolLines = (data.tool_traces || []).map((t) => {
            const val = typeof t.result === "object" ? JSON.stringify(t.result) : String(t.result);
            return `[Tool: ${t.tool}] ${val}`;
          });
          const cacheNote =
            typeof data.mla_cache_bytes === "number"
              ? ` · MLA Cache ${data.mla_cache_bytes}B (省 ${data.cache_saving_pct}%)`
              : "";
          appendChatMessage(
            "assistant",
            data.reply || "(空输出)",
            `${data.model_name} · ${data.prompt_tokens}→${data.generated_tokens} tok · ${data.elapsed_sec}s · ${data.tokens_per_sec} tok/s · VRAM ${data.vram_allocated_mb} MiB${cacheNote}`,
            toolLines
          );
        } catch (err) {
          appendChatMessage("assistant", `推理异常: ${err.message}`);
        } finally {
          chatBusy = false;
        }
      });
    }
  }

  function renderCharts() {
    drawLineChart(
      "utilChart",
      lastHistory,
      [
        { key: "gpu_util", color: "#22d3ee", fillTop: "rgba(34, 211, 238, 0.22)" },
        { key: "vram_pct", color: "#a78bfa", fillTop: "rgba(167, 139, 250, 0.20)" },
      ],
      100
    );

    drawLineChart("thermalChart", lastHistory, [
      { key: "temp_c", color: "#f59e0b", fillTop: "rgba(245, 158, 11, 0.20)" },
      { key: "power_w", color: "#10b981", fillTop: "rgba(16, 185, 129, 0.20)" },
    ]);
  }

  function renderModels(models) {
    const el = $("models-list");
    if (!models || models.length === 0) {
      el.innerHTML = `<div class="empty-cell">未配置模型</div>`;
      return;
    }

    el.innerHTML = models
      .map((m) => {
        const roleBadge = m.role === "base" ? "基础模型 LLM" : "多模态模型 VLM";
        const inferTag = m.fits_inference_now
          ? `<span class="tag tag-ok">当前显存可推理 (~${Math.round(m.estimated_vram_inference_mb)} MiB)</span>`
          : `<span class="tag tag-warn">推理需释放显存 (~${Math.round(m.estimated_vram_inference_mb)} MiB)</span>`;
        const trainTag = m.fits_qlora_now
          ? `<span class="tag tag-ok">当前显存可 QLoRA (~${Math.round(m.estimated_vram_qlora_mb)} MiB)</span>`
          : m.fits_qlora_card
          ? `<span class="tag tag-warn">符合 6GB 红线（训练前请释放前台显存）</span>`
          : `<span class="tag tag-crit">超出 6GB 模型预算</span>`;

        const weightTag = m.local_weights_present
          ? `<span class="tag tag-ok">本地权重就绪</span>`
          : `<span class="tag">待下载 (~${m.estimated_disk_gb} GB)</span>`;

        return `
        <div class="model-card">
          <div class="model-card-top">
            <div>
              <div class="model-title">${m.name}</div>
              <div class="model-repo mono">${m.repo_id} · ${m.quantization} · LoRA r=${m.lora_rank}</div>
            </div>
            <span class="tag">${roleBadge}</span>
          </div>
          <div class="model-meta-row">
            ${weightTag}
            ${inferTag}
            ${trainTag}
          </div>
        </div>`;
      })
      .join("");
  }

  async function loadPipelineOverview() {
    try {
      const res = await fetch("/api/pipeline");
      const data = await res.json();

      const depsEl = $("deps-badges");
      depsEl.innerHTML = Object.entries(data.dependencies || {})
        .map(
          ([pkg, ok]) =>
            `<span class="tag ${ok ? "tag-ok" : ""}">${pkg}: ${ok ? "已安装" : "待安装"}</span>`
        )
        .join("");

      const statusMap = {
        completed: ["已完成", "tag-ok"],
        ready: ["已就绪", "tag-ok"],
        needs_deps: ["待装 AI 依赖", "tag-warn"],
        pending: ["待开始", ""],
      };

      $("pipeline-stages").innerHTML = (data.stages || [])
        .map((st) => {
          const [label, cls] = statusMap[st.status] || [st.status, ""];
          return `
          <div class="stage-card">
            <div class="stage-top">
              <span class="stage-num mono">STAGE 0${st.step}</span>
              <span class="tag ${cls}">${label}</span>
            </div>
            <div class="stage-title">${st.title}</div>
            <div class="stage-summary">${st.summary}</div>
            <div class="stage-path mono">${st.module}</div>
          </div>`;
        })
        .join("");
    } catch (err) {
      console.error("Failed to fetch pipeline overview:", err);
    }
  }

  function connectWebSocket() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }

    const proto = location.protocol === "https:" ? "wss" : "ws";
    setWsState("connecting", "连接中");
    ws = new WebSocket(`${proto}://${location.host}/ws/gpu`);

    ws.onopen = () => setWsState("live", "实时推送中 · 1s");
    ws.onmessage = (event) => {
      try {
        renderTelemetry(JSON.parse(event.data));
      } catch (e) {
        console.error("Invalid telemetry payload:", e);
      }
    };
    ws.onerror = () => setWsState("error", "连接异常");
    ws.onclose = () => {
      setWsState("connecting", "重连中...");
      reconnectTimer = setTimeout(connectWebSocket, 2000);
    };
  }

  window.addEventListener("resize", renderCharts);
  initChatControls();
  loadPipelineOverview();
  connectWebSocket();
})();
