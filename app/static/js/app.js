/* ============================================================
   特征点检测与匹配工作台 — 前端逻辑（原生 JS，无构建步骤）
   ============================================================ */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    mode: "upload",
    images: { a: null, b: null },   // {file, url, name}
    samples: [],
    result: null,
    busy: false,
    stream: null,
    tab: "overview",
  };

  const PARAM_FIELDS = {
    detector: "#p-detector",
    max_features: "#p-max-features",
    ratio: "#p-ratio",
    ransac_thresh: "#p-thresh",
    transform: "#p-transform",
    matcher: "#p-matcher",
    max_side: "#p-max-side",
    blend_alpha: "#p-alpha",
    cross_check: "#p-cross-check",
  };
  const DEFAULTS = {
    detector: "SIFT", max_features: "4000", ratio: "0.75", ransac_thresh: "3",
    transform: "homography", matcher: "auto", max_side: "1280",
    blend_alpha: "0.5", cross_check: false,
  };

  /* ----------------------------- 参数 ----------------------------- */
  function collectParams() {
    return {
      detector: $("#p-detector").value,
      max_features: Number($("#p-max-features").value),
      ratio: Number($("#p-ratio").value),
      ransac_thresh: Number($("#p-thresh").value),
      transform: $("#p-transform").value,
      matcher: $("#p-matcher").value,
      max_side: Number($("#p-max-side").value),
      blend_alpha: Number($("#p-alpha").value),
      cross_check: $("#p-cross-check").checked,
    };
  }

  function applyParams(p) {
    if (!p) return;
    for (const [key, sel] of Object.entries(PARAM_FIELDS)) {
      const el = $(sel);
      if (!el || p[key] === undefined) continue;
      if (el.type === "checkbox") el.checked = Boolean(p[key]);
      else el.value = String(p[key]);
    }
    syncParamLabels();
  }

  function syncParamLabels() {
    $("#v-ratio").textContent = Number($("#p-ratio").value).toFixed(2);
    $("#v-thresh").textContent = Number($("#p-thresh").value).toFixed(1);
    $("#v-alpha").textContent = Number($("#p-alpha").value).toFixed(2);
  }

  function persistParams() {
    try { localStorage.setItem("fms-params", JSON.stringify(collectParams())); } catch (e) { /* 忽略 */ }
  }

  function restoreParams() {
    try {
      const raw = localStorage.getItem("fms-params");
      if (raw) applyParams(JSON.parse(raw));
    } catch (e) { /* 忽略 */ }
    syncParamLabels();
  }

  /* ----------------------------- 图像槽 ----------------------------- */
  function setImage(slot, file, name) {
    const old = state.images[slot];
    if (old && old.url) URL.revokeObjectURL(old.url);
    const url = URL.createObjectURL(file);
    state.images[slot] = { file, url, name: name || file.name || `图像${slot.toUpperCase()}` };
    const root = $(`#slot-${slot}`);
    const img = $(".slot-preview", root);
    const empty = $(".drop-empty", root);
    img.src = url;
    img.hidden = false;
    empty.hidden = true;
    const meta = $(`[data-meta="${slot}"]`);
    meta.textContent = state.images[slot].name;
    meta.title = state.images[slot].name;
    $(`[data-clear="${slot}"]`).hidden = false;
    updateRunStatus();
  }

  function clearImage(slot) {
    const cur = state.images[slot];
    if (cur && cur.url) URL.revokeObjectURL(cur.url);
    state.images[slot] = null;
    const root = $(`#slot-${slot}`);
    $(".slot-preview", root).hidden = true;
    $(".slot-preview", root).removeAttribute("src");
    $(".drop-empty", root).hidden = false;
    $(`[data-meta="${slot}"]`).textContent = "尚未选择图像";
    $(`[data-clear="${slot}"]`).hidden = true;
    updateRunStatus();
  }

  function updateRunStatus(text) {
    const status = $("#run-status");
    if (text) { status.textContent = text; return; }
    if (state.busy) return;
    const ready = state.images.a && state.images.b;
    status.textContent = ready ? "已就绪，可开始运行" : "请准备两张图像";
  }

  /* ----------------------------- 模式切换 ----------------------------- */
  function setMode(mode) {
    state.mode = mode;
    $$("#source-tabs .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    $("#sample-panel").hidden = mode !== "sample";
    $("#camera-panel").hidden = mode !== "camera";
    if (mode !== "camera") stopCamera();
  }

  /* ----------------------------- 示例 ----------------------------- */
  async function loadSamples() {
    const info = await fetch("/api/info").then((r) => r.json());
    state.samples = info.samples || [];
    renderSampleCards();
    return info;
  }

  function renderSampleCards() {
    const grid = $("#sample-grid");
    grid.innerHTML = "";
    state.samples.forEach((s) => {
      const card = document.createElement("div");
      card.className = "sample-card";
      card.title = s.desc;
      card.innerHTML = `<img src="${s.url_thumb}" alt="${s.name}" loading="lazy">
        <div class="sample-name">${s.name}</div>`;
      card.addEventListener("click", () => useSample(s));
      grid.appendChild(card);
    });
  }

  async function useSample(sample) {
    try {
      updateRunStatus("正在载入示例…");
      const [ra, rb] = await Promise.all([
        fetch(sample.url_a).then((r) => r.blob()),
        fetch(sample.url_b).then((r) => r.blob()),
      ]);
      setImage("a", new File([ra], `${sample.id}_a.jpg`, { type: ra.type || "image/jpeg" }), `${sample.name} · 图 A`);
      setImage("b", new File([rb], `${sample.id}_b.jpg`, { type: rb.type || "image/jpeg" }), `${sample.name} · 图 B`);
      updateRunStatus("示例已载入，点击开始运行");
    } catch (err) {
      updateRunStatus("示例载入失败");
    }
  }

  /* ----------------------------- 摄像头 ----------------------------- */
  async function openCamera() {
    if (state.stream) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      $("#camera-hint").textContent = "当前浏览器不支持摄像头（需 localhost 或 HTTPS）";
      return;
    }
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: "environment" },
        audio: false,
      });
      const video = $("#camera-video");
      video.srcObject = state.stream;
      $("#camera-hint").hidden = true;
      $("#btn-shot-a").disabled = false;
      $("#btn-shot-b").disabled = false;
      $("#btn-camera-close").disabled = false;
      $("#btn-camera-open").disabled = true;
      applyMirror();
    } catch (err) {
      $("#camera-hint").textContent = `无法访问摄像头：${err.name || "未知错误"}（请检查权限或被占用情况）`;
      $("#camera-hint").hidden = false;
    }
  }

  function applyMirror() {
    $(".camera-wrap").classList.toggle("mirrored", $("#chk-mirror").checked);
  }

  function stopCamera() {
    if (!state.stream) return;
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    $("#camera-video").srcObject = null;
    $("#camera-hint").hidden = false;
    $("#camera-hint").textContent = "摄像头未开启";
    $("#btn-shot-a").disabled = true;
    $("#btn-shot-b").disabled = true;
    $("#btn-camera-close").disabled = true;
    $("#btn-camera-open").disabled = false;
  }

  function captureTo(slot) {
    const video = $("#camera-video");
    if (!state.stream || !video.videoWidth) {
      updateRunStatus("摄像头尚未就绪");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if ($("#chk-mirror").checked) {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const stamp = new Date().toLocaleTimeString("zh-CN", { hour12: false }).replace(/:/g, "");
      const file = new File([blob], `camera_${slot.toUpperCase()}_${stamp}.jpg`, { type: "image/jpeg" });
      setImage(slot, file, file.name);
      updateRunStatus(`已拍摄到图像 ${slot.toUpperCase()}，可继续拍另一张`);
    }, "image/jpeg", 0.92);
  }

  /* ----------------------------- 运行 ----------------------------- */
  async function runMatch() {
    if (state.busy) return;
    if (!state.images.a || !state.images.b) {
      showMessage("error", "请先准备图像 A 与图像 B（上传、示例或摄像头拍摄）。");
      return;
    }
    state.busy = true;
    const btn = $("#btn-run");
    btn.classList.add("loading");
    btn.innerHTML = '<span class="spinner"></span> 计算中…';
    $("#run-status").textContent = "特征检测与匹配进行中…";

    const form = new FormData();
    form.append("file_a", state.images.a.file, state.images.a.file.name || "a.jpg");
    form.append("file_b", state.images.b.file, state.images.b.file.name || "b.jpg");
    const params = collectParams();
    Object.entries(params).forEach(([k, v]) => form.append(k, v));

    try {
      const resp = await fetch("/api/match", { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `请求失败（HTTP ${resp.status}）`);
      state.result = data;
      renderResult(data);
      $("#run-status").textContent = `完成：${data.metrics?.n_inliers ?? 0} 内点 / ${data.metrics?.n_matches ?? 0} 匹配`;
      if (data.ok) selectTab("overview");
      persistParams();
    } catch (err) {
      showMessage("error", `运行失败：${err.message}`);
      $("#run-status").textContent = "运行失败";
    } finally {
      state.busy = false;
      btn.classList.remove("loading");
      btn.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><path d="M5 3l14 9-14 9V3z"/></svg> 开始检测与匹配';
    }
  }

  /* ----------------------------- 渲染 ----------------------------- */
  function fmt(v, digits = 0) {
    if (v === undefined || v === null || Number.isNaN(Number(v))) return "-";
    return digits > 0 ? Number(v).toFixed(digits) : String(v);
  }

  function kpi(label, value, unit = "", cls = "") {
    return `<div class="kpi ${cls}">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value">${value}${unit ? `<small>${unit}</small>` : ""}</div>
    </div>`;
  }

  function renderKpis(m) {
    if (!m) { $("#kpi-row").innerHTML = ""; return; }
    const ratio = m.inlier_ratio !== undefined ? (m.inlier_ratio * 100).toFixed(1) : "-";
    $("#kpi-row").innerHTML = [
      kpi("特征点 A", fmt(m.n_keypoints_a)),
      kpi("特征点 B", fmt(m.n_keypoints_b)),
      kpi("匹配数（比值后）", fmt(m.n_matches)),
      kpi("RANSAC 内点", fmt(m.n_inliers), "", "accent"),
      kpi("内点率", ratio, "%", "accent"),
      kpi("外点（被剔除）", fmt(m.n_outliers)),
      kpi("重投影 RMSE", fmt(m.reproj_rmse_px, 2), "px"),
      kpi("总耗时", fmt(m.time_total_ms, 0), "ms"),
    ].join("");
  }

  function showMessage(type, html) {
    const box = $("#msg-box");
    box.className = `msg-box ${type}`;
    box.innerHTML = html;
    box.hidden = false;
  }

  function figure(name, title, caption) {
    const r = state.result;
    if (!r || !r.images || !r.images[name]) return "";
    const url = r.images[name];
    return `<div class="figure">
      <div class="figure-head">
        <span class="fig-title">${title}</span>
        <a class="link-btn" href="${url}?download=1">下载</a>
      </div>
      <img src="${url}" alt="${title}" loading="lazy" data-caption="${title}">
      ${caption ? `<figcaption>${caption}</figcaption>` : ""}
    </div>`;
  }

  function metricTable(m) {
    const rows = [
      ["图像 A 特征点数", fmt(m.n_keypoints_a)],
      ["图像 B 特征点数", fmt(m.n_keypoints_b)],
      ["KNN 候选匹配数", fmt(m.n_raw_matches)],
      ["比值检验后匹配数", fmt(m.n_matches)],
      ["RANSAC 内点 / 外点", `${fmt(m.n_inliers)} / ${fmt(m.n_outliers)}`],
      ["内点率", `${((m.inlier_ratio || 0) * 100).toFixed(1)} %`],
      ["比值检验保留率", `${((m.ratio_pass_rate || 0) * 100).toFixed(1)} %`],
      ["重投影误差 均值 / 中位数", `${fmt(m.reproj_mean_px, 2)} / ${fmt(m.reproj_median_px, 2)} px`],
      ["重投影误差 RMSE", `${fmt(m.reproj_rmse_px, 2)} px`],
      ["重投影误差 P95 / 最大", `${fmt(m.reproj_p95_px, 2)} / ${fmt(m.reproj_max_px, 2)} px`],
      ["配准有效重叠面积比", `${((m.overlap_ratio || 0) * 100).toFixed(1)} %`],
      ["匹配器 / 鲁棒估计", `${m.matcher || "-"} / ${m.ransac_method || "-"}`],
      ["描述子维度", fmt(m.descriptor_dim)],
      ["处理分辨率 A / B", `${(m.work_size_a || []).join("×")} / ${(m.work_size_b || []).join("×")}`],
    ];
    return `<div class="table-card"><h4>完整统计指标</h4><table class="metrics">
      ${rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("")}
    </table></div>`;
  }

  function timingBars(t) {
    if (!t) return "";
    const order = [["detect_a", "特征检测 A"], ["detect_b", "特征检测 B"], ["match", "特征匹配"],
      ["ransac", "RANSAC 估计"], ["warp", "配准与融合"], ["total", "端到端总耗时"]];
    const max = Math.max(...order.map(([k]) => t[k] || 0), 1);
    return `<div class="table-card"><h4>各阶段耗时</h4>
      ${order.map(([k, label]) => `<div class="timing-row">
        <span class="t-label">${label}</span>
        <span class="t-bar"><span class="t-fill" style="width:${Math.max(2, ((t[k] || 0) / max) * 100)}%"></span></span>
        <span class="t-val">${fmt(t[k], 0)} ms</span>
      </div>`).join("")}
    </div>`;
  }

  function cliCommand(p, inputs) {
    const nameA = inputs?.a?.name || "a.jpg";
    const nameB = inputs?.b?.name || "b.jpg";
    return `python tools/cli.py --a "${nameA}" --b "${nameB}" \\
  --detector ${p.detector} --max-features ${p.max_features} --ratio ${p.ratio} \\
  --ransac-thresh ${p.ransac_thresh} --transform ${p.transform} --max-side ${p.max_side} \\
  --out runs/my_experiment`;
  }

  function renderResult(r) {
    $("#empty-state").hidden = true;
    $("#result-root").hidden = false;
    const m = r.metrics || {};
    renderKpis(m);

    const dlMetrics = $("#dl-metrics");
    const dlBundle = $("#dl-bundle");
    if (r.download) {
      dlMetrics.href = r.download.metrics;
      dlBundle.href = r.download.bundle;
      dlMetrics.setAttribute("aria-disabled", "false");
      dlBundle.setAttribute("aria-disabled", "false");
    }

    if (!r.ok) {
      showMessage("error", `<strong>未能完成配准：</strong>${r.message || "未知错误"}
        <ul>${(r.warnings || []).map((w) => `<li>${w}</li>`).join("")}</ul>
        <div class="msg-note">建议：确认两图来自同一场景且有重叠；提高比值阈值；换用 SIFT；增大 RANSAC 阈值。</div>`);
    } else if ((r.warnings || []).length) {
      showMessage("warn", `<strong>提示：</strong><ul>${r.warnings.map((w) => `<li>${w}</li>`).join("")}</ul>`);
    } else {
      $("#msg-box").hidden = true;
    }

    const panels = {
      overview: "",
      keypoints: "",
      matches: "",
      registration: "",
      panorama: "",
      detail: "",
    };

    if (r.ok) {
      panels.overview = `<div class="figures">
        ${figure("matches_compare", "错误匹配剔除前后对比", `上：全部匹配 ${fmt(m.n_matches)} 对；下：内点（绿）${fmt(m.n_inliers)} 对，外点（红）${fmt(m.n_outliers)} 对。`)}
        <div class="grid-2">
          ${figure("input_a", "输入图像 A", (r.input?.a?.name || "") + ` · ${(r.input?.a?.size || []).join("×")}`)}
          ${figure("input_b", "输入图像 B", (r.input?.b?.name || "") + ` · ${(r.input?.b?.size || []).join("×")}`)}
        </div>
        ${figure("registration_overlay", "配准叠加", "图像 A 变换到 B 的坐标系，半透明叠加。")}
        <div class="grid-2">
          ${metricTable(m)}
          ${timingBars(r.timings_ms)}
        </div>
      </div>`;

      panels.keypoints = `<div class="figures">
        ${figure("keypoints_pair", "特征点分布", `${r.params?.detector} · 最大 ${r.params?.max_features} 点`)}
        ${figure("inlier_scatter", "内点 / 外点分布（图像 B 坐标）", "绿色为内点，红色为被剔除的外点。")}
        <div class="grid-2">
          ${figure("keypoints_a", "图像 A 细节", "")}
          ${figure("keypoints_b", "图像 B 细节", "")}
        </div>
      </div>`;

      panels.matches = `<div class="figures">
        ${figure("matches_before", "剔除前：全部匹配", `${fmt(m.n_matches)} 对，比值阈值 ${r.params?.ratio}。`)}
        ${figure("matches_after", "剔除后：RANSAC 内点", `保留 ${fmt(m.n_inliers)} 对，剔除 ${fmt(m.n_outliers)} 对。`)}
      </div>`;

      panels.registration = `<div class="figures">
        ${figure("registration_overlay", "配准叠加", "结构对齐说明变换估计正确。")}
        <div class="grid-2">
          ${figure("registration_checker", "棋盘格对比", "接缝连续性反映配准精度。")}
          ${figure("registration_diff", "差值热力图", "蓝色差异小，红色差异大。")}
        </div>
        ${figure("warped_a", "变换后的图像 A", "")}
      </div>`;

      panels.panorama = r.images?.panorama
        ? `<div class="figures">${figure("panorama", "拼接全景", "按估计的单应矩阵变换 A，并羽化融合拼接缝。")}</div>`
        : `<div class="empty-state" style="margin-top:40px"><h3>未生成全景</h3><p>拼接画布超出限制，或重叠区域过小。</p></div>`;

      if (r.transform?.matrix) {
        const mat = r.transform.matrix.map((row) => "[ " + row.map((v) => Number(v).toFixed(6).padStart(11)).join("  ") + " ]").join("\n");
        const info = r.transform.info || {};
        panels.detail = `<div class="figures">
          <div class="table-card">
            <h4>几何变换矩阵（A → B，${r.transform.type === "affine" ? "仿射 2×3（补全为 3×3）" : "单应 3×3"}）</h4>
            <pre class="matrix">${mat}</pre>
            <table class="metrics" style="margin-top:10px">
              <tr><td>旋转角</td><td>${fmt(info.rotation_deg, 2)} °</td></tr>
              <tr><td>缩放（x / y）</td><td>${fmt(info.scale_x, 3)} / ${fmt(info.scale_y, 3)}</td></tr>
              <tr><td>平移</td><td>${(info.translation_px || []).join(", ")} px</td></tr>
              <tr><td>四角平均位移</td><td>${fmt(info.corner_shift_px, 2)} px</td></tr>
              <tr><td>透视强度 |h31|w+|h32|h</td><td>${fmt(info.perspective_strength, 4)}</td></tr>
            </table>
          </div>
          ${timingBars(r.timings_ms)}
          ${metricTable(m)}
          <div class="table-card">
            <h4>复现命令</h4>
            <code class="cmd">${cliCommand(r.params || {}, r.input || {})}</code>
          </div>
          ${figure("transform_panel", "变换矩阵说明", "")}
        </div>`;
      }
    }

    Object.entries(panels).forEach(([key, html]) => {
      $(`.tab-panel[data-panel="${key}"]`).innerHTML = html;
    });
    bindLightbox();
  }

  /* ----------------------------- Tab ----------------------------- */
  function selectTab(tab) {
    state.tab = tab;
    $$("#out-tabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
    $$(".tab-panel").forEach((p) => { p.hidden = p.dataset.panel !== tab; });
  }

  /* ----------------------------- Lightbox ----------------------------- */
  function bindLightbox() {
    $$(".figure img").forEach((img) => {
      img.addEventListener("click", () => {
        $("#lightbox-img").src = img.src;
        $("#lightbox-cap").textContent = img.dataset.caption || "";
        $("#lightbox").hidden = false;
      });
    });
  }

  /* ----------------------------- 事件绑定 ----------------------------- */
  function bindEvents() {
    $$("#source-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    });

    // 上传
    $$("[data-file]").forEach((input) => {
      input.addEventListener("change", () => {
        const slot = input.dataset.file;
        const file = input.files && input.files[0];
        if (file) setImage(slot, file, file.name);
        input.value = "";
      });
    });

    // 拖拽
    $$("[data-drop]").forEach((area) => {
      const slot = area.dataset.drop;
      ["dragenter", "dragover"].forEach((ev) => area.addEventListener(ev, (e) => {
        e.preventDefault();
        area.classList.add("dragover");
      }));
      ["dragleave", "drop"].forEach((ev) => area.addEventListener(ev, (e) => {
        e.preventDefault();
        area.classList.remove("dragover");
      }));
      area.addEventListener("drop", (e) => {
        const file = e.dataTransfer?.files?.[0];
        if (file && file.type.startsWith("image/")) setImage(slot, file, file.name);
        else updateRunStatus("请拖入图片文件");
      });
    });

    $$("[data-clear]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        clearImage(btn.dataset.clear);
      });
    });

    // 参数
    $$(".params input, .params select").forEach((el) => {
      el.addEventListener("input", () => { syncParamLabels(); persistParams(); });
      el.addEventListener("change", () => { syncParamLabels(); persistParams(); });
    });
    $("#btn-reset-params").addEventListener("click", () => {
      applyParams({ ...DEFAULTS, max_features: 4000, max_side: 1280 });
      persistParams();
    });

    // 运行
    $("#btn-run").addEventListener("click", runMatch);

    // 摄像头
    $("#btn-camera-open").addEventListener("click", openCamera);
    $("#btn-camera-close").addEventListener("click", stopCamera);
    $("#btn-shot-a").addEventListener("click", () => captureTo("a"));
    $("#btn-shot-b").addEventListener("click", () => captureTo("b"));
    $("#chk-mirror").addEventListener("change", applyMirror);

    // 输出 Tab
    $$("#out-tabs .tab").forEach((btn) => {
      btn.addEventListener("click", () => selectTab(btn.dataset.tab));
    });

    // Lightbox
    $("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
    $("#lightbox-close").addEventListener("click", () => { $("#lightbox").hidden = true; });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") $("#lightbox").hidden = true;
    });

    // 粘贴图片
    document.addEventListener("paste", (e) => {
      const items = Array.from(e.clipboardData?.items || []);
      const item = items.find((i) => i.type.startsWith("image/"));
      if (!item) return;
      const file = item.getAsFile();
      if (!file) return;
      const slot = !state.images.a ? "a" : (!state.images.b ? "b" : "b");
      setImage(slot, file, `粘贴图片_${slot.toUpperCase()}.png`);
      updateRunStatus(`已从剪贴板载入到图像 ${slot.toUpperCase()}`);
    });
  }

  /* ----------------------------- 初始化 ----------------------------- */
  async function init() {
    bindEvents();
    restoreParams();
    setMode("upload");
    try {
      const info = await loadSamples();
      $("#chip-backend").textContent = `后端 v${info.version} · 就绪`;
      $("#chip-backend").classList.add("ok");
      const deep = info.deep || {};
      const chip = $("#chip-deep");
      chip.textContent = deep.available ? `深度学习增强：可用（${deep.device}）` : "深度学习增强：未启用（已降级传统方法）";
      chip.title = deep.reason || "";
      chip.classList.add(deep.available ? "ok" : "bad");
    } catch (err) {
      $("#chip-backend").textContent = "后端连接失败";
      $("#chip-backend").classList.add("bad");
    }

    // 自动运行（用于演示、录屏与自动化截图）：?autorun=pair1&tab=matches&mode=sample
    const params = new URLSearchParams(location.search);
    const mode = params.get("mode");
    if (mode) setMode(mode);
    const autorun = params.get("autorun");
    if (autorun) {
      const sample = state.samples.find((s) => s.id === autorun) || state.samples[0];
      if (sample) {
        await useSample(sample);
        await runMatch();
        const tab = params.get("tab");
        if (tab) selectTab(tab);
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
