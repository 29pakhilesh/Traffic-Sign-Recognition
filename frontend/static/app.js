const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const dropzone = $("#dropzone");
const fileInput = $("#file-input");
const pill = $("#pill-status");
const banner = $("#banner-offline");
const results = $("#results");
const previewImg = $("#preview-img");
const previewCaption = $("#preview-caption");
const seesImg = $("#sees-img");
const seesCaption = $("#sees-caption");
const primaryEl = $("#primary");
const rankList = $("#rank-list");
const hintFile = $("#hint-file");
const toast = $("#toast");
const themeToggle = $("#theme-toggle");
const brandIcon = $("#brand-icon");
const uploadCenterCrop = $("#upload-center-crop");
const uploadCropFrac = $("#upload-crop-frac");
const uploadCropFracVal = $("#upload-crop-frac-val");
const panelUpload = $("#panel-upload");
const panelLive = $("#panel-live");
const liveVideo = $("#live-video");
const liveOverlay = $("#live-overlay");
const liveBoxes = $("#live-boxes");
const btnLiveStart = $("#btn-live-start");
const btnLiveStop = $("#btn-live-stop");
const liveCenterCrop = $("#live-center-crop");
const liveADASDetect = $("#live-adas-detect");
const detConf = $("#det-conf");
const detConfVal = $("#det-conf-val");
const liveCropFrac = $("#live-crop-frac");
const liveCropFracVal = $("#live-crop-frac-val");
const liveFps = $("#live-fps");
const catalogImg = $("#catalog-img");
const catalogFallback = $("#catalog-fallback");
const catalogCaption = $("#catalog-caption");

let liveTimer = null;
let liveStream = null;
let liveLayoutObserver = null;
let lastInfer = 0;
let emaTop = null;
let modelReady = false;
let lastDets = [];
let lastTop = null;

function showToast(msg, isErr = false) {
  toast.textContent = msg;
  toast.classList.toggle("err", isErr);
  toast.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => toast.classList.add("hidden"), 4500);
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function applyTheme(theme) {
  const t = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem("theme", t);
  } catch {
    /* ignore */
  }
}

function initTheme() {
  let t = "dark";
  try {
    t = localStorage.getItem("theme") || t;
  } catch {
    /* ignore */
  }
  if (!t || (t !== "dark" && t !== "light")) {
    t = window.matchMedia?.("(prefers-color-scheme: light)")?.matches ? "light" : "dark";
  }
  applyTheme(t);
  themeToggle?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    applyTheme(next);
  });
}

async function refreshStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    if (s.model_loaded) {
      modelReady = true;
      const bits = [
        "Model ready",
        s.device,
        s.architecture,
        `${s.img_size}px`,
        typeof s.catalog_images === "number"
          ? `catalog ${s.catalog_images}/43${s.catalog_complete ? "" : " · run build_sign_catalog"}`
          : "",
      ].filter(Boolean);
      if (pill) {
        pill.textContent = bits.join(" · ");
        pill.className = "pill pill-ok";
      }
      banner.classList.add("hidden");
      btnLiveStart.disabled = false;
    } else {
      modelReady = false;
      if (pill) {
        pill.textContent = "No checkpoint loaded";
        pill.className = "pill pill-muted";
      }
      banner.classList.remove("hidden");
      banner.textContent = `Train a model first, then restart the server. Expected checkpoint: ${s.checkpoint}`;
      btnLiveStart.disabled = true;
    }
  } catch {
    modelReady = false;
    if (pill) {
      pill.textContent = "API unreachable";
      pill.className = "pill pill-muted";
    }
    btnLiveStart.disabled = true;
  }
}

function setBrandFor(top, kind) {
  if (!brandIcon) return;
  if (kind === "traffic_light") {
    // simple emoji-like svg as data url
    const color =
      top === "red" ? "%23ff4d5e" : top === "green" ? "%2336e6a8" : top === "yellow" ? "%23ffb84d" : "%238d9db8";
    const svg = `<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>
      <rect x='18' y='8' width='28' height='48' rx='12' fill='%230a0f18' stroke='%23ffffff22'/>
      <circle cx='32' cy='20' r='7' fill='${color}'/>
      <circle cx='32' cy='32' r='7' fill='%23222b' opacity='0.55'/>
      <circle cx='32' cy='44' r='7' fill='%23222b' opacity='0.55'/>
    </svg>`;
    brandIcon.src = `data:image/svg+xml,${svg}`;
    brandIcon.classList.remove("hidden");
    brandIcon.alt = `traffic light: ${top}`;
    return;
  }
  if (top?.class_id != null) {
    brandIcon.src = `/api/catalog/${top.class_id}.png?t=${Date.now()}`;
    brandIcon.classList.remove("hidden");
    brandIcon.alt = top?.name ? `sign: ${top.name}` : "sign";
    return;
  }
  brandIcon.classList.add("hidden");
  brandIcon.removeAttribute("src");
}

function renderPrimary(top, meta) {
  primaryEl.classList.remove("is-muted");
  const raw = top.probability ?? 0;
  const p = emaTop == null ? raw : emaTop * 0.62 + raw * 0.38;
  emaTop = p;
  const pct = Math.round(p * 1000) / 10;
  const arch = meta?.architecture ?? "model";
  primaryEl.innerHTML = `
    <div class="ring" style="--p:${p}"><span>${pct}%</span></div>
    <div class="primary-copy">
      <div class="label">Best match</div>
      <p class="name">${escapeHtml(top.name)}</p>
      <div class="badges">
        <span class="badge">class ${top.class_id}</span>
        <span class="badge">${escapeHtml(arch)}</span>
        <span class="badge">softmax · 43 classes</span>
      </div>
    </div>
  `;
}

function renderPrimaryMuted(title, detail, metaLine) {
  emaTop = null;
  primaryEl.classList.add("is-muted");
  const arch = metaLine ?? "";
  primaryEl.innerHTML = `
    <div class="ring" style="--p:0"><span>—</span></div>
    <div class="primary-copy">
      <div class="label">Status</div>
      <p class="name">${escapeHtml(title)}</p>
      <div class="badges">
        <span class="badge">${escapeHtml(detail)}</span>
        ${arch ? `<span class="badge">${escapeHtml(arch)}</span>` : ""}
      </div>
    </div>
  `;
}

function renderRanks(rows, bestProb) {
  rankList.innerHTML = "";
  const denom = Math.max(bestProb, 1e-6);
  for (const row of rows) {
    const li = document.createElement("li");
    li.className = "rank-row";
    const w = row.probability / denom;
    li.innerHTML = `
      <div class="rank-num">${row.rank}</div>
      <div class="rank-meta">
        <div class="rank-name" title="${escapeHtml(row.name)}">${escapeHtml(row.name)}</div>
        <div class="rank-bar"><i style="--w:${w}"></i></div>
      </div>
      <div class="rank-pct">${(row.probability * 100).toFixed(1)}%</div>
    `;
    rankList.appendChild(li);
  }
}

function setCatalogForClass(classId, isLive) {
  catalogCaption.textContent = "";
  const url = `/api/catalog/${classId}.png`;
  catalogImg.onload = () => {
    catalogImg.classList.remove("hidden");
    catalogFallback.classList.add("hidden");
    catalogFallback.setAttribute("aria-hidden", "true");
    catalogCaption.textContent = "Animated reference thumbnail (from GTSRB training examples).";
  };
  catalogImg.onerror = () => {
    catalogImg.classList.add("hidden");
    catalogImg.removeAttribute("src");
    catalogFallback.classList.remove("hidden");
    catalogFallback.setAttribute("aria-hidden", "false");
    catalogCaption.textContent =
      "Catalog PNGs not found. From the backend folder run: python scripts/build_sign_catalog.py";
  };
  catalogImg.classList.toggle("is-live", Boolean(isLive));
  catalogImg.src = `${url}?t=${Date.now()}`;
}

async function predictBlob(blob, { centerCrop, caption, isLive }) {
  const fd = new FormData();
  fd.append("file", blob, "frame.jpg");
  const cropFrac = isLive ? Number(liveCropFrac?.value ?? 0.55) : Number(uploadCropFrac?.value ?? 0.72);
  const useDetect = Boolean(isLive && liveADASDetect?.checked);
  const q = new URLSearchParams({
    top_k: "5",
    ...(useDetect
      ? {}
      : {
          center_crop: centerCrop ? "true" : "false",
          crop_frac: String(cropFrac),
        }),
  });
  const endpoint = useDetect ? "/api/predict_detect" : "/api/predict";
  const res = await fetch(`${endpoint}?${q}`, { method: "POST", body: fd });
  if (!res.ok) {
    if (res.status === 503) {
      modelReady = false;
    }
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  const data = await res.json();
  results.classList.remove("hidden");
  previewCaption.textContent = caption ?? "";
  if (data.top) {
    renderPrimary(data.top, data);
    renderRanks(data.predictions ?? [], data.top.probability ?? 1);
    setCatalogForClass(data.top.class_id, isLive);
    setBrandFor(data.top, "traffic_sign");
  }
  return data;
}

function videoContainViewportPx(parentEl) {
  if (!liveVideo || !parentEl) return null;
  const vw = liveVideo.videoWidth;
  const vh = liveVideo.videoHeight;
  if (!vw || !vh) return null;
  const el = liveVideo.getBoundingClientRect();
  const scale = Math.min(el.width / vw, el.height / vh);
  const dw = vw * scale;
  const dh = vh * scale;
  const oxInVideo = (el.width - dw) / 2;
  const oyInVideo = (el.height - dh) / 2;
  const pr = parentEl.getBoundingClientRect();
  const ox = el.left - pr.left + oxInVideo;
  const oy = el.top - pr.top + oyInVideo;
  return { dw, dh, ox, oy, vw, vh, prw: pr.width, prh: pr.height };
}

function drawDetections() {
  if (!liveBoxes || !liveVideo) return;
  const parentEl = liveBoxes.parentElement;
  const viewport = videoContainViewportPx(parentEl);
  if (!viewport) return;

  // Canvas spans the stage; video may be letterboxed (object-fit: contain).
  const stageW = viewport.prw;
  const stageH = viewport.prh;
  const dpr = window.devicePixelRatio || 1;
  liveBoxes.width = Math.max(1, Math.round(stageW * dpr));
  liveBoxes.height = Math.max(1, Math.round(stageH * dpr));
  const ctx = liveBoxes.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, stageW, stageH);

  const colors = {
    traffic_light: "rgba(62,232,255,0.95)",
    traffic_sign: "rgba(139,123,255,0.95)",
  };

  for (const det of lastDets || []) {
    const b = det.box;
    const kind = det.kind;
    const x1 = viewport.ox + b.x1 * viewport.dw;
    const y1 = viewport.oy + b.y1 * viewport.dh;
    const x2 = viewport.ox + b.x2 * viewport.dw;
    const y2 = viewport.oy + b.y2 * viewport.dh;
    const w = x2 - x1;
    const h = y2 - y1;
    const stroke = colors[kind] || "rgba(255,255,255,0.85)";

    ctx.lineWidth = 2;
    ctx.strokeStyle = stroke;
    ctx.fillStyle = "rgba(0,0,0,0.35)";
    ctx.beginPath();
    ctx.roundRect(x1, y1, w, h, 10);
    ctx.fill();
    ctx.stroke();

    let label = kind.replace("_", " ");
    if (kind === "traffic_light") {
      const st = det.extra?.state ?? "unknown";
      label = `light ${st}`;
    } else if (kind === "traffic_sign") {
      const top = det.extra?.top;
      const coco = det.extra?.coco_label;
      const detP = typeof b?.confidence === "number" ? ` · det ${(b.confidence * 100).toFixed(0)}%` : "";
      if (top?.name) label = `${top.name}${detP}`;
      else if (coco) label = `${coco}${detP}`;
    }

    ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    const pad = 6;
    const tw = ctx.measureText(label).width;
    const bx = Math.max(6, Math.min(stageW - tw - 2 * pad - 6, x1));
    const by = Math.max(6, y1 - 22);
    ctx.fillStyle = "rgba(8,12,20,0.78)";
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, tw + 2 * pad, 18, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = stroke;
    ctx.fillText(label, bx + pad, by + 13);
  }
}

async function adasFrame(blob) {
  const fd = new FormData();
  fd.append("file", blob, "frame.jpg");
  const conf = Number(detConf?.value ?? 0.18);
  const q = new URLSearchParams({ top_k: "3", det_conf: String(conf), max_det: "50" });
  const res = await fetch(`/api/adas_frame?${q}`, { method: "POST", body: fd });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const j = await res.json();
      detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail ?? j);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return await res.json();
}

function bestSignDetection(dets) {
  let best = null;
  let bestScore = -1;
  for (const d of dets || []) {
    if (d.kind !== "traffic_sign") continue;
    const top = d.extra?.top;
    if (!top) continue;
    const p = typeof top.probability === "number" ? top.probability : 0;
    const detc = typeof d.box?.confidence === "number" ? d.box.confidence : 1;
    const s = p * detc;
    if (s > bestScore) {
      bestScore = s;
      best = d;
    }
  }
  return best;
}

async function runUploadFile(file) {
  if (!modelReady) {
    await refreshStatus();
    if (!modelReady) {
      showToast("Model is not loaded yet. Run: make train (then restart make run).", true);
      return;
    }
  }
  hintFile.textContent = file.name;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.onload = () => URL.revokeObjectURL(url);

  results.classList.remove("hidden");
  renderPrimaryMuted("Running inference…", "Classifying uploaded image", "");
  rankList.innerHTML = "";
  emaTop = null;

  try {
    await predictBlob(file, {
      centerCrop: uploadCenterCrop.checked,
      caption: uploadCenterCrop.checked
        ? `Shown: your image (center-crop=${Number(uploadCropFrac.value).toFixed(2)} on server, then resized).`
        : "Shown: your image (resized to the model input).",
      isLive: false,
    });
  } catch (e) {
    showToast(String(e.message || e), true);
    renderPrimaryMuted("Inference failed", String(e.message || e), "");
  }
}

function setSeesFromImageEl(imgEl, cropRectPx, caption) {
  if (!seesImg) return;
  const w = imgEl.naturalWidth;
  const h = imgEl.naturalHeight;
  if (!w || !h) return;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const { x, y, cw, ch } = cropRectPx;
  canvas.width = Math.max(1, Math.floor(cw));
  canvas.height = Math.max(1, Math.floor(ch));
  ctx.drawImage(imgEl, x, y, cw, ch, 0, 0, canvas.width, canvas.height);
  seesImg.src = canvas.toDataURL("image/jpeg", 0.9);
  seesCaption.textContent = caption || "";
}

function wireModeTabs() {
  $$(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$(".mode-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      const mode = btn.dataset.mode;
      panelUpload.classList.toggle("hidden", mode !== "upload");
      panelLive.classList.toggle("hidden", mode !== "live");
      document.documentElement.dataset.mode = mode || "upload";
    });
  });
}

function wireUpload() {
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f && f.type.startsWith("image/")) void runUploadFile(f);
    else showToast("Please drop an image file.", true);
  });

  fileInput.addEventListener("change", () => {
    const f = fileInput.files?.[0];
    if (f) void runUploadFile(f);
    fileInput.value = "";
  });
}

function stopLive() {
  if (liveTimer) {
    clearInterval(liveTimer);
    liveTimer = null;
  }
  if (liveStream) {
    for (const t of liveStream.getTracks()) t.stop();
    liveStream = null;
  }
  liveVideo.srcObject = null;
  liveOverlay.classList.remove("hidden");
  btnLiveStart.disabled = false;
  btnLiveStop.disabled = true;
  liveFps.textContent = "";
}

async function startLive() {
  stopLive();
  emaTop = null;
  await refreshStatus();
  if (!modelReady) {
    showToast("Model is not loaded yet. Train first (make train), then restart the server.", true);
    return;
  }
  try {
    liveStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
  } catch {
    showToast("Could not access camera (permission or HTTPS).", true);
    return;
  }
  liveVideo.srcObject = liveStream;
  await liveVideo.play();
  liveOverlay.classList.add("hidden");
  btnLiveStart.disabled = true;
  btnLiveStop.disabled = false;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");

  const tick = async () => {
    const now = performance.now();
    if (now - lastInfer < 320) return;
    lastInfer = now;

    const w = liveVideo.videoWidth;
    const h = liveVideo.videoHeight;
    if (!w || !h) return;

    const maxSide = 640;
    const scale = Math.min(1, maxSide / Math.max(w, h));
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    ctx.drawImage(liveVideo, 0, 0, canvas.width, canvas.height);

    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.82));
    if (!blob) return;

    const previewUrl = URL.createObjectURL(blob);
    previewImg.src = previewUrl;
    previewImg.onload = () => URL.revokeObjectURL(previewUrl);

    try {
      if (liveADASDetect?.checked) {
        const adas = await adasFrame(blob);
        lastDets = adas.detections || [];
        drawDetections();
        const firstLight = (lastDets || []).find((d) => d.kind === "traffic_light" && d.extra?.state);
        const bestSign = bestSignDetection(lastDets);
        if (bestSign?.extra?.top) {
          renderPrimary(bestSign.extra.top, { architecture: "resnet18 + yolo crop" });
          renderRanks(bestSign.extra.predictions ?? [], bestSign.extra.top.probability ?? 1);
          setCatalogForClass(bestSign.extra.top.class_id, true);
          setBrandFor(bestSign.extra.top, "traffic_sign");
          lastTop = bestSign.extra.top;
        } else if (firstLight?.extra?.state) {
          renderPrimaryMuted("Traffic light", String(firstLight.extra.state), "heuristic color state");
          rankList.innerHTML = "";
          setBrandFor(firstLight.extra.state, "traffic_light");
        } else if ((lastDets || []).length) {
          renderPrimaryMuted("Detections found", "No confident sign classification", "try lowering detector confidence");
          rankList.innerHTML = "";
          brandIcon?.classList.add("hidden");
        } else {
          renderPrimaryMuted("Scanning…", "No objects above threshold", "adjust detector confidence");
          rankList.innerHTML = "";
          brandIcon?.classList.add("hidden");
        }
        previewCaption.textContent = adas.generic_detector
          ? "Live frame · ADAS demo (generic COCO detector — many crops are not real signs)."
          : "Live frame · ADAS (custom detector weights).";

        // Update sees panel using best detection crop (if any)
        const best = bestSign || firstLight;
        if (best?.box && previewImg?.naturalWidth) {
          const x = best.box.x1 * previewImg.naturalWidth;
          const y = best.box.y1 * previewImg.naturalHeight;
          const x2 = best.box.x2 * previewImg.naturalWidth;
          const y2 = best.box.y2 * previewImg.naturalHeight;
          setSeesFromImageEl(previewImg, { x, y, cw: x2 - x, ch: y2 - y }, "Cropped detection used for decision.");
        }
      } else {
        lastDets = [];
        drawDetections();
        await predictBlob(blob, {
          centerCrop: liveCenterCrop.checked,
          caption: liveCenterCrop.checked
            ? `Live frame (center-crop=${Number(liveCropFrac.value).toFixed(2)} on server, then resized).`
            : "Live frame (resized to model input).",
          isLive: true,
        });

        // Approximate what the model sees (client-side crop for explanation)
        if (liveCenterCrop.checked && previewImg?.naturalWidth) {
          const frac = Number(liveCropFrac.value);
          const w2 = previewImg.naturalWidth;
          const h2 = previewImg.naturalHeight;
          const cw = Math.max(1, Math.floor(w2 * frac));
          const ch = Math.max(1, Math.floor(h2 * frac));
          const x = Math.floor((w2 - cw) / 2);
          const y = Math.floor((h2 - ch) / 2);
          setSeesFromImageEl(previewImg, { x, y, cw, ch }, "Center crop used for classification.");
        }
      }
      liveFps.textContent = `last frame ${canvas.width}×${canvas.height}px`;
    } catch (e) {
      showToast(String(e.message || e), true);
      if (!modelReady || String(e.message || e).toLowerCase().includes("no checkpoint")) {
        stopLive();
        showToast("Live mode stopped: model checkpoint not loaded. Train, then restart server.", true);
      }
    }
  };

  liveTimer = setInterval(() => void tick(), 120);
  void tick();
}

function wireLive() {
  btnLiveStart.addEventListener("click", () => void startLive());
  btnLiveStop.addEventListener("click", () => stopLive());
  window.addEventListener("resize", () => drawDetections());
  liveVideo?.addEventListener("loadedmetadata", () => drawDetections());
  const ro =
    typeof ResizeObserver !== "undefined" && liveVideo?.parentElement
      ? new ResizeObserver(() => drawDetections())
      : null;
  ro?.observe(liveVideo.parentElement);
  window.addEventListener("beforeunload", () => stopLive());
}

wireModeTabs();
wireUpload();
wireLive();
refreshStatus();
initTheme();
document.documentElement.dataset.mode =
  document.querySelector(".mode-btn.is-active")?.dataset?.mode || document.documentElement.dataset.mode || "upload";

function wireSliders() {
  if (uploadCropFrac && uploadCropFracVal) {
    const sync = () => (uploadCropFracVal.textContent = Number(uploadCropFrac.value).toFixed(2));
    uploadCropFrac.addEventListener("input", sync);
    sync();
  }
  if (liveCropFrac && liveCropFracVal) {
    const sync = () => (liveCropFracVal.textContent = Number(liveCropFrac.value).toFixed(2));
    liveCropFrac.addEventListener("input", sync);
    sync();
  }
  if (detConf && detConfVal) {
    const sync = () => (detConfVal.textContent = Number(detConf.value).toFixed(2));
    detConf.addEventListener("input", sync);
    sync();
  }
}

wireSliders();
