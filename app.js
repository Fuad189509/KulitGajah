const MODEL_URL = "./model/model.json";
const INPUT_SIZE = 224;
let labels = ["Sehat", "Sakit"];
let modelType = "GraphModel";

const el = {
  modelDot: document.getElementById("modelDot"),
  modelStatus: document.getElementById("modelStatus"),
  reloadModelBtn: document.getElementById("reloadModelBtn"),
  fileInput: document.getElementById("fileInput"),
  openCameraBtn: document.getElementById("openCameraBtn"),
  captureBtn: document.getElementById("captureBtn"),
  closeCameraBtn: document.getElementById("closeCameraBtn"),
  threshold: document.getElementById("threshold"),
  thresholdValue: document.getElementById("thresholdValue"),
  video: document.getElementById("video"),
  canvas: document.getElementById("canvas"),
  image: document.getElementById("image"),
  helperText: document.getElementById("helperText"),
  resultLabel: document.getElementById("resultLabel"),
  resultMeta: document.getElementById("resultMeta"),
  barHealthy: document.getElementById("barHealthy"),
  barSick: document.getElementById("barSick"),
  pctHealthy: document.getElementById("pctHealthy"),
  pctSick: document.getElementById("pctSick"),
  healthyTrainInput: document.getElementById("healthyTrainInput"),
  sickTrainInput: document.getElementById("sickTrainInput"),
  trainBtn: document.getElementById("trainBtn"),
  trainFromDatasetBtn: document.getElementById("trainFromDatasetBtn"),
  saveModelBtn: document.getElementById("saveModelBtn"),
  trainStatus: document.getElementById("trainStatus"),
};

let model = null;
let stream = null;
let predicting = false;
let realtimeEnabled = false;
let realtimeRafId = 0;
let realtimeLastMs = 0;
const REALTIME_INTERVAL_MS = 300;
let forcedBackend = null;

function setModelStatus(state, text) {
  el.modelStatus.textContent = text;
  if (state === "ok") el.modelDot.style.background = "#10b981";
  else if (state === "loading") el.modelDot.style.background = "#f59e0b";
  else el.modelDot.style.background = "#ef4444";
}

function setMediaMode(mode) {
  const show = (node, isShow) => {
    node.style.display = isShow ? "block" : "none";
  };
  show(el.video, mode === "video");
  show(el.canvas, mode === "canvas");
  show(el.image, mode === "image");
}

function stopStream() {
  stopRealtime();
  if (!stream) return;
  for (const track of stream.getTracks()) track.stop();
  stream = null;
}

function stopRealtime() {
  realtimeEnabled = false;
  if (realtimeRafId) cancelAnimationFrame(realtimeRafId);
  realtimeRafId = 0;
}

function startRealtime() {
  stopRealtime();
  realtimeEnabled = true;
  realtimeLastMs = 0;

  const loop = () => {
    if (!realtimeEnabled || !stream) return;
    if (el.video.readyState >= 2) {
      const now = performance.now();
      if (!predicting && now - realtimeLastMs >= REALTIME_INTERVAL_MS) {
        realtimeLastMs = now;
        void predictFrom(el.video, "Kamera (Real-time)");
      }
    }
    realtimeRafId = requestAnimationFrame(loop);
  };

  realtimeRafId = requestAnimationFrame(loop);
}

function setCameraButtons(active) {
  el.captureBtn.disabled = !active;
  el.closeCameraBtn.disabled = !active;
}

async function ensureStableBackend() {
  if (forcedBackend) return;
  const candidates = ["webgl", "cpu"];
  for (const name of candidates) {
    try {
      const ok = await tf.setBackend(name);
      await tf.ready();
      if (ok) {
        forcedBackend = name;
        return;
      }
    } catch {
      continue;
    }
  }
  forcedBackend = tf.getBackend();
}

function errToText(err) {
  if (err instanceof Error) return err.stack || err.message;
  return String(err);
}

function clamp01(x) {
  if (Number.isNaN(x)) return 0;
  return Math.max(0, Math.min(1, x));
}

function fmtPct(p) {
  return `${Math.round(clamp01(p) * 100)}%`;
}

function updateBars(healthy, sick) {
  const h = clamp01(healthy);
  const s = clamp01(sick);
  el.barHealthy.style.width = `${h * 100}%`;
  el.barSick.style.width = `${s * 100}%`;
  el.pctHealthy.textContent = fmtPct(h);
  el.pctSick.textContent = fmtPct(s);
}

function updateResult({ healthy, sick, label, confidence, threshold, ms }) {
  updateBars(healthy, sick);
  el.resultLabel.textContent = label;
  el.resultMeta.textContent = `Keyakinan: ${fmtPct(confidence)} • Ambang: ${threshold.toFixed(
    2
  )} • ${Math.round(ms)} ms`;
}

async function tryLoadLabelsFromMetadata() {
  try {
    const res = await fetch("./model/metadata.json", { cache: "no-store" });
    if (!res.ok) return;
    const meta = await res.json();
    const maybeLabels = Array.isArray(meta?.labels) ? meta.labels : null;
    if (maybeLabels && maybeLabels.length >= 2) labels = maybeLabels.map((x) => String(x));
  } catch {
    return;
  }
}

function updateResultEmpty(text) {
  el.resultLabel.textContent = text;
  el.resultMeta.textContent = "—";
  updateBars(0, 0);
}

function getThreshold() {
  const t = Number(el.threshold.value);
  return Number.isFinite(t) ? t : 0.75;
}

function setThresholdUI() {
  el.thresholdValue.textContent = getThreshold().toFixed(2);
}

function getSourceSize(source) {
  if (source instanceof HTMLVideoElement) return { w: source.videoWidth, h: source.videoHeight };
  if (source instanceof HTMLImageElement) return { w: source.naturalWidth, h: source.naturalHeight };
  if (source instanceof HTMLCanvasElement) return { w: source.width, h: source.height };
  return { w: 0, h: 0 };
}

function drawCenterCropToCanvas(source, targetCanvas, targetSize) {
  const ctx = targetCanvas.getContext("2d", { willReadFrequently: true });
  const { w, h } = getSourceSize(source);
  if (!w || !h) throw new Error("Ukuran gambar tidak valid.");

  const crop = Math.min(w, h);
  const sx = Math.floor((w - crop) / 2);
  const sy = Math.floor((h - crop) / 2);

  targetCanvas.width = targetSize;
  targetCanvas.height = targetSize;
  ctx.clearRect(0, 0, targetSize, targetSize);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, sx, sy, crop, crop, 0, 0, targetSize, targetSize);
}

function makeInputTensorFromSource(source) {
  const off = document.createElement("canvas");
  drawCenterCropToCanvas(source, off, INPUT_SIZE);
  return tf.tidy(() => {
    const x = tf.browser.fromPixels(off).toFloat().div(127.5).sub(1);
    return x.expandDims(0);
  });
}

function makeImageTensorFromSource(source) {
  const off = document.createElement("canvas");
  drawCenterCropToCanvas(source, off, INPUT_SIZE);
  return tf.tidy(() => tf.browser.fromPixels(off).toFloat().div(127.5).sub(1));
}

function buildCnnModel() {
  const m = tf.sequential();
  m.add(
    tf.layers.conv2d({
      inputShape: [INPUT_SIZE, INPUT_SIZE, 3],
      filters: 16,
      kernelSize: 3,
      padding: "same",
      activation: "relu",
    })
  );
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: "same", activation: "relu" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: "same", activation: "relu" }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.flatten());
  m.add(tf.layers.dropout({ rate: 0.25 }));
  m.add(tf.layers.dense({ units: 64, activation: "relu" }));
  m.add(tf.layers.dropout({ rate: 0.2 }));
  m.add(tf.layers.dense({ units: 2, activation: "softmax" }));
  m.compile({
    optimizer: tf.train.adam(0.0005),
    loss: "sparseCategoricalCrossentropy",
    metrics: ["accuracy"],
  });
  return m;
}

async function runModel(inputTensor) {
  if (!model) throw new Error("Model belum dimuat.");
  let y;
  if (typeof model.predict === "function") {
    y = model.predict(inputTensor);
  } else {
    y = await model.executeAsync(inputTensor);
  }
  const out = Array.isArray(y) ? y[0] : y;
  return out;
}

function looksLikeProbabilities(a, b) {
  if (!Number.isFinite(a) || !Number.isFinite(b)) return false;
  if (a < 0 || a > 1 || b < 0 || b > 1) return false;
  const s = a + b;
  return s > 0.98 && s < 1.02;
}

async function predictFrom(source, sourceLabel) {
  if (!model) {
    updateResultEmpty("Model belum siap");
    el.helperText.textContent =
      "Model belum ada. Latih dulu di bagian “Latih Model (Di Browser)” atau taruh model di folder model/.";
    return;
  }
  if (predicting) return;
  predicting = true;

  const t0 = performance.now();
  try {
    const input = makeInputTensorFromSource(source);
    const raw = await runModel(input);
    const flat = tf.tidy(() => raw.reshape([-1]));
    const rawData = await flat.data();
    const a = Number(rawData[0] ?? 0);
    const b = Number(rawData[1] ?? 0);
    if (rawData.length !== 2) throw new Error("Output model harus 2 kelas (Sehat, Sakit).");

    let healthy;
    let sick;
    if (looksLikeProbabilities(a, b)) {
      healthy = a;
      sick = b;
    } else {
      const probs = tf.tidy(() => tf.softmax(flat));
      const probData = await probs.data();
      healthy = Number(probData[0] ?? 0);
      sick = Number(probData[1] ?? 0);
      probs.dispose();
    }

    const maxProb = Math.max(healthy, sick);
    const threshold = getThreshold();

    let label = healthy >= sick ? labels[0] : labels[1];
    if (maxProb < threshold) label = "Tidak yakin";

    const t1 = performance.now();
    updateResult({
      healthy,
      sick,
      label,
      confidence: maxProb,
      threshold,
      ms: t1 - t0,
    });

    el.helperText.textContent = `Sumber: ${sourceLabel}`;
    input.dispose();
    flat.dispose();
    raw.dispose?.();
  } catch (err) {
    updateResultEmpty("Gagal memprediksi");
    el.helperText.textContent = err instanceof Error ? err.message : String(err);
  } finally {
    predicting = false;
  }
}

async function loadModel() {
  try {
    setModelStatus("loading", "Memuat…");
    model?.dispose?.();
    await tryLoadLabelsFromMetadata();
    try {
      model = await tf.loadGraphModel(MODEL_URL, { onProgress: () => {} });
      modelType = "GraphModel";
    } catch {
      model = await tf.loadLayersModel(MODEL_URL);
      modelType = "LayersModel";
    }

    const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3]);
    const out = await runModel(dummy);
    if (Array.isArray(out)) {
      for (const t of out) t.dispose?.();
    } else {
      out.dispose?.();
    }
    dummy.dispose();

    setModelStatus("ok", `Siap (${modelType})`);
    el.saveModelBtn.disabled = true;
    if (stream) startRealtime();
  } catch (err) {
    model = null;
    setModelStatus("err", "Belum ada");
    const msg = err instanceof Error ? err.message : String(err);
    el.helperText.textContent = `Model belum ada di ${MODEL_URL}. Kamu bisa latih di browser. Detail: ${msg}`;
  }
}

function loadImageFromFile(file) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error(`Gagal membaca file: ${file.name}`));
    };
    img.src = url;
  });
}

function parseDirectoryListingToImageUrls(html, baseUrl) {
  const doc = new DOMParser().parseFromString(html, "text/html");
  const anchors = Array.from(doc.querySelectorAll("a[href]"));
  const urls = [];

  for (const a of anchors) {
    const href = a.getAttribute("href") || "";
    if (!href || href === "../") continue;
    const u = new URL(href, baseUrl).href;
    const lower = u.toLowerCase();
    if (lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".png")) urls.push(u);
  }

  return urls;
}

async function listDatasetUrls(folderPath) {
  const url = new URL(folderPath, window.location.href).href;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Tidak bisa akses ${folderPath} (HTTP ${res.status})`);
  const html = await res.text();
  return parseDirectoryListingToImageUrls(html, url);
}

function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Gagal memuat gambar: ${url}`));
    img.src = url;
  });
}

function shuffled(arr) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

async function trainInBrowser() {
  try {
    await ensureStableBackend();
    el.trainBtn.disabled = true;
    el.trainFromDatasetBtn.disabled = true;
    el.saveModelBtn.disabled = true;

    const healthyFiles = Array.from(el.healthyTrainInput.files || []);
    const sickFiles = Array.from(el.sickTrainInput.files || []);
    if (healthyFiles.length < 2 || sickFiles.length < 2) {
      el.trainStatus.textContent = "Status: minimal 2 foto Sehat dan 2 foto Sakit";
      return;
    }
    labels = ["Sehat", "Sakit"];
    el.trainStatus.textContent = "Status: memuat gambar…";

    const xsList = [];
    const ysList = [];

    for (let i = 0; i < healthyFiles.length; i += 1) {
      const img = await loadImageFromFile(healthyFiles[i]);
      xsList.push(makeImageTensorFromSource(img));
      ysList.push(0);
      el.trainStatus.textContent = `Status: memuat Sehat ${i + 1}/${healthyFiles.length}`;
      await tf.nextFrame();
    }

    for (let i = 0; i < sickFiles.length; i += 1) {
      const img = await loadImageFromFile(sickFiles[i]);
      xsList.push(makeImageTensorFromSource(img));
      ysList.push(1);
      el.trainStatus.textContent = `Status: memuat Sakit ${i + 1}/${sickFiles.length}`;
      await tf.nextFrame();
    }

    const xs = tf.stack(xsList);
    const ys = tf.tensor1d(ysList, "float32");
    for (const t of xsList) t.dispose();

    el.trainStatus.textContent = "Status: melatih model…";
    const cnn = buildCnnModel();

    await cnn.fit(xs, ys, {
      epochs: 10,
      batchSize: 8,
      validationSplit: 0.2,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
          const valAcc = Number(logs?.val_acc ?? logs?.val_accuracy ?? 0);
          const loss = Number(logs?.loss ?? 0);
          el.trainStatus.textContent = `Status: epoch ${epoch + 1}/10 • acc ${fmtPct(
            acc
          )} • val ${fmtPct(valAcc)} • loss ${loss.toFixed(4)}`;
          await tf.nextFrame();
        },
      },
    });

    xs.dispose();
    ys.dispose();

    model?.dispose?.();
    model = cnn;
    modelType = "LayersModel";
    setModelStatus("ok", "Siap (LayersModel)");
    el.saveModelBtn.disabled = false;
    el.trainStatus.textContent = "Status: selesai. Klik “Download Model”.";

    if (stream) startRealtime();
  } catch (err) {
    el.trainStatus.textContent = `Status: gagal (${errToText(err)})`;
  } finally {
    el.trainBtn.disabled = false;
    el.trainFromDatasetBtn.disabled = false;
  }
}

async function trainFromDatasetFolder() {
  try {
    await ensureStableBackend();
    el.trainBtn.disabled = true;
    el.trainFromDatasetBtn.disabled = true;
    el.saveModelBtn.disabled = true;
    labels = ["Sehat", "Sakit"];

    el.trainStatus.textContent = "Status: membaca dataset/Sehat dan dataset/Sakit…";
    const sehatUrlsAll = await listDatasetUrls("./dataset/Sehat/");
    const sakitUrlsAll = await listDatasetUrls("./dataset/Sakit/");

    if (sehatUrlsAll.length < 2 || sakitUrlsAll.length < 2) {
      el.trainStatus.textContent = `Status: dataset kurang. Sehat=${sehatUrlsAll.length}, Sakit=${sakitUrlsAll.length}`;
      return;
    }

    const MAX_PER_CLASS = 80;
    const sehatUrls = shuffled(sehatUrlsAll).slice(0, MAX_PER_CLASS);
    const sakitUrls = shuffled(sakitUrlsAll).slice(0, MAX_PER_CLASS);

    el.trainStatus.textContent = `Status: memuat dataset… (Sehat ${sehatUrls.length}, Sakit ${sakitUrls.length})`;

    const xsList = [];
    const ysList = [];

    for (let i = 0; i < sehatUrls.length; i += 1) {
      const img = await loadImageFromUrl(sehatUrls[i]);
      xsList.push(makeImageTensorFromSource(img));
      ysList.push(0);
      el.trainStatus.textContent = `Status: memuat Sehat ${i + 1}/${sehatUrls.length}`;
      await tf.nextFrame();
    }

    for (let i = 0; i < sakitUrls.length; i += 1) {
      const img = await loadImageFromUrl(sakitUrls[i]);
      xsList.push(makeImageTensorFromSource(img));
      ysList.push(1);
      el.trainStatus.textContent = `Status: memuat Sakit ${i + 1}/${sakitUrls.length}`;
      await tf.nextFrame();
    }

    const xs = tf.stack(xsList);
    const ys = tf.tensor1d(ysList, "float32");
    for (const t of xsList) t.dispose();

    el.trainStatus.textContent = "Status: melatih model…";
    const cnn = buildCnnModel();

    await cnn.fit(xs, ys, {
      epochs: 10,
      batchSize: 8,
      validationSplit: 0.2,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          const acc = Number(logs?.acc ?? logs?.accuracy ?? 0);
          const valAcc = Number(logs?.val_acc ?? logs?.val_accuracy ?? 0);
          const loss = Number(logs?.loss ?? 0);
          el.trainStatus.textContent = `Status: epoch ${epoch + 1}/10 • acc ${fmtPct(
            acc
          )} • val ${fmtPct(valAcc)} • loss ${loss.toFixed(4)}`;
          await tf.nextFrame();
        },
      },
    });

    xs.dispose();
    ys.dispose();

    model?.dispose?.();
    model = cnn;
    modelType = "LayersModel";
    setModelStatus("ok", "Siap (LayersModel)");
    el.saveModelBtn.disabled = false;
    el.trainStatus.textContent = "Status: selesai. Klik “Download Model”.";

    if (stream) startRealtime();
  } catch (err) {
    el.trainStatus.textContent = `Status: gagal (${errToText(err)})`;
  } finally {
    el.trainBtn.disabled = false;
    el.trainFromDatasetBtn.disabled = false;
  }
}

async function downloadMetadata() {
  const meta = { labels };
  const blob = new Blob([JSON.stringify(meta, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "metadata.json";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

async function saveTrainedModel() {
  if (!model || typeof model.save !== "function") return;
  await model.save("downloads://model");
  await downloadMetadata();
}

async function openCamera() {
  try {
    stopStream();
    setCameraButtons(false);
    setMediaMode("video");
    el.helperText.textContent = "Meminta akses kamera…";

    const ua = navigator.userAgent || "";
    const isMobile = /Android|iPhone|iPad|iPod/i.test(ua);

    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: isMobile ? "environment" : "user" } },
      audio: false,
    });

    el.video.srcObject = stream;
    await el.video.play();

    setCameraButtons(true);
    if (model) {
      startRealtime();
      el.helperText.textContent = "Kamera aktif. Deteksi berjalan real-time.";
    } else {
      stopRealtime();
      el.helperText.textContent =
        "Kamera aktif, tapi model belum ada. Latih dulu di bagian “Latih Model (Di Browser)” atau taruh model di folder model/.";
    }
  } catch (err) {
    stopStream();
    setCameraButtons(false);
    setMediaMode("image");
    el.helperText.textContent =
      err instanceof Error ? err.message : "Gagal membuka kamera. Pastikan izin kamera diaktifkan.";
  }
}

function captureFrame() {
  if (!stream) return;
  if (el.video.readyState < 2 || !el.video.videoWidth || !el.video.videoHeight) {
    el.helperText.textContent = "Tunggu kamera siap beberapa detik, lalu coba lagi.";
    return;
  }

  stopRealtime();
  const ctx = el.canvas.getContext("2d", { willReadFrequently: true });
  el.canvas.width = el.video.videoWidth;
  el.canvas.height = el.video.videoHeight;
  ctx.drawImage(el.video, 0, 0, el.canvas.width, el.canvas.height);
  setMediaMode("canvas");
  void predictFrom(el.canvas, "Kamera (Snapshot)");

  window.setTimeout(() => {
    if (!stream) return;
    setMediaMode("video");
    if (model) startRealtime();
  }, 1200);
}

function closeCamera() {
  stopStream();
  setCameraButtons(false);
  setMediaMode(el.image.src ? "image" : "canvas");
  el.helperText.textContent = "Kamera ditutup.";
}

function handleFile(file) {
  const type = (file?.type ?? "").toLowerCase();
  if (!type.includes("jpeg") && !type.includes("jpg") && !type.includes("png")) {
    el.helperText.textContent = "Format file tidak didukung. Gunakan JPG atau PNG.";
    return;
  }

  const url = URL.createObjectURL(file);
  el.image.onload = () => {
    setMediaMode("image");
    void predictFrom(el.image, `Upload: ${file.name}`);
    URL.revokeObjectURL(url);
  };
  el.image.src = url;
}

function bindUI() {
  el.reloadModelBtn.addEventListener("click", () => void loadModel());
  el.openCameraBtn.addEventListener("click", () => void openCamera());
  el.captureBtn.addEventListener("click", () => captureFrame());
  el.closeCameraBtn.addEventListener("click", () => closeCamera());
  el.trainBtn.addEventListener("click", () => void trainInBrowser());
  el.trainFromDatasetBtn.addEventListener("click", () => void trainFromDatasetFolder());
  el.saveModelBtn.addEventListener("click", () => void saveTrainedModel());

  el.fileInput.addEventListener("change", (e) => {
    const input = e.currentTarget;
    const file = input?.files?.[0];
    if (!file) return;
    stopStream();
    setCameraButtons(false);
    handleFile(file);
    input.value = "";
  });

  el.threshold.addEventListener("input", () => {
    setThresholdUI();
  });
}

async function main() {
  await ensureStableBackend();
  setThresholdUI();
  bindUI();
  updateResultEmpty("Belum ada prediksi");
  setMediaMode("image");

  if (!("mediaDevices" in navigator) || !navigator.mediaDevices.getUserMedia) {
    el.openCameraBtn.disabled = true;
  }

  await loadModel();

  const mode = new URLSearchParams(window.location.search).get("mode");
  if (mode === "camera") {
    await openCamera();
  }
}

void main();
