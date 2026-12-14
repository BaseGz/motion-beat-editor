const element = (id) => document.getElementById(id);
const original = element("original");
const preview = element("preview");
const monitor = element("monitor");
const boxLayer = element("box-layer");
const boxOutline = element("box-outline");
const markerPoint = element("track-point");
const anchorInput = element("anchor");
const seek = element("seek");
const boxInputs = ["box-x", "box-y", "box-w", "box-h"].map(element);
const download = element("download");

let asset;
let autoTime = null;
let trackPoints = null;
let trackStartFrame = 0;
let automaticTarget = null;
let automaticLateStart = false;
let pickingStartFrame = 0;
let failureTime = null;
let recoveryHintTime = null;
let autoOrderNotice = "";
let selectedOrderUncertain = false;
let selectedTime = null;
let selectedRange = null;
let busy = false;
let pickingBox = false;
let dragStart = null;
let playbackTickId = null;
let sourceWaiting = false;

function notice(message, error = false) {
  const status = element("status");
  status.textContent = message;
  status.dataset.error = String(error);
}

function timecode(seconds) {
  const milliseconds = Math.round(Math.max(0, seconds) * 1000);
  const minutes = String(Math.floor(milliseconds / 60000)).padStart(2, "0");
  const rest = ((milliseconds % 60000) / 1000).toFixed(3).padStart(6, "0");
  return `${minutes}:${rest}`;
}

function boxValues(box = boxInputs.map((field) => field.valueAsNumber)) {
  const [x, y, w, h] = box;
  const minimum = usingTemplate() ? [10, 10] : [2, 9];
  if (asset && box.every(Number.isInteger) && x >= 0 && y >= 0
      && w >= minimum[0] && h >= minimum[1] && x + w <= asset.width && y + h <= asset.height) return box;
  return null;
}

function windowsAround() {
  return {
    before_seconds: element("before").valueAsNumber,
    after_seconds: element("after").valueAsNumber,
  };
}

function marginsValid(margins) {
  const values = Object.values(margins);
  return values.every((n) => Number.isFinite(n) && n >= 0) && values.some((n) => n > 0);
}

function usingTemplate() {
  return element("tracking").value !== "bar";
}

function usingShaft() {
  return element("tracking").value === "shaft" || (element("tracking").value === "auto" && ["shaft", "sleeve"].includes(automaticTarget));
}

function usingFeatures() {
  return element("tracking").value === "feature" || (element("tracking").value === "auto" && automaticTarget === "feature");
}

function pickingPoint() {
  return (["plate", "auto"].includes(element("tracking").value) || usingShaft()) && !usingFeatures();
}

function updateControls() {
  for (const button of element("answers").children) button.disabled = busy || pickingBox;
  element("send-command").disabled = busy || !asset || pickingBox;
  element("command").disabled = busy;
  element("file").disabled = busy;
  element("play").disabled = !asset;
  seek.disabled = !asset;
  element("set-box").disabled = !asset || busy;
  element("set-box").textContent = pickingPoint()
    ? (pickingBox ? "取消点选" : boxValues() ? "重新点选" : usingShaft() ? "点选杆端" : "点选盘心")
    : (pickingBox ? "结束框选" : boxValues() ? "重新框选" : "在画面框选");
  element("set-start").disabled = !asset || busy || pickingBox;
  element("locate").disabled = busy;
  element("tracking").disabled = busy;
  element("model-assist").disabled = busy || element("tracking").value !== "auto";
  element("rep").disabled = busy;
  boxInputs.forEach((field) => { field.disabled = busy; });
  const exportButton = element("export");
  exportButton.disabled = !selectedRange || busy;
  exportButton.textContent = selectedRange && selectedOrderUncertain ? "导出候选 MP4" : "导出 MP4";
  for (const id of ["anchor", "use-frame", "previous-frame", "next-frame", "before", "after"]) {
    element(id).disabled = !asset || busy;
  }
  element("reset-anchor").disabled = autoTime === null || busy;
  element("jump-to-loss").disabled = busy;
  element("jump-to-loss").hidden = failureTime === null;
  element("review-recovery").disabled = busy || pickingBox;
  element("review-recovery").hidden = recoveryHintTime === null;
  const start = element("tracking-start");
  start.hidden = !boxValues();
  if (!start.hidden) {
    const scope = automaticLateStart ? "前段动作未核实，只统计此后的可见动作。"
      : trackStartFrame === 0 ? "动作从这里计数。" : "只计从这里开始的完整可见动作。";
    const targetName = { sleeve: "杆端轴套", feature: "局部特征", shaft: "杆端", plate: "盘心" };
    const target = automaticTarget ? `自动选择了${targetName[automaticTarget]}。` : "";
    start.textContent = `${target}跟踪起点 ${timecode(asset.frame_times[trackStartFrame])}，${scope}`;
  }
}

async function post(path, body) {
  const form = body instanceof FormData;
  const options = form ? { method: "POST", body } : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("暂时连不上本地编辑器，请确认本地服务已启动后重试。");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || data === null) {
    const fallback = response.status >= 500 ? "本地编辑器处理失败，请刷新后重试。" : "请检查输入参数后再试。";
    const detail = data?.detail;
    const error = new Error(typeof detail === "string" ? detail : detail?.message ?? fallback);
    error.failureTime = detail?.failure_time_seconds ?? null;
    error.recoveryHintTime = detail?.recovery_hint_seconds ?? null;
    throw error;
  }
  return data;
}

function closestFrame(time) {
  const frames = asset.frame_times;
  let low = 0;
  let high = frames.length - 1;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (frames[middle] < time) low = middle + 1;
    else high = middle;
  }
  if (low > 0 && time - frames[low - 1] < frames[low] - time) return low - 1;
  return low;
}

function seekOriginal(seconds) {
  if (pickingBox) setPicking(false);
  original.pause();
  original.currentTime = seconds;
  syncPlayback(true);
}

function chooseFrame(index, orderUncertain = false) {
  const frames = asset.frame_times;
  selectedTime = frames[Math.max(0, Math.min(frames.length - 1, index))];
  selectedOrderUncertain = orderUncertain;
  anchorInput.value = selectedTime.toFixed(6);
  refreshRange();
  seekOriginal(selectedTime);
}

function refreshRange() {
  const margins = windowsAround();
  selectedRange = null;
  if (asset && selectedTime !== null && marginsValid(margins)) {
    const start = Math.max(0, selectedTime - margins.before_seconds);
    const end = Math.min(asset.duration_seconds, selectedTime + margins.after_seconds);
    if (end > start) selectedRange = { start, end };
  }
  const band = element("clip-band");
  const marker = element("event-mark");
  band.hidden = marker.hidden = download.hidden = true;
  element("clip-range").textContent = "—";
  element("preview-empty").hidden = Boolean(selectedRange);
  preview.hidden = !selectedRange;
  element("preview-status").textContent = "等待选点";
  if (selectedRange) {
    const { start, end } = selectedRange;
    const duration = asset.duration_seconds;
    band.hidden = marker.hidden = false;
    band.style.left = `${100 * start / duration}%`;
    band.style.width = `${100 * (end - start) / duration}%`;
    marker.style.left = `${100 * selectedTime / duration}%`;
    element("clip-range").textContent = `${timecode(start)} – ${timecode(end)}`;
  }
  updateControls();
  syncPlayback(true);
}

function clearEventSelection() {
  autoTime = selectedTime = null;
  trackPoints = null;
  failureTime = recoveryHintTime = null;
  autoOrderNotice = "";
  selectedOrderUncertain = false;
  element("auto-time").textContent = "—";
  anchorInput.value = "";
  refreshRange();
}

function syncPlayback(force = false) {
  const now = original.currentTime;
  const display = timecode(now);
  element("original-time").textContent = display;
  element("transport-time").textContent = display;
  if (asset) seek.value = now;
  drawTrackingPoint(now);
  if (!selectedRange || !preview.readyState) {
    preview.pause();
    return;
  }

  // 左侧是主时钟。右侧只在区间内跟播，区间外停在首帧或末帧。
  const { start, end } = selectedRange;
  const isInside = now >= start && now < end;
  const isPlaying = isInside && !original.paused && !original.seeking && !sourceWaiting;
  const target = Math.max(start, Math.min(now, Math.max(start, end - 0.001)));
  element("preview-status").textContent = now < start ? "等待截取起点" : now >= end ? "片段已结束" :
    isPlaying ? "同步播放中" : "已暂停";
  if (!isPlaying) preview.pause();

  const tolerance = isPlaying ? 0.08 : 0.002;
  if ((force || !preview.seeking) && Math.abs(preview.currentTime - target) > tolerance) {
    preview.currentTime = target;
  }
  if (isPlaying && preview.paused && !preview.seeking) preview.play().catch(() => {});
}

function playbackTick() {
  syncPlayback();
  playbackTickId = original.paused || original.ended ? null : requestAnimationFrame(playbackTick);
}

original.addEventListener("play", () => {
  element("play").textContent = "暂停原片";
  drawBox();
  if (playbackTickId === null) playbackTickId = requestAnimationFrame(playbackTick);
});
original.addEventListener("pause", () => {
  element("play").textContent = "播放原片";
  drawBox();
  syncPlayback(true);
});
original.addEventListener("waiting", () => { sourceWaiting = true; syncPlayback(); });
original.addEventListener("playing", () => { sourceWaiting = false; syncPlayback(true); });
original.addEventListener("seeking", () => syncPlayback());
original.addEventListener("seeked", () => syncPlayback(true));
original.addEventListener("loadeddata", () => syncPlayback(true));
preview.addEventListener("loadeddata", () => syncPlayback(true));

element("play").addEventListener("click", () => {
  setPicking(false);
  if (original.paused) {
    original.play().catch(() => notice("浏览器无法播放该视频，请重新导入。", true));
  } else original.pause();
});
seek.addEventListener("input", () => seekOriginal(seek.valueAsNumber));

function videoBounds() {
  const { width, height } = monitor.getBoundingClientRect();
  const scale = Math.min(width / asset.width, height / asset.height);
  return { scale, insetX: (width - asset.width * scale) / 2, insetY: (height - asset.height * scale) / 2 };
}

function drawBox(box = boxValues()) {
  drawTrackingPoint(original.currentTime);
  if (!asset || !box || pickingPoint()) {
    boxOutline.hidden = true;
    return;
  }
  const { scale, insetX, insetY } = videoBounds();
  const [x, y, w, h] = box;
  Object.assign(boxOutline.style, {
    left: `${insetX + x * scale}px`, top: `${insetY + y * scale}px`,
    width: `${w * scale}px`, height: `${h * scale}px`,
  });
  boxOutline.hidden = !pickingBox && (!original.paused || closestFrame(original.currentTime) !== trackStartFrame);
}

function drawTrackingPoint(time) {
  const box = usingTemplate() ? boxValues() : null;
  const offset = box ? closestFrame(time) - trackStartFrame : -1;
  const point = trackPoints?.[offset] ?? (!trackPoints && box && offset === 0 && pickingPoint()
    ? [box[0] + box[2] / 2, box[1] + box[3] / 2] : null);
  if (!point) {
    markerPoint.hidden = true;
    return;
  }
  const [x, y] = point;
  const { scale, insetX, insetY } = videoBounds();
  markerPoint.style.left = `${insetX + x * scale}px`;
  markerPoint.style.top = `${insetY + y * scale}px`;
  markerPoint.hidden = false;
}

function setPicking(active) {
  pickingBox = active;
  boxLayer.classList.toggle("active", active);
  if (!active) dragStart = null;
  updateControls();
  drawBox();
}

function sourcePoint(event, clamp = true) {
  const rect = monitor.getBoundingClientRect();
  const { scale, insetX, insetY } = videoBounds();
  // 先扣掉播放器黑边，再把鼠标位置换回原片像素坐标。
  const x = (event.clientX - rect.left - insetX) / scale;
  const y = (event.clientY - rect.top - insetY) / scale;
  if (!clamp && (x < 0 || x >= asset.width || y < 0 || y >= asset.height)) return null;
  return [
    Math.round(Math.max(0, Math.min(asset.width, x))),
    Math.round(Math.max(0, Math.min(asset.height, y))),
  ];
}

function boxAroundPoint([x, y]) {
  // 杆端框更小，减少把背景和握杆的手一起纳入模板。
  const ratio = Math.min(asset.width / 1206, asset.height / 878);
  const width = Math.min(asset.width, Math.max(10, Math.round((usingShaft() ? 29 : 72) * ratio)));
  const height = Math.min(asset.height, Math.max(10, Math.round((usingShaft() ? 29 : 88) * ratio)));
  const left = Math.min(asset.width - width, Math.max(0, Math.round(x - width / 2)));
  const top = Math.min(asset.height - height, Math.max(0, Math.round(y - height / 2)));
  return [left, top, width, height];
}

function dragBox(end) {
  const [x, y] = dragStart;
  return [Math.min(x, end[0]), Math.min(y, end[1]), Math.abs(x - end[0]), Math.abs(y - end[1])];
}

function beginTargetSelection(frame = trackStartFrame) {
  // 普通重选沿用计数起点，只有主动选择新起点时才取当前播放帧。
  pickingStartFrame = frame;
  seekOriginal(asset.frame_times[pickingStartFrame]);
  setPicking(true);
  notice(`起点 ${timecode(asset.frame_times[pickingStartFrame])}。${selectionHint()}`);
}

function selectionHint() {
  if (usingFeatures()) return "框住随杠铃移动的一小块清楚纹理，如盘片开孔或轴套边缘。";
  if (usingShaft()) return "点选一侧清楚、有纹理的杆端。取杠后再选起点可跳过准备动作。";
  if (pickingPoint()) return "点一下左侧当前画面里的盘心。";
  if (usingTemplate()) return "在左侧当前画面用小框圈住盘心及附近纹理。";
  return "在左侧当前画面框住杆身的完整上下活动范围。";
}

const occlusionNotice = "遮挡使原片序号未核实。可直接导出当前候选。";
const lateStartNotice = "从中途开始跟踪，前段动作未核实。可直接导出当前候选。";

element("set-box").addEventListener("click", () => {
  if (pickingBox) setPicking(false);
  else beginTargetSelection();
});
element("set-start").addEventListener("click", () => beginTargetSelection(closestFrame(original.currentTime)));
boxLayer.addEventListener("pointerdown", (event) => {
  if (!pickingBox || busy) return;
  if (original.seeking || original.readyState < 2) {
    notice("等左侧画面停稳后，再选择跟踪位置。");
    return;
  }
  if (pickingPoint()) {
    const point = sourcePoint(event, false);
    if (!point) {
      notice(usingShaft() ? "请点击视频画面里的杆端。" : "请点击视频画面里的盘心。", true);
      return;
    }
    applyTrackingBox(boxAroundPoint(point));
    return;
  }
  dragStart = sourcePoint(event);
  boxLayer.setPointerCapture(event.pointerId);
});
boxLayer.addEventListener("pointermove", (event) => {
  if (dragStart) drawBox(dragBox(sourcePoint(event)));
});
function applyTrackingBox(box, startFrame = pickingStartFrame, automatic = false) {
  if (!boxValues(box)) {
    setPicking(false);
    notice("跟踪框太小，之前的选择已保留。可以点击框选按钮重试。", true);
    return;
  }
  boxInputs.forEach((field, index) => { field.value = box[index]; });
  if (!automatic && element("tracking").value === "auto") {
    element("tracking").value = usingFeatures() ? "feature" : usingShaft() ? "shaft" : "plate";
    automaticTarget = null;
  }
  // 在同一帧重选盘心时，前段动作仍然没有核实。
  automaticLateStart = startFrame > 0 && (automatic || (startFrame === trackStartFrame && automaticLateStart));
  trackStartFrame = startFrame;
  setPicking(false);
  clearEventSelection();
  const target = usingShaft() ? "杆端" : pickingPoint() ? "盘心" : "跟踪框";
  notice(`${target}已选好，可以定位动作。`);
}

boxLayer.addEventListener("pointerup", (event) => {
  if (dragStart) applyTrackingBox(dragBox(sourcePoint(event)));
});
boxLayer.addEventListener("pointercancel", () => setPicking(false));
original.addEventListener("seeked", () => drawBox());
new ResizeObserver(() => drawBox()).observe(monitor);
boxInputs.forEach((field) => field.addEventListener("input", () => {
  // 手改坐标后按新杆端跟踪，不能复用原轴套的整段轨迹。
  if (automaticTarget === "sleeve") {
    automaticTarget = null;
    element("tracking").value = "shaft";
  }
  clearEventSelection();
  drawBox();
}));
element("tracking").addEventListener("change", () => {
  automaticTarget = null;
  if (element("tracking").value === "auto") {
    trackStartFrame = 0;
    automaticLateStart = false;
  }
  boxInputs.forEach((field) => { field.value = ""; });
  clearEventSelection();
  setPicking(false);
  if (asset) notice(element("tracking").value === "auto" ? "点「定位动作」自动选择盘心或杆端。" : selectionHint());
});

element("model-assist").addEventListener("change", () => {
  element("tracking").dispatchEvent(new Event("change"));
  if (asset && element("model-assist").checked) notice("点「定位动作」，由视觉模型复核候选是否随真实杠铃移动。");
});

element("jump-to-loss").addEventListener("click", () => {
  seekOriginal(failureTime);
  const target = usingShaft() ? "杆端" : "杠铃片";
  notice(`拖到一帧能看清${target}的画面，再点「从当前帧选起点」。`);
});

element("review-recovery").addEventListener("click", () => {
  beginTargetSelection(closestFrame(recoveryHintTime));
});

function openVideo(video) {
    asset = video;
    element("before").value = element("after").value = "2";
    element("rep").value = "3";
    element("tracking").value = "auto";
    element("command").value = "";
    resetVideo();
}

element("file").addEventListener("change", async ({ target }) => {
  const file = target.files[0];
  if (!file) return;
  original.pause();
  const form = new FormData();
  form.append("file", file);
  busy = true;
  updateControls();
  notice("正在导入并生成本地预览…");
  try {
    openVideo(await post("/videos", form));
    sessionStorage.setItem("editorVideo", asset.video_id);
    notice("可输入剪辑指令，或点「定位动作」自动选择盘心或杆端。");
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    target.value = "";
    updateControls();
  }
});

function resetVideo() {
    showQuestion(null);
    element("records").replaceChildren();
    element("command-log").hidden = true;
    element("model-assist").checked = false;
    automaticTarget = null;
    selectedTime = autoTime = null;
    trackPoints = null;
    trackStartFrame = pickingStartFrame = 0;
    automaticLateStart = false;
    failureTime = recoveryHintTime = null;
    autoOrderNotice = "";
    selectedOrderUncertain = false;
    sourceWaiting = false;
    boxInputs.forEach((field) => { field.value = ""; });
    setPicking(false);
    element("file-name").textContent = asset.name;
    element("file-detail").textContent = `${asset.width} × ${asset.height} · ${timecode(asset.duration_seconds)}`;
    element("duration").textContent = timecode(asset.duration_seconds);
    element("original-empty").hidden = true;
    element("auto-time").textContent = "—";
    anchorInput.value = "";
    anchorInput.max = asset.duration_seconds;
    seek.max = asset.duration_seconds;
    original.src = preview.src = asset.preview_url;
    refreshRange();
}

element("locate").addEventListener("click", async () => {
  // 杠铃片初始位置可由本地程序选择，用户已有的选点和新起点直接沿用。
  if (!asset) {
    notice("请先点「导入 MP4」选择视频。", true);
    element("file").focus();
    return;
  }
  if (pickingBox) {
    notice(selectionHint(), true);
    return;
  }
  let box = boxValues();
  const autoPick = !box && usingTemplate() && !usingShaft() && !usingFeatures() && trackStartFrame === 0;
  if (!box && !autoPick) {
    beginTargetSelection();
    return;
  }
  const rep = element("rep").valueAsNumber;
  if (!Number.isInteger(rep) || rep < 1) {
    notice("动作序号请输入大于等于 1 的整数。", true);
    element("rep").focus();
    return;
  }
  const margins = windowsAround();
  if (!marginsValid(margins)) {
    notice("请填写有效的截取时长，前后至少一侧大于 0 秒。", true);
    element("before").focus();
    return;
  }
  original.pause();
  setPicking(false);
  busy = true;
  updateControls();
  let seedStatus = "";
  try {
    if (autoPick) {
      const automatic = element("tracking").value === "auto";
      notice(automatic && element("model-assist").checked ? "正在筛选完整轨迹，再由视觉模型复核选点…"
        : automatic ? "正在比较盘心和杆端的运动轨迹…" : "正在寻找可稳定跟踪的盘心…");
      try {
        const seed = await post("/tracking/auto-seed", {
          video_id: asset.video_id, automatic, model_assist: automatic && element("model-assist").checked,
        });
        if (automatic && !["plate", "shaft", "feature", "sleeve"].includes(seed.tracking)) {
          notice("当前后端未返回自动选择结果。请重启本地服务，再刷新网页。", true);
          return;
        }
        automaticTarget = automatic ? seed.tracking : null;
        const equipment = { plates: "识别为带盘片杠铃。", empty: "识别为空杆。" }[seed.equipment_hint] ?? "";
        seedStatus = seed.model_assisted ? `${equipment}模型已验证跟踪点随真实杠铃移动。` : "";
        box = seed.box;
        applyTrackingBox(box, seed.start_frame, true);
      } catch (error) {
        if (automatic) {
          notice(`${error.message} 可在「跟踪方式」里选盘心或杆端，再点选目标。`, true);
          return;
        }
        beginTargetSelection();
        notice(`${error.message} 如果开头看不清，请拖到清楚的画面，再点「从当前帧选起点」。`);
        return;
      }
    }
    notice("正在逐帧定位动作…");
    const mode = element("tracking").value;
    const tracking = mode === "auto" ? automaticTarget ?? "plate" : mode === "plate-box" ? "plate" : mode;
    const result = await post("/events/query", {
      video_id: asset.video_id, rep, tracking,
      box, start_frame: trackStartFrame, ...margins,
      allow_model_relay: element("tracking").value === "auto" && element("model-assist").checked,
    });
    trackPoints = result.track_points ?? null;
    failureTime = result.interrupted_at_seconds ?? null;
    recoveryHintTime = result.recovery_hint_seconds ?? null;
    // 接口用这个字段标记遮挡后的序号不确定，当前预览区间仍可直接导出。
    autoOrderNotice = automaticLateStart ? lateStartNotice : result.requires_confirmation ? occlusionNotice : "";
    autoTime = asset.frame_times[result.frame_index];
    element("auto-time").textContent = timecode(autoTime);
    chooseFrame(result.frame_index, Boolean(autoOrderNotice));
    const target = usingFeatures() ? "局部特征" : usingShaft() ? "杆端" : "杠铃片";
    const handoff = result.handoff_time_seconds == null ? "" : `${timecode(result.handoff_time_seconds)} 处已切换到同一杠铃的备选点。`;
    const recovery = result.occlusions?.length ? `已找回${target}，确认了 ${result.available_repetitions} 次可见动作。` : "";
    const interruption = failureTime === null ? "" : ` ${timecode(failureTime)} 处跟丢，可以重新选择。`;
    const designation = trackStartFrame > 0 ? "可见动作" : "";
    const selection = autoOrderNotice
      ? `找到 ${result.available_repetitions} 个可见候选。已预览第 ${result.rep} 个 ${timecode(autoTime)}。${autoOrderNotice}`
      : `找到 ${result.available_repetitions} 次候选。已跳到第 ${result.rep} 次${designation}，自动选点 ${timecode(autoTime)}。`;
    const seedNotice = autoPick ? `已自动选${usingFeatures() ? "局部特征" : usingShaft() ? "杆端" : "盘心"}，起点 ${timecode(asset.frame_times[trackStartFrame])}。` : "";
    notice(`${seedStatus}${seedNotice}${handoff}${recovery}${selection}${interruption}`);
  } catch (error) {
    failureTime = error.failureTime ?? null;
    recoveryHintTime = error.recoveryHintTime ?? null;
    notice(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
});

updateControls();

element("use-frame").addEventListener("click", () => {
  const wasCandidate = selectedOrderUncertain;
  chooseFrame(closestFrame(original.currentTime));
  if (wasCandidate) notice(`已手动选定 ${timecode(selectedTime)}，可以导出。`);
});
element("reset-anchor").addEventListener("click", () => {
  chooseFrame(closestFrame(autoTime), Boolean(autoOrderNotice));
  if (autoOrderNotice) notice(`已恢复自动候选。${autoOrderNotice}`);
  else notice(`已恢复自动选点 ${timecode(autoTime)}。`);
});
element("previous-frame").addEventListener("click", () => chooseFrame(closestFrame(selectedTime ?? original.currentTime) - 1, selectedOrderUncertain));
element("next-frame").addEventListener("click", () => chooseFrame(closestFrame(selectedTime ?? original.currentTime) + 1, selectedOrderUncertain));
anchorInput.addEventListener("change", () => {
  if (Number.isFinite(anchorInput.valueAsNumber)) chooseFrame(closestFrame(anchorInput.valueAsNumber), selectedOrderUncertain);
  else { selectedTime = null; refreshRange(); }
});
for (const id of ["before", "after"]) element(id).addEventListener("input", refreshRange);

function showQuestion(pending) {
  element("follow-up").hidden = !pending;
  element("answers").replaceChildren();
  element("command").placeholder = pending ? "输入补充信息，或直接提出新指令" : "截最后一次，前 3 秒后 1 秒";
  if (!pending) return;
  element("question").textContent = pending.question;
  const choices = {
    rep: ["第一次", "最后一次"],
    side: ["前面", "后面"],
    seconds: ["1 秒", "2 秒"],
    window: pending.total ? ["前" + (pending.total / 2) + "秒后" + (pending.total / 2) + "秒"] : ["前2秒后2秒", "前3秒后1秒"],
    intent: pending.export_option ? ["只看一下", "导出当前片段"] : ["分析视频", "预览第一次"],
  };
  for (const answer of [...choices[pending.kind], "取消"]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = answer;
    button.addEventListener("click", () => {
      element("command").value = answer;
      element("command-form").requestSubmit();
    });
    element("answers").append(button);
  }
}

function showRecord(record) {
  const names = { clarify: "追问需求", cancel: "取消操作", analyze_video: "分析视频", preview_clip: "预览片段", export_clip: "导出片段",
    get_analysis: "复用分析", adjust_clip: "调整片段", get_current_selection: "查询选择", set_preferences: "保存偏好" };
  const entry = document.createElement("article");
  const engines = { langgraph: "LangGraph", native: "原生调度", local: "本地规则" };
  entry.textContent = [engines[record.engine], record.text, record.message, record.fallback, record.warning].filter(Boolean).join(" · ");
  for (const call of record.calls) {
    const step = document.createElement("details");
    const title = document.createElement("summary");
    const data = document.createElement("pre");
    title.textContent = (names[call.tool] || call.tool) + (call.error ? " · 未完成" : " · 成功");
    data.textContent = JSON.stringify(call, null, 2);
    step.append(title, data);
    entry.append(step);
  }
  const records = element("records");
  records.prepend(entry);
  records.scrollTop = 0;
  element("log-title").textContent = "工具调用记录（" + records.childElementCount + " 条指令） " +
    record.calls.map(call => names[call.tool] || call.tool).join(" → ");
  element("command-log").hidden = false;
}

element("command-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = element("command").value.trim();
  if (!asset || !text || busy || pickingBox) return;
  const current = selectedRange ? { selected_time_seconds: selectedTime,
    requires_confirmation: selectedOrderUncertain, ...windowsAround() } : null;
  original.pause();
  busy = true;
  updateControls();
  notice("正在理解指令并调用工具…");
  try {
    const result = await post("/commands", { video_id: asset.video_id, text, current });
    showRecord(result);
    if (result.ok && result.preview) applyPreview(result);
    if (result.ok || result.pending) {
      showQuestion(result.pending);
      element("command").value = "";
    }
    const feedback = result.pending ? "请在指令框补充信息，当前预览保持不变。" : result.message;
    notice([feedback, result.fallback, result.warning].filter(Boolean).join(" "), Boolean(result.warning || (!result.ok && !result.pending)));
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
});

function applyPreview(result) {
    const clip = result.preview;
    if (clip.visible_rep) {
      clearEventSelection();
      boxInputs.forEach(field => { field.value = ""; });
      automaticTarget = null;
      trackStartFrame = 0;
      drawBox();
    }
    if (clip) {
      element("before").value = clip.before_seconds;
      element("after").value = clip.after_seconds;
      if (clip.visible_rep) {
        element("rep").value = clip.visible_rep;
        autoTime = clip.selected_time_seconds;
        autoOrderNotice = clip.requires_confirmation ? "原片序号待核对。" : "";
        element("auto-time").textContent = timecode(autoTime);
      }
      chooseFrame(closestFrame(clip.selected_time_seconds), clip.requires_confirmation);
    }
    if (result.export) {
      download.href = result.export.download_url;
      download.hidden = false;
    }
}

async function restoreSession() {
  const id = sessionStorage.getItem("editorVideo");
  if (!id) return;
  busy = true;
  updateControls();
  try {
    const response = await fetch("/videos/" + encodeURIComponent(id) + "/session", { cache: "no-store" });
    if (!response.ok) throw new Error("上次视频无法恢复，请重新导入。");
    const state = await response.json();
    openVideo(state.video);
    if (state.warning) return notice(state.warning, true);
    showQuestion(state.pending);
    state.records.forEach(showRecord);
    if (state.preview) {
      if (!original.readyState) await new Promise((resolve, reject) => {
        original.addEventListener("loadedmetadata", resolve, { once: true });
        original.addEventListener("error", () => reject(new Error("视频加载失败。")), { once: true });
      });
      applyPreview(state);
      notice("已恢复上次预览。" + (state.preview.requires_confirmation ? "原片序号待核对。" : ""));
    } else {
      notice("已恢复视频及指令记录。");
    }
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}
restoreSession();

element("export").addEventListener("click", async () => {
  if (!selectedRange || busy) return;
  const request = { video_id: asset.video_id, selected_time_seconds: selectedTime, ...windowsAround() };
  download.hidden = true;
  busy = true;
  updateControls();
  notice("正在生成 MP4…");
  try {
    const result = await post("/clips", request);
    download.href = result.download_url;
    download.hidden = false;
    notice(`已导出 ${timecode(result.start_seconds)} 至 ${timecode(result.end_seconds)}。`);
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
});
