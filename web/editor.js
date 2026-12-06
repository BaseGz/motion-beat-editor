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
let pickingStartFrame = 0;
let failureTime = null;
let recoveryHintTime = null;
let autoOrderUncertain = false;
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
  const minimum = usingPlate() ? [10, 10] : [2, 9];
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

function usingPlate() {
  return element("tracking").value !== "bar";
}

function pickingPoint() {
  return element("tracking").value === "plate";
}

function updateControls() {
  element("file").disabled = busy;
  element("play").disabled = !asset;
  seek.disabled = !asset;
  element("set-box").disabled = !asset || busy;
  element("set-box").textContent = pickingPoint()
    ? (pickingBox ? "取消点选" : boxValues() ? "重新点选" : "点选盘心")
    : (pickingBox ? "结束框选" : boxValues() ? "重新框选" : "在画面框选");
  element("set-start").disabled = !asset || busy || pickingBox;
  element("locate").disabled = busy;
  element("tracking").disabled = busy;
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
    const scope = trackStartFrame === 0 ? "推举从这里计数。" : "只计从这里开始的完整可见推举。";
    start.textContent = `跟踪起点 ${timecode(asset.frame_times[trackStartFrame])}，${scope}`;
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
  autoOrderUncertain = selectedOrderUncertain = false;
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
  const box = usingPlate() ? boxValues() : null;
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
  // 用户只选盘心；程序按画面尺寸取附近纹理，小框不需要手工拖出来。
  const ratio = Math.min(asset.width / 1206, asset.height / 878);
  const width = Math.min(asset.width, Math.max(10, Math.round(72 * ratio)));
  const height = Math.min(asset.height, Math.max(10, Math.round(88 * ratio)));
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
  if (pickingPoint()) return "点一下左侧当前画面里的盘心。";
  if (usingPlate()) return "在左侧当前画面用小框圈住盘心及附近纹理。";
  return "在左侧当前画面框住杆身的完整上下活动范围。";
}

const occlusionNotice = "遮挡使原片序号未核实。可直接导出当前候选。";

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
      notice("请点击视频画面里的盘心。", true);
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
function applyTrackingBox(box, startFrame = pickingStartFrame) {
  if (!boxValues(box)) {
    setPicking(false);
    notice("跟踪框太小，之前的选择已保留。可以点击框选按钮重试。", true);
    return;
  }
  boxInputs.forEach((field, index) => { field.value = box[index]; });
  trackStartFrame = startFrame;
  setPicking(false);
  clearEventSelection();
  notice(pickingPoint() ? "盘心已选好，可以定位动作。" : "跟踪框已选好，可以定位动作。");
}

boxLayer.addEventListener("pointerup", (event) => {
  if (dragStart) applyTrackingBox(dragBox(sourcePoint(event)));
});
boxLayer.addEventListener("pointercancel", () => setPicking(false));
original.addEventListener("seeked", () => drawBox());
new ResizeObserver(() => drawBox()).observe(monitor);
boxInputs.forEach((field) => field.addEventListener("input", () => {
  clearEventSelection();
  drawBox();
}));
element("tracking").addEventListener("change", () => {
  boxInputs.forEach((field) => { field.value = ""; });
  clearEventSelection();
  setPicking(false);
  if (asset) notice(selectionHint());
});

element("jump-to-loss").addEventListener("click", () => {
  seekOriginal(failureTime);
  notice("拖到一帧能看清杠铃片的画面，再点「从当前帧选起点」。");
});

element("review-recovery").addEventListener("click", () => {
  beginTargetSelection(closestFrame(recoveryHintTime));
});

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
    asset = await post("/videos", form);
    selectedTime = autoTime = null;
    trackPoints = null;
    trackStartFrame = pickingStartFrame = 0;
    failureTime = recoveryHintTime = null;
    autoOrderUncertain = selectedOrderUncertain = false;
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
    notice(usingPlate() ? "点「定位动作」自动选择初始盘心，也可以手动选择。" : "选好杆身活动区域后，点「定位动作」。");
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy = false;
    target.value = "";
    updateControls();
  }
});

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
  const autoPick = !box && usingPlate() && trackStartFrame === 0;
  if (!box && !autoPick) {
    beginTargetSelection();
    return;
  }
  const rep = element("rep").valueAsNumber;
  if (!Number.isInteger(rep) || rep < 1) {
    notice("推举次数请输入大于等于 1 的整数。", true);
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
  try {
    if (autoPick) {
      notice("正在寻找可稳定跟踪的盘心…");
      try {
        const seed = await post("/tracking/auto-seed", { video_id: asset.video_id });
        box = seed.box;
        applyTrackingBox(box, seed.start_frame);
      } catch (error) {
        beginTargetSelection();
        notice(`${error.message} 如果开头看不清，请拖到清楚的画面，再点「从当前帧选起点」。`);
        return;
      }
    }
    notice("正在逐帧定位推举…");
    const result = await post("/events/query", {
      video_id: asset.video_id, rep, tracking: usingPlate() ? "plate" : "bar",
      box, start_frame: trackStartFrame, ...margins,
    });
    trackPoints = result.track_points ?? null;
    failureTime = result.interrupted_at_seconds ?? null;
    recoveryHintTime = result.recovery_hint_seconds ?? null;
    // 接口用这个字段标记遮挡后的序号不确定，当前预览区间仍可直接导出。
    autoOrderUncertain = Boolean(result.requires_confirmation);
    autoTime = asset.frame_times[result.frame_index];
    element("auto-time").textContent = timecode(autoTime);
    chooseFrame(result.frame_index, autoOrderUncertain);
    const recovery = result.occlusions?.length ? `已找回杠铃片，确认了 ${result.available_repetitions} 次可见推举。` : "";
    const interruption = failureTime === null ? "" : ` ${timecode(failureTime)} 处跟丢，可以重新选择。`;
    const designation = trackStartFrame > 0 ? "可见推举" : "";
    const selection = autoOrderUncertain
      ? `已预览第 ${result.rep} 个可见候选 ${timecode(autoTime)}。${occlusionNotice}`
      : `找到 ${result.available_repetitions} 次候选。已跳到第 ${result.rep} 次${designation}，自动选点 ${timecode(autoTime)}。`;
    const seedNotice = autoPick ? `已自动选盘心，起点 ${timecode(asset.frame_times[trackStartFrame])}。` : "";
    notice(`${seedNotice}${recovery}${selection}${interruption}`);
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
  chooseFrame(closestFrame(autoTime), autoOrderUncertain);
  if (autoOrderUncertain) notice(`已恢复遮挡后的候选。${occlusionNotice}`);
  else notice(`已恢复自动选点 ${timecode(autoTime)}。`);
});
element("previous-frame").addEventListener("click", () => chooseFrame(closestFrame(selectedTime ?? original.currentTime) - 1, selectedOrderUncertain));
element("next-frame").addEventListener("click", () => chooseFrame(closestFrame(selectedTime ?? original.currentTime) + 1, selectedOrderUncertain));
anchorInput.addEventListener("change", () => {
  if (Number.isFinite(anchorInput.valueAsNumber)) chooseFrame(closestFrame(anchorInput.valueAsNumber), selectedOrderUncertain);
  else { selectedTime = null; refreshRange(); }
});
for (const id of ["before", "after"]) element(id).addEventListener("input", refreshRange);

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
