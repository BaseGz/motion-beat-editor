"""用编号候选和本地试跟约束视觉模型的选点。"""

import base64
import json
import os
from contextlib import closing
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .auto_plate_seed import bar_axis_candidates, plate_candidates, read_seed_frames, stream_seed_frames
from .camera_motion import CameraMotion, points_in_reference, stabilize_samples
from .probe_bench_alignment import PlateTrackingLost, find_visible_peaks, track_local_features, track_plate
from .tracking_choice import resolve_tracking_choice


class NoMotionCandidate(ValueError):
    """所有候选均未通过本地试跟。"""


def configured_selector():
    key = os.getenv("VISION_TRACKING_API_KEY")
    base = os.getenv("VISION_TRACKING_BASE_URL")
    model = os.getenv("VISION_TRACKING_MODEL")
    if not all((key, base, model)):
        return None

    def select(images, excluded, *, verify=None, candidate_ids=(), equipment="unknown", relay=False):
        equipment_text = {
            "plates": "本地初筛较像有盘片，优先比较清楚的盘心、盘片开孔和轴套。",
            "empty": "本地初筛较像空杆，优先比较清楚且始终可见的杆端和轴套。",
            "unknown": "本地无法确认有无盘片，请按画面判断。",
        }[equipment]
        prompt = (
            '请先找到镜头前景正在训练的人和其握杆的手，沿手里那根真实杠铃向两端看，'
            '从标号框里选一个中心落在同一根杠铃的盘片开孔、盘心、轴套或杆端上的框。'
            '同组画面按时间从左到右排列。选择随杆身同步升降、在不同时间都能辨认且持续可见的点。'
            '优先选轮廓清楚、周围少有固定器材干扰的局部。'
            '跳过镜中倒影、挂在架上的盘片、背景器材及手臂本身。'
            f'{equipment_text}本地类型仅供参考，以画面里训练者正在举的杠铃为准。'
            f'可选编号为 {", ".join(candidate_ids)}。'
            '只输出一个 JSON 对象，candidate_id 填选中的图上编号。'
            '没有能确认属于真实杠铃的候选就返回 {"candidate_id":null}。'
        )
        if verify is not None:
            prompt = (
                f'请复核候选 {verify}。第一张是起点，之后四张是同一候选随时间连续采样的画面。'
                '黄框是程序追踪的区域。沿训练者握住的真实杠铃查看杆身，判断黄框是否落在'
                '与同一根杆身连接的杆端、轴套或盘片上，以及它在后面的连续画面中是否随杆身同步移动。'
                '镜像、裤子、手臂、背景器材均不能作为杠铃上的点。看不清或证据不足填 false。'
                f'只返回 JSON，candidate_id 为 {verify}，'
                'connected_to_bar 和 moves_with_bar 分别填 true 或 false。'
                'bar_equipment 表示真实杠铃的类型，填 plates（带盘片）、empty（空杆）或 unknown（看不清）。'
            )
        if relay:
            prompt += (
                '第一张图是上一跟踪点消失前的参考，同一训练者握的同一根真实杠铃才可换点接力。'
                '余下图片是新候选的画面。不确定是否是同一根杠铃时不要确认。'
            )
            if verify is not None:
                prompt += '同一根真实杠铃还须明确返回 same_bar: true，无法确定返回 false。'
        content = [{"type": "text", "text": prompt}]
        if excluded and verify is None:
            content.append({"type": "text", "text": f"候选 {', '.join(excluded)} 未通过试跟，请排除。"})
        content.extend({"type": "image_url", "image_url": {"url": image}} for image in images)
        request = Request(
            f"{base.rstrip('/')}/chat/completions",
            data=json.dumps({"model": model, "messages": [{"role": "user", "content": content}]}).encode(),
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=15) as response:
            message = json.load(response)["choices"][0]["message"]["content"]
        message = message.strip()
        if message.startswith("```") and message.endswith("```"):
            message = message.split("\n", 1)[-1][:-3]
        choice = json.loads(message)
        return choice if isinstance(choice, dict) else {}

    return select


def candidate_detail_sheet(frame, labeled_boxes, preview_width, preview_height):
    tile_size = 160
    height, width = frame.shape
    sheet = np.zeros((tile_size * 2, tile_size * 4, 3), dtype=np.uint8)
    for index, (label, box) in enumerate(labeled_boxes):
        x, y, w, h = box
        left, right = round(x * width / preview_width), round((x + w) * width / preview_width)
        top, bottom = round(y * height / preview_height), round((y + h) * height / preview_height)
        # 保留框周围的杆身和背景关系，用原始尺寸较大的画面裁图。
        pad = max(right - left, bottom - top)
        x0, x1 = max(0, left - pad), min(width, right + pad)
        y0, y1 = max(0, top - pad), min(height, bottom + pad)
        tile = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(tile, (left - x0, top - y0), (right - x0, bottom - y0), (0, 220, 255), 1)
        scale = (tile_size - 8) / max(tile.shape[:2])
        image = cv2.resize(tile, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        row, column = divmod(index, 4)
        y0 = row * tile_size + 4
        x0 = column * tile_size + 4
        sheet[y0:y0 + image.shape[0], x0:x0 + image.shape[1]] = image
        cv2.rectangle(sheet, (x0, y0), (x0 + 23, y0 + 23), (0, 0, 0), -1)
        cv2.putText(sheet, label, (x0 + 3, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, .62, (0, 220, 255), 2)
    return sheet


def motion_evidence(frames, timestamps, path, corrected, box, label):
    # 找到短时位移最大的一段，保留起点供模型对照目标身份。
    step = 3
    if len(path) <= step:
        return []
    start = int(np.argmax(np.abs(corrected[step:, 1] - corrected[:-step, 1])))
    width, height = box[2:]
    images = []
    for index in (0, *range(start, start + step + 1)):
        x, y = (int(value) for value in path[index])
        image = cv2.cvtColor(frames[index], cv2.COLOR_GRAY2BGR)
        left, top = x - (width - 1) // 2, y - (height - 1) // 2
        cv2.rectangle(image, (left, top), (left + width, top + height), (0, 220, 255), 2)
        cv2.putText(image, f"{label} {timestamps[index]:.3f}s", (8, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 2)
        ok, jpeg = cv2.imencode(".jpg", image)
        if not ok:
            return []
        images.append("data:image/jpeg;base64," + base64.b64encode(jpeg).decode())
    return images


def confirms_bar_motion(choice, candidate_id):
    return (isinstance(choice, dict) and choice.get("candidate_id") == candidate_id
            and choice.get("connected_to_bar") is True and choice.get("moves_with_bar") is True)


def verify_sleeve(video, times, track, select):
    # 先看跨视角的同一候选，再看末次上推的连续采样。只编码带框的证据帧。
    last = track.peaks[-1]
    start = track.peaks[-2] if len(track.peaks) > 1 else 0
    bottom = start + int(np.argmax(track.points[start:last, 1]))
    motion = np.linspace(bottom, last, 4).round().astype(int).tolist()
    if len(set(motion)) < 4:
        return None
    overview = sorted({0, track.peaks[0], last, len(times) - 1})
    frames = {}
    capture = cv2.VideoCapture(str(video))
    try:
        for index in sorted(set(overview + motion)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Cannot read sleeve evidence")
            scale = min(1., 800 / max(frame.shape[:2]))
            image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            x, y = np.rint(track.points[index] * scale).astype(int)
            r = round(track.box[2] * scale / 2)
            cv2.rectangle(image, (x-r, y-r), (x+r, y+r), (0, 220, 255), 2)
            cv2.putText(image, f"A {times[index]:.2f}s", (x-r, max(16, y-r-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 220, 255), 2)
            frames[index] = encode_preview(image)
    finally:
        capture.release()
    choice = select([frames[i] for i in overview], (), candidate_ids=("A",), equipment="empty")
    if choice.get("candidate_id") != "A":
        return None
    result = select([frames[i] for i in [0, *motion]], (), verify="A")
    if not confirms_bar_motion(result, "A"):
        return None
    equipment = result.get("bar_equipment")
    return equipment if equipment in ("empty", "plates") else "unknown"


def trial_candidate(window, timestamps, maps, box, mode, pixel_scale):
    try:
        if mode == "feature":
            path = track_local_features(iter(window), box)
        else:
            path = track_plate(iter(window), box, times=timestamps, return_points=True,
                               allow_recovery=False, adapt_template=mode == "shaft")
    except PlateTrackingLost as error:
        path = error.points
    except ValueError:
        return None
    if len(path) < 18:
        return None
    corrected = points_in_reference(path, maps)
    positions = np.column_stack((path[:, 0], corrected[:, 1] * pixel_scale))
    try:
        peaks, _ = find_visible_peaks(timestamps[:len(path)], positions)
    except ValueError:
        return None
    return (path, corrected, peaks[0]) if peaks else None


def encode_preview(frame):
    ok, jpeg = cv2.imencode(".jpg", frame)
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode() if ok else None


def tracked_preview(window, timestamps, candidates):
    # 模型同时看到起点、动作到顶和试跟末尾，便于比较谁持续可见。
    longest = max(candidates, key=lambda item: len(item[2]))
    tiles = []
    for index in sorted({0, longest[3], len(longest[2]) - 1}):
        image = cv2.cvtColor(window[index], cv2.COLOR_GRAY2BGR)
        for label, (_, _, w, h), path, _ in candidates:
            if index >= len(path):
                continue
            x, y = path[index].astype(int)
            left, top = x - w // 2, y - h // 2
            cv2.rectangle(image, (left, top), (left + w, top + h), (0, 220, 255), 1)
            cv2.putText(image, label, (left, max(12, top - 2)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1)
        cv2.putText(image, f"{timestamps[index]:.3f}s", (7, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 1)
        tiles.append(image)
    return encode_preview(np.hstack(tiles))


def equipment_evidence(frames, path, box):
    size = max(box[2:])
    distance = np.linalg.norm(path - path[0], axis=1)
    end = int(np.argmax(distance))
    if distance[end] < size * .5:
        return "unknown"
    rims = []
    for index in (0, end):
        x, y = path[index].astype(int)
        margin = size * 2
        left, top = max(0, x - margin), max(0, y - margin)
        region = frames[index][top:y + margin + 1, left:x + margin + 1]
        if min(region.shape) < size * 2:
            return "unknown"
        circles = cv2.HoughCircles(cv2.GaussianBlur(region, (5, 5), 1), cv2.HOUGH_GRADIENT,
                                   1, max(4, size // 4), param1=90, param2=22,
                                   minRadius=max(4, size // 7), maxRadius=round(size * 1.5))
        if circles is None:
            return "unknown"
        centered = circles[0] - [x - left, y - top, 0]
        rims.append([(dx, dy, r) for dx, dy, r in centered if np.hypot(dx, dy) <= max(4, .7 * r)])
    pairs = [(r1, r2) for x1, y1, r1 in rims[0] for x2, y2, r2 in rims[1]
             if np.hypot(x2 - x1, y2 - y1) <= max(4, .3 * r1) and abs(r1 - r2) <= max(3, .25 * r1)]
    if any(min(a, b) >= .68 * size for a, b in pairs):
        return "plates"
    if any(max(a, b) <= .38 * size for a, b in pairs) and not any(r >= .55 * size for side in rims for _, _, r in side):
        return "empty"
    return "unknown"


def equipment_hint(evidence_by_frame, width):
    # 同一个位置的多个候选不能互相佐证，至少要看到两个分开的杆身部位。
    supported = set()
    for group in evidence_by_frame.values():
        for kind in ("plates", "empty"):
            columns = [x for x, hint in group if hint == kind]
            if len(columns) >= 2 and max(columns) - min(columns) >= width * .15:
                supported.add(kind)
    return supported.pop() if len(supported) == 1 else "unknown"


def assisted_seed(video, source_width, source_height, frame_times, select, *,
                  include_candidate_details=False, search_start=0, relay_reference=None, continue_past=0):
    scale = min(.5, 640 / max(source_width, source_height))
    width, height = round(source_width * scale), round(source_height * scale)
    times = np.asarray(frame_times)
    sampled = []
    start = {"start_frame": search_start} if search_start else {}
    with closing(stream_seed_frames(video, width, height, times, **start)) as decoded:
        for index, frame in decoded:
            if times[index] - times[search_start] >= 6 or len(sampled) >= 150:
                break
            sampled.append((index, frame))
    if len(sampled) < 18:
        raise NoMotionCandidate
    indices, frames = zip(*sampled)
    indices = np.asarray(indices)
    camera = CameraMotion()
    maps = [camera.update(frame) for frame in frames]
    candidates, checks, groups = {}, {}, {}
    equipment_hints = {}
    next_label = 65
    size = max(10, round(min(width, height) * .075))

    for offset in (0, 25, 50):
        if len(frames) - offset < 18:
            break
        window = frames[offset:offset+100]
        stable = stabilize_samples(window, maps[offset:offset+len(window)])
        low, background, high = np.quantile(stable[::3], [.15, .5, .85], axis=0)
        boxes = []
        smooth = cv2.GaussianBlur(window[0], (5, 5), 1.2)
        rims = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1, max(10, size // 2),
                               param1=90, param2=24, minRadius=max(5, size // 3), maxRadius=size + 5)
        if rims is not None:
            for x, y, _ in np.rint(rims[0, :4]).astype(int):
                left, top = x - size // 2, y - size // 2
                if 0 <= left <= width - size and 0 <= top <= height - size:
                    boxes.append(((left, top, size, size), "feature"))
        for axis, signal in bar_axis_candidates(stable[0], background, swept=True):
            boxes.extend((box, "plate") for box in plate_candidates(
                stable[0], axis, signal, high - low, size, size,
            )[:2])
            if len(boxes) >= 4:
                break
        circles = cv2.HoughCircles(window[0], cv2.HOUGH_GRADIENT, 1, size,
                                   param1=90, param2=17, minRadius=4, maxRadius=max(5, size // 2))
        if circles is not None:
            for x, y, _ in np.rint(circles[0]).astype(int):
                left, top = x - size // 2, y - size // 2
                if 0 <= left <= width - size and 0 <= top <= height - size:
                    motion = np.mean((high - low)[top:top+size, left:left+size])
                    if motion >= 15:
                        boxes.append(((left, top, size, size), "shaft"))
                if len(boxes) >= 6:
                    break

        # 运动区域的角点可以补上不够圆的轴套和盘片开孔。
        mask = np.uint8(high - low >= 35) * 255
        corners = cv2.goodFeaturesToTrack(window[0], 5, .05, size, mask=mask)
        if corners is not None:
            for x, y in np.rint(corners[:, 0]).astype(int):
                left, top = x - size // 2, y - size // 2
                if 0 <= left <= width - size and 0 <= top <= height - size:
                    boxes.append(((left, top, size, size), "feature"))

        seen = set()
        timestamps = times[indices[offset:offset + len(window)]]
        for box, mode in boxes:
            if (box, mode) in seen:
                continue
            seen.add((box, mode))
            if len(seen) > 8:
                break
            letter = chr(next_label)
            next_label += 1
            trial = trial_candidate(window, timestamps, maps[offset:offset + len(window)],
                                    box, mode, source_height / height)
            if trial is None:
                continue
            path, corrected, peak = trial
            if indices[offset + len(path) - 1] < continue_past:
                continue
            hint = equipment_evidence(window, path, box)
            equipment_hints.setdefault(offset, []).append((path[0, 0], hint))
            x, y, w, h = box
            candidates[letter] = {
                "tracking": mode,
                "box": [round(x * source_width / width), round(y * source_height / height),
                        round(w * source_width / width), round(h * source_height / height)],
                "start_frame": int(indices[offset]),
            }
            checks[letter] = (box, offset, path, corrected)
            groups.setdefault(offset, []).append((letter, box, path, peak))
    if not candidates:
        raise NoMotionCandidate

    equipment = equipment_hint(equipment_hints, width)
    detail_frames = {}
    if include_candidate_details:
        scale = min(1, 1280 / max(source_width, source_height))
        offsets = list(groups)
        originals = read_seed_frames(video, round(source_width * scale), round(source_height * scale), indices[offsets])
        detail_frames = dict(zip(offsets, originals))
    previews = [relay_reference] if relay_reference is not None else []
    for offset, group in groups.items():
        preview = tracked_preview(frames[offset:], times[indices[offset:]], group)
        if preview:
            previews.append(preview)
            if offset in detail_frames:
                labeled = [(label, box) for label, box, _, _ in group]
                details = encode_preview(candidate_detail_sheet(detail_frames[offset], labeled, width, height))
                if details:
                    previews.append(details)
    if not previews:
        return None

    excluded = []
    for _ in range(2):
        choice = select(previews, excluded, candidate_ids=tuple(key for key in candidates if key not in excluded),
                        equipment=equipment, relay=relay_reference is not None)
        if not isinstance(choice, dict):
            return None
        selected = choice.get("candidate_id")
        if not isinstance(selected, str) or selected not in candidates or selected in excluded:
            return None
        box, offset, path, corrected = checks[selected]
        end = offset + len(path)
        evidence = motion_evidence(frames[offset:end], times[indices[offset:end]], path, corrected, box, selected)
        if evidence:
            if relay_reference is not None:
                evidence.insert(0, relay_reference)
            confirmation = select(evidence, (), verify=selected, relay=relay_reference is not None)
            if confirms_bar_motion(confirmation, selected) and (
                relay_reference is None or confirmation.get("same_bar") is True
            ):
                confirmed_equipment = confirmation.get("bar_equipment")
                if not isinstance(confirmed_equipment, str) or confirmed_equipment not in ("plates", "empty"):
                    confirmed_equipment = "unknown"
                return {**resolve_tracking_choice(candidates, choice), "equipment_hint": confirmed_equipment}
        excluded.append(selected)
    return None
