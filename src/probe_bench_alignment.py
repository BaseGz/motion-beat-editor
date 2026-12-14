"""Locate bench press repetitions, export an event clip, or align music."""

import argparse
import json
import subprocess
from bisect import bisect_left
from itertools import chain
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .camera_motion import CameraMotion, points_in_reference
else:
    from camera_motion import CameraMotion, points_in_reference


PROBE_WIDTH = 56
PLATE_SEARCH_RADIUS = 9
PLATE_RETRY_RADIUS = 18
PLATE_MAX_PREDICTED_STEP = 64
PLATE_FAST_STEP = 12
PLATE_FAST_SEARCH_RADIUS = 40
PLATE_PREDICTION_TOLERANCE = 3
PLATE_MATCH_THRESHOLD = 0.65
PLATE_RECOVERY_THRESHOLD = 0.78
PLATE_RECOVERY_MARGIN = 0.06
PLATE_RECOVERY_FRAMES = 3
PLATE_LONG_RECOVERY_FRAMES = 5
PLATE_SHORT_RECOVERY_SECONDS = 1.25
PLATE_AUTO_RECOVERY_SECONDS = 3.5
PLATE_REVIEW_SEARCH_SECONDS = 5.0
PLATE_PARTIAL_SECONDS = 0.4
SHAFT_SHORT_RECOVERY_SECONDS = .45


class BarAtCropEdge(ValueError):
    """The tracked bar travels beyond the useful area of the crop."""


class PlateTrackingLost(ValueError):
    def __init__(self, frame_number, points, *, hint_frame_number=None):
        self.frame_number = frame_number
        self.points = points
        self.hint_frame_number = hint_frame_number
        super().__init__(f"Tracking lost at frame {frame_number}. Select a clearer plate box.")


def frame_times(video):
    # 读取每帧的实际时间戳，避免用平均帧率换算造成时间偏差。
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ])
    times = np.array([
        float(frame["best_effort_timestamp_time"])
        for frame in json.loads(result)["frames"]
    ])
    return times - times[0]


def bar_rows(video, roi, frame_count, *, start_frame=0):
    left, top, width, height = roi
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn",
        "-vf", f"trim=start_frame={start_frame},crop={width}:{height}:{left}:{top},scale={PROBE_WIDTH}:{height},format=gray",
        "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, PROBE_WIDTH)
    if len(frames) != frame_count - start_frame:
        raise ValueError("Decoded frames do not match the timestamp count")

    rows = frames.mean(axis=2)
    # 固定机位下，减去每行的时间中位亮度，让上下移动的杠铃亮线更突出。
    residual = rows - np.median(rows, axis=0)
    band = np.lib.stride_tricks.sliding_window_view(residual, 9, axis=1).mean(axis=-1)
    path = smooth_rows(band.argmax(axis=1) + top + 4)
    upper, lower = np.quantile(path, [0.1, 0.9])
    # 阴影或反光会在杆身离开框后占据最亮行。轨迹长时间贴着边缘时先让用户扩大框。
    if upper <= top + 6 or lower >= top + height - 7:
        raise BarAtCropEdge("Tracked bar touches the edge of the crop. Select its full range of motion.")
    return path


def smooth_rows(rows):
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(rows, 4, mode="edge"), 9)
    return np.median(windows, axis=1)


def match_plate(frame, template, left, top, radius, *, check_distinct=False):
    height, width = template.shape
    frame_height, frame_width = frame.shape
    radius_x, radius_y = radius
    x0, x1 = max(0, left - radius_x), min(frame_width - width, left + radius_x)
    y0, y1 = max(0, top - radius_y), min(frame_height - height, top + radius_y)
    nearby = frame[y0:y1 + height, x0:x1 + width].astype(np.float32)
    # OpenCV 批量计算归一化模板相关性，减少多候选试跟时逐个窗口运算的开销。
    scores = cv2.matchTemplate(nearby, template, cv2.TM_CCOEFF_NORMED)
    dy, dx = map(int, np.unravel_index(scores.argmax(), scores.shape))
    score = float(scores[dy, dx])
    distinct = False
    if check_distinct and score >= PLATE_RECOVERY_THRESHOLD:
        # 同一个盘心附近的高分像素属于同一候选。只比较离它更远的其他候选。
        separation = max(4, min(width, height) // 3)
        scores[max(0, dy - separation):dy + separation + 1, max(0, dx - separation):dx + separation + 1] = -1
        distinct = score - float(scores.max()) >= PLATE_RECOVERY_MARGIN
    return x0 + dx, y0 + dy, score, distinct


def recover_plate(frames, template, left, top, times, missing_index):
    height, width = template.shape
    radius = (max(PLATE_SEARCH_RADIUS, width), max(PLATE_SEARCH_RADIUS, 2 * height))
    candidates = []
    hint_frame = None
    for index, frame in frames:
        if index >= len(times):
            raise ValueError("Decoded frames do not match the timestamp count")
        elapsed = times[index] - times[missing_index]
        if elapsed > PLATE_REVIEW_SEARCH_SECONDS or (elapsed > PLATE_AUTO_RECOVERY_SECONDS and hint_frame is not None):
            break
        x, y, score, distinct = match_plate(frame, template, left, top, radius, check_distinct=True)
        if score < PLATE_MATCH_THRESHOLD:
            candidates = []
            continue
        if candidates:
            _, previous_x, previous_y, _ = candidates[-1]
            if max(abs(x - previous_x), abs(y - previous_y)) > PLATE_SEARCH_RADIUS:
                candidates = []
        candidates = (candidates + [(index, x, y, distinct)])[-PLATE_LONG_RECOVERY_FRAMES:]
        if len(candidates) < PLATE_RECOVERY_FRAMES:
            continue
        if hint_frame is None:
            hint_frame = candidates[-PLATE_RECOVERY_FRAMES][0] + 1

        # 长时间看不到盘心后，多确认几帧，再把候选接回原有跟踪。
        required_frames = PLATE_RECOVERY_FRAMES if elapsed <= PLATE_SHORT_RECOVERY_SECONDS else PLATE_LONG_RECOVERY_FRAMES
        confirmed = candidates[-required_frames:]
        if (elapsed <= PLATE_AUTO_RECOVERY_SECONDS and len(confirmed) == required_frames
                and all(candidate[3] for candidate in confirmed)):
            return confirmed, None
    return [], hint_frame


def search_plate(frame, template, position, predicted, *, fast_shaft=False):
    radius = PLATE_SEARCH_RADIUS
    x, y, score, distinct = match_plate(frame, template, *predicted, (radius, radius))
    displacement = max(abs(x - position[0]), abs(y - position[1]))
    prediction_error = max(abs(x - predicted[0]), abs(y - predicted[1]))
    if displacement > radius and prediction_error > PLATE_PREDICTION_TOLERANCE and score < PLATE_RECOVERY_THRESHOLD:
        score = 0.0
    near_edge = prediction_error >= radius - 1
    if score < PLATE_MATCH_THRESHOLD or near_edge:
        # 位移越大越容易误跟背景，扩搜结果需要更高的匹配分数。
        dx, dy = (abs(a - b) for a, b in zip(predicted, position))
        speed = max(dx, dy)
        if fast_shaft and speed >= PLATE_FAST_STEP:
            # 快速运动时以上一帧速度和实际帧间隔预测位置，主要沿运动方向扩搜。
            extent = min(PLATE_FAST_SEARCH_RADIUS, max(PLATE_RETRY_RADIUS, speed))
            window = (extent, radius + 3) if dx > dy else (radius + 3, extent)
            retry = match_plate(frame, template, *predicted, window, check_distinct=True)
            if retry[3] and retry[2] > score:
                return retry
            return x, y, score, distinct
        retry = match_plate(frame, template, *position, (PLATE_RETRY_RADIUS, PLATE_RETRY_RADIUS))
        if retry[2] >= PLATE_RECOVERY_THRESHOLD and retry[2] > score:
            return retry
    return x, y, score, distinct


def recover_shaft(frames, templates, position, previous, times, missing_index):
    height, width = templates[0].shape
    candidates = []
    hint_frame = None
    for index, frame in frames:
        if index >= len(times):
            raise ValueError("Decoded frames do not match the timestamp count")
        elapsed = times[index] - times[missing_index]
        if elapsed > PLATE_REVIEW_SEARCH_SECONDS:
            break
        short_gap = elapsed <= SHAFT_SHORT_RECOVERY_SECONDS
        anchor = candidates[-1][:3] if candidates else (missing_index - 1, *position)
        earlier = candidates[-2][:3] if len(candidates) > 1 else (
            (missing_index - 1, *position) if candidates else (missing_index - 2, *(previous or position))
        )
        last_index, x, y = anchor
        interval = times[last_index] - times[earlier[0]] if earlier[0] >= 0 else 0
        ratio = min(3, (times[index] - times[last_index]) / interval) if interval > 0 else 0
        dx, dy = round((x - earlier[1]) * ratio), round((y - earlier[2]) * ratio)
        predicted = (np.clip(x + dx, 0, frame.shape[1] - width),
                     np.clip(y + dy, 0, frame.shape[0] - height))
        # 短遮挡仍用原范围。持续遮挡时兼顾相机偏移和杠铃完整的上下行程。
        radius_x = PLATE_RETRY_RADIUS if short_gap else min(64, round(.08 * frame.shape[1]))
        radius_y = PLATE_FAST_SEARCH_RADIUS if short_gap else min(120, round(.26 * frame.shape[0]))
        radius = (max(radius_x, width), max(radius_y, height))
        # 第一帧兼顾预测位置和最后可靠位置，之后只沿候选轨迹验证。
        centers = (predicted,) if candidates or predicted == position else (predicted, position)
        matches = [match_plate(frame, template, *center, radius, check_distinct=True)
                   for center in centers for template in templates]
        eligible = [match for match in matches if match[3] and (
            not candidates or max(abs(match[0] - predicted[0]), abs(match[1] - predicted[1])) <= PLATE_FAST_STEP
        )]
        if not eligible:
            candidates.clear()
            continue
        x, y, _, _ = max(eligible, key=lambda match: match[2])
        candidates.append((index, x, y, True))
        if len(candidates) == PLATE_RECOVERY_FRAMES:
            hint_frame = candidates[0][0] + 1
        required_frames = PLATE_RECOVERY_FRAMES if short_gap else PLATE_LONG_RECOVERY_FRAMES
        if len(candidates) >= required_frames:
            if elapsed <= PLATE_AUTO_RECOVERY_SECONDS:
                return candidates, None
            break
    return [], hint_frame


def plate_detail_patches(template):
    height, width = template.shape
    if min(width, height) < 24:
        return []
    patch_width, patch_height = width // 4, height // 4
    inset_x, inset_y = width // 16, height // 16
    patches = []
    # 留出中央的轴套。在同一初始框的四角寻找盘片上仍可见的纹理。
    for y in (inset_y, height - inset_y - patch_height):
        for x in (inset_x, width - inset_x - patch_width):
            patch = template[y:y + patch_height, x:x + patch_width]
            if patch.std() >= 8:
                patches.append((x, y, patch))
    return patches if len(patches) >= 3 else []


def match_visible_plate_details(frame, patches, predicted, bounds):
    matches = []
    for x, y, template in patches:
        left, top, score, distinct = match_plate(
            frame, template, predicted[0] + x, predicted[1] + y,
            (PLATE_SEARCH_RADIUS, PLATE_SEARCH_RADIUS), check_distinct=True,
        )
        left, top = left - x, top - y
        if distinct and score >= .88 and 0 <= left <= bounds[0] and 0 <= top <= bounds[1]:
            matches.append((left, top))
    if len(matches) < 3:
        return None
    matches = np.asarray(matches)
    # 至少三块纹理必须推回到同一个框，单独匹配上的背景或遮挡物不算证据。
    consistent = matches[np.max(np.abs(matches - np.median(matches, axis=0)), axis=1) <= 2]
    if len(consistent) < 3:
        return None
    return tuple(np.rint(np.median(consistent, axis=0)).astype(int))


def track_plate(frames, box, *, return_points=False, times=None, allow_recovery=True, adapt_template=False):
    left, top, width, height = box
    first = next(frames, None)
    if first is None:
        raise ValueError("The video contained no decoded frames")
    frame_height, frame_width = first.shape
    if not (0 <= left <= frame_width - width and 0 <= top <= frame_height - height
            and width >= 5 and height >= 5):
        raise ValueError("The plate box must fit inside the first frame")

    # 把所选起始帧中的杠铃片作为固定模板，避免跟踪逐帧漂移到背景。
    template = first[top:top + height, left:left + width].astype(np.float32)
    if np.ptp(template) == 0:
        raise ValueError("The plate box needs a visible edge or texture")

    center_x, center_y = (width - 1) // 2, (height - 1) // 2
    points = [(left + center_x, top + center_y)]
    position = (left, top)
    previous_position = None
    max_left, max_top = frame_width - width, frame_height - height
    patches = plate_detail_patches(template) if times is not None and allow_recovery and not adapt_template else []
    recent_template = None
    pending = []
    following = enumerate(frames, start=1)
    search_options = {"fast_shaft": True} if adapt_template else {}
    for index, frame in following:
        if times is not None and index >= len(times):
            raise ValueError("Decoded frames do not match the timestamp count")
        predicted = position
        if previous_position is not None:
            ratio = 1.0
            if times is not None:
                previous_interval = times[index - 1] - times[index - 2]
                ratio = (times[index] - times[index - 1]) / previous_interval if previous_interval > 0 else 0
            # 根据实际帧间隔预测搜索中心，轨迹仍写入当前帧匹配到的坐标。
            limit = PLATE_MAX_PREDICTED_STEP if adapt_template else PLATE_RETRY_RADIUS
            dx = max(-limit, min(limit, round((left - previous_position[0]) * ratio)))
            dy = max(-limit, min(limit, round((top - previous_position[1]) * ratio)))
            predicted = (max(0, min(max_left, left + dx)), max(0, min(max_top, top + dy)))
        match = search_plate(frame, template, position, predicted, **search_options)
        if recent_template is not None:
            recent_match = search_plate(frame, recent_template, position, predicted, **search_options)
            if recent_match[2] > match[2]:
                match = recent_match
        x, y, score, _ = match
        missing_index = index - len(pending)
        short_gap = bool(patches) and times[index] - times[missing_index] <= PLATE_PARTIAL_SECONDS
        confirmed = score >= PLATE_MATCH_THRESHOLD if not pending else (
            short_gap and score >= PLATE_RECOVERY_THRESHOLD
            and max(abs(x - position[0]), abs(y - position[1])) <= PLATE_SEARCH_RADIUS
        )
        if confirmed:
            if adapt_template and score >= PLATE_RECOVERY_THRESHOLD:
                small_step = max(abs(x - position[0]), abs(y - position[1])) <= PLATE_SEARCH_RADIUS
                follows_prediction = previous_position is not None and max(
                    abs(x - predicted[0]), abs(y - predicted[1])) <= PLATE_PREDICTION_TOLERANCE
                if small_step or follows_prediction:
                    # 用高可信的匹配更新近期纹理，同时保留原模板作对照。
                    previous = template if recent_template is None else recent_template
                    current = frame[y:y + height, x:x + width].astype(np.float32)
                    recent_template = cv2.addWeighted(previous, .72, current, .28, 0)
            left, top = x, y
            previous_position, position = position, (x, y)
            # 完整模板重新匹配后，才让之前暂存的局部轨迹参与计数。
            points.extend(pending)
            pending.clear()
            points.append((left + center_x, top + center_y))
            continue
        partial = match_visible_plate_details(frame, patches, predicted, (max_left, max_top)) if short_gap else None
        if partial is not None:
            left, top = partial
            previous_position, position = position, partial
            pending.append((left + center_x, top + center_y))
            continue
        if times is None or not allow_recovery:
            raise PlateTrackingLost(index + 1, np.array(points))
        left, top = points[-1][0] - center_x, points[-1][1] - center_y
        source = chain(((index, frame),), following)
        if adapt_template:
            templates = (template,) if recent_template is None else (recent_template, template)
            recovered, hint = recover_shaft(source, templates, (left, top), previous_position, times, missing_index)
        else:
            recovered, hint = recover_plate(source, template, left, top, times, missing_index)
        if not recovered:
            raise PlateTrackingLost(missing_index + 1, np.array(points), hint_frame_number=hint)
        # 遮挡帧没有可观测的位置，保留空缺供后续分段计数和预览。
        points.extend([(-1, -1)] * (recovered[0][0] - missing_index))
        points.extend((x + center_x, y + center_y) for _, x, y, _ in recovered)
        pending.clear()
        _, left, top, _ = recovered[-1]
        position, previous_position = (left, top), None
    if pending:
        raise PlateTrackingLost(len(points) + 1, np.array(points))
    path = np.array(points)
    return path if return_points else path[:, 1]


def track_local_features(frames, box):
    first = next(frames, None)
    if first is None:
        raise ValueError("The video contained no decoded frames")
    scale = min(1., 640 / max(first.shape))
    left, top, width, height = (round(value * scale) for value in box)
    center = np.array([left + (width - 1) / 2, top + (height - 1) / 2])
    points = [center.copy()]
    working_size = tuple(round(value * scale) for value in first.shape[::-1])
    previous = cv2.resize(first, working_size, interpolation=cv2.INTER_AREA) if scale < 1 else first

    def finish():
        return np.rint(np.asarray(points) / scale).astype(int)

    for index, frame in enumerate(frames, 2):
        if scale < 1:
            frame = cv2.resize(frame, working_size, interpolation=cv2.INTER_AREA)
        x, y = np.maximum(np.rint(center - [(width - 1) / 2, (height - 1) / 2]).astype(int), 0)
        region = previous[y:y + height, x:x + width]
        corners = cv2.goodFeaturesToTrack(region, 30, .03, 3) if region.size else None
        if corners is None or len(corners) < 4:
            raise PlateTrackingLost(index, finish())
        corners += np.float32([x, y])
        following, found, _ = cv2.calcOpticalFlowPyrLK(previous, frame, corners, None)
        if following is None:
            raise PlateTrackingLost(index, finish())
        returned, valid, _ = cv2.calcOpticalFlowPyrLK(frame, previous, following, None)
        if returned is None:
            raise PlateTrackingLost(index, finish())
        # 局部纹理要能前后对应，至少四点的位移必须支持同一个仿射变换。
        consistent = found.ravel().astype(bool) & valid.ravel().astype(bool)
        consistent &= np.linalg.norm(returned - corners, axis=2).ravel() < .9
        if consistent.sum() < 4:
            raise PlateTrackingLost(index, finish())
        transform, inliers = cv2.estimateAffinePartial2D(corners[consistent], following[consistent],
                                                         ransacReprojThreshold=1.8)
        if transform is None or inliers.sum() < 4 or inliers.mean() < .6:
            raise PlateTrackingLost(index, finish())
        following_center = transform @ np.r_[center, 1.]
        if np.any(following_center < 0) or np.any(following_center >= np.array(frame.shape[::-1])):
            raise PlateTrackingLost(index, finish())
        center = following_center
        points.append(center.copy())
        previous = frame
    return finish()


def plate_points(video, box, frame_count, *, start_frame=0, recovery_times=None, camera_maps=None,
                 adapt_template=False, local_features=False):
    geometry = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
        "-of", "json", str(video),
    ])
    streams = json.loads(geometry)["streams"]
    if not streams or "width" not in streams[0] or "height" not in streams[0]:
        raise ValueError("Missing video dimensions")
    width, height = streams[0]["width"], streams[0]["height"]
    left, top, box_width, box_height = box
    if left + box_width > width or top + box_height > height:
        raise ValueError("The plate box exceeds the source frame")
    scaled_left, scaled_top = left // 2, top // 2
    scaled_box = (scaled_left, scaled_top, (left + box_width) // 2 - scaled_left,
                  (top + box_height) // 2 - scaled_top)
    scaled_width, scaled_height = width // 2, height // 2
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(video), "-an", "-sn",
        "-vf", f"trim=start_frame={start_frame},scale={scaled_width}:{scaled_height},format=gray",
        "-fps_mode", "passthrough",
        "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
    ]
    # 逐帧从 FFmpeg 读取，内存里只保留当前画面和匹配模板。
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        blocks = iter(lambda: decoder.stdout.read(scaled_width * scaled_height), b"")
        camera = CameraMotion() if camera_maps is not None else None

        def decoded_frames():
            for block in blocks:
                frame = np.frombuffer(block, dtype=np.uint8).reshape(scaled_height, scaled_width)
                if camera is not None:
                    camera_maps.append(camera.update(frame))
                yield frame

        try:
            if local_features:
                tracked_points = track_local_features(decoded_frames(), scaled_box)
            else:
                tracked_points = track_plate(
                    decoded_frames(), scaled_box, return_points=True, times=recovery_times, adapt_template=adapt_template,
                )
        except BaseException as error:
            if decoder.poll() is None:
                decoder.kill()
            if isinstance(error, PlateTrackingLost):
                # 跟丢位置和已跟踪坐标都换回原片坐标系，供预览和重新选点使用。
                hint = error.hint_frame_number
                raise PlateTrackingLost(
                    start_frame + error.frame_number, error.points * 2,
                    hint_frame_number=start_frame + hint if hint is not None else None,
                ) from error
            raise
        if decoder.wait() != 0:
            raise subprocess.CalledProcessError(decoder.returncode, command)
    if len(tracked_points) != frame_count - start_frame:
        raise ValueError("Decoded frames do not match the timestamp count")
    return tracked_points * 2


def plate_rows(video, box, frame_count):
    camera_maps = []
    points = plate_points(video, box, frame_count, camera_maps=camera_maps)
    return smooth_rows(points_in_reference(points / 2, camera_maps)[:, 1] * 2)


def sustained_intervals(times, mask, minimum_seconds):
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return [(int(start), int(stop)) for start, stop in zip(edges[::2], edges[1::2])
            if times[stop - 1] - times[start] >= minimum_seconds]


def find_peaks(times, positions, *, top_tolerance=3, allow_opening_ascent=False):
    high, low = np.quantile(positions, [0.1, 0.9])
    travel = low - high
    if travel < 20:
        raise ValueError("Bar motion in this crop is too small for this probe")

    # 先确认轨迹进入低位，再接受随后的高位。开头处于高位或顶端小幅晃动都不会单独计数。
    tops = sustained_intervals(times, positions < high + 0.35 * travel, 0.30)
    bottoms = sustained_intervals(times, positions >= high + 0.65 * travel, 0.10)
    low_ends = [stop - 1 for _, stop in bottoms]
    candidates = []
    last_top_end = 0
    for start, stop in tops:
        preceding_low = bisect_left(low_ends, start) - 1
        if preceding_low < 0 or low_ends[preceding_low] < last_top_end:
            continue
        interval = positions[start:stop]
        # 从这次上推进入高位的时段取首个接近顶端的画面。
        near_peak = np.flatnonzero(interval <= interval.min() + top_tolerance)
        low_start, low_stop = bottoms[preceding_low]
        depth = np.quantile(positions[low_start:low_stop], .9) - interval.min()
        candidates.append((int(start + near_peak[0]), depth))
        last_top_end = stop
    # 单靠进入高低区间会把较浅的抬升算进去。用同一段可靠轨迹中的完整行程校验。
    deepest = max((depth for _, depth in candidates), default=0)
    peaks = [peak for peak, depth in candidates if depth >= .55 * deepest]
    if allow_opening_ascent and tops and candidates:
        start, stop = tops[0]
        # 片头可能刚过底部。已有完整动作作参照时，要求起始高度和上推行程都接近正常低位。
        peak_depth = positions[0] - positions[start:stop].min()
        if (start > 0 and (not peaks or stop <= peaks[0])
                and positions[0] >= high + .65 * travel
                and peak_depth >= .70 * deepest):
            offset = np.flatnonzero(positions[start:stop] <= positions[start:stop].min() + top_tolerance)[0]
            peaks.insert(0, int(start + offset))
    return peaks


def find_visible_peaks(times, path, *, camera_maps=(), corrected_rows=None):
    # 计数用相对背景的高度，页面仍用原片坐标画出盘心和遮挡区间。
    rows = corrected_rows
    if rows is None:
        rows = points_in_reference(path / 2, camera_maps)[:, 1] * 2 if camera_maps else path[:, 1]
    segments = sustained_intervals(times, path[:, 1] >= 0, 0)
    if segments == [(0, len(rows))]:
        return find_peaks(times, smooth_rows(rows)), []
    gaps = [(end, next_start) for (_, end), (next_start, _) in zip(segments, segments[1:])]
    peaks = []
    # 逐段确认低位到高位，避免用遮挡前的低位和遮挡后的高位拼成一次动作。
    for start, end in segments:
        try:
            peaks.extend(start + peak for peak in find_peaks(times[start:end], smooth_rows(rows[start:end])))
        except ValueError:
            continue
    return peaks, gaps


def render(video, music, output, audio_start):
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(video),
        "-ss", f"{audio_start:.6f}", "-i", str(music),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "fast",
        "-crf", "19", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(output),
    ], check=True)


def source_duration(video, times):
    data = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
        "-of", "json", str(video),
    ])
    duration = json.loads(data)["streams"][0].get("duration")
    if duration and duration != "N/A":
        return float(duration)
    return float(times[-1] + np.median(np.diff(times)))


def clip_bounds(event_time, duration, before, after):
    # 片头和片尾没有足够画面时，用实际可截取的区间作为预览与导出的依据。
    return max(0.0, event_time - before), min(duration, event_time + after)


def export_clip(video, output, start, end):
    # 在解码后定位再编码，允许从非关键帧开始。源视频有音轨时一起保留。
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(video),
        "-ss", f"{start:.6f}", "-t", f"{end - start:.6f}",
        "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-c:a", "aac", "-movflags", "+faststart",
        str(output),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    tracking = parser.add_mutually_exclusive_group(required=True)
    tracking.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                          help="Area containing the visible bar throughout the clip")
    tracking.add_argument("--plate-box", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                          help="Plate texture or collar selected in the first source frame")
    parser.add_argument("--rep", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--music", type=Path)
    mode.add_argument("--clip-around", type=float, nargs=2, metavar=("BEFORE", "AFTER"),
                      help="Seconds to include before and after the selected event")
    parser.add_argument("--song-time", type=float, default=67.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rep < 1:
        parser.error("Use a positive rep number")
    box = args.plate_box or args.roi
    min_width, min_height = (10, 10) if args.plate_box else (2, 9)
    if min(box[:2]) < 0 or box[2] < min_width or box[3] < min_height:
        parser.error(f"Use a non-negative box origin and a box at least {min_width} × {min_height} px")
    if args.output and args.music is None and args.clip_around is None:
        parser.error("Rendering requires --music or --clip-around")
    if args.clip_around is not None:
        before, after = args.clip_around
        if not all(np.isfinite(value) and value >= 0 for value in (before, after)) or before + after == 0:
            parser.error("Use finite, non-negative clip margins with a positive total")

    times = frame_times(args.video)
    if args.plate_box:
        positions = plate_rows(args.video, args.plate_box, len(times))
    else:
        positions = bar_rows(args.video, args.roi, len(times))
    peaks = find_peaks(times, positions)
    if args.rep > len(peaks):
        parser.exit(2, f"Only {len(peaks)} candidate repetitions found\n")

    frame = peaks[args.rep - 1]
    event_time = float(times[frame])
    result = {
        "candidates_seconds": [round(float(times[i]), 6) for i in peaks],
        "reference_frame_index": frame,
        "video_peak_seconds": round(event_time, 6),
    }
    if args.clip_around is not None:
        start, end = clip_bounds(event_time, source_duration(args.video, times), *args.clip_around)
        if end <= start:
            parser.exit(2, "No source footage exists in the requested clip range\n")
        if args.output:
            export_clip(args.video, args.output, start, end)
        result.update(clip_start_seconds=round(start, 6), clip_end_seconds=round(end, 6))
    else:
        # 配乐从这个位置开始播放，指定的音乐时间就会和视频顶点同时出现。
        audio_start = args.song_time - event_time
        if args.output:
            if audio_start < 0:
                raise ValueError("Music would need silence before its start for this alignment")
            render(args.video, args.music, args.output, audio_start)
        result.update(song_target_seconds=args.song_time, audio_start_seconds=round(audio_start, 6))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
