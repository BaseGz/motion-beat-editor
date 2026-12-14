"""Find an initial plate tracking box in fixed-camera barbell footage."""

import subprocess
from collections import deque
from contextlib import closing

import cv2
import numpy as np

from .camera_motion import CameraMotion, points_in_reference, stabilize_samples
from .probe_bench_alignment import PlateTrackingLost, find_peaks, find_visible_peaks, plate_points, track_plate


def read_seed_frames(video, width, height, frame_indices):
    select = "+".join(f"eq(n,{index})" for index in frame_indices)
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn",
        "-vf", f"select='{select}',scale={width}:{height},format=gray",
        "-fps_mode", "passthrough", "-frames:v", str(len(frame_indices)), "-f", "rawvideo", "pipe:1",
    ])
    frames = np.frombuffer(raw, np.uint8).reshape(-1, height, width)
    if len(frames) != len(frame_indices):
        raise ValueError("Decoded frames do not match the initial samples")
    return frames


def stream_seed_frames(video, width, height, times, *, start_frame=0):
    intervals = np.diff(times)
    stride = max(1, round(.04 / np.median(intervals[intervals > 0])))
    indices = range(start_frame, len(times), stride)
    frame_size = width * height
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn",
        "-vf", f"trim=start_frame={start_frame},select='not(mod(n,{stride}))',scale={width}:{height},format=gray",
        "-fps_mode", "passthrough", "-frames:v", str(len(indices)), "-f", "rawvideo", "pipe:1",
    ]
    # 只解码一遍。找到合格起点时关闭生成器并释放解码进程。
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            for index in indices:
                raw = decoder.stdout.read(frame_size)
                if len(raw) != frame_size:
                    raise ValueError("Decoded frames do not match the sample indices")
                yield index, np.frombuffer(raw, np.uint8).reshape(height, width)
            if decoder.wait() != 0:
                raise subprocess.CalledProcessError(decoder.returncode, command)
        finally:
            if decoder.poll() is None:
                decoder.kill()


def bar_axis_candidates(first, background, *, swept=False):
    height, width = first.shape
    x = np.arange(round(width * .12), round(width * .9), 3)
    y = np.arange(round(height * .06), round(height * .83))[:, None]
    shift = max(5 if swept else 3, round(height * .012))
    contrast = first[shift:-shift] - (first[:-2 * shift] + first[2 * shift:]) / 2
    changing = np.clip(abs(first[shift:-shift] - background[shift:-shift]) / 16, 0, 1)
    limit = .7 if height > width else .3 if swept else .225
    slopes = np.linspace(-limit, limit, round(2 * limit / .0125) + 1)
    # 明显横移时，近处的架子与远处背景可能留下不同方向的残影。保留多个位置的轴线，
    # 并为逆光下的深色杆身也生成一组候选。
    for polarity in ((1, -1) if swept else (1,)):
        signal = np.pad(np.maximum(polarity * contrast, 0) * changing, ((shift, shift), (0, 0)))
        best_scores = np.zeros(len(y))
        best_slopes = np.zeros(len(y))
        strongest = (0.0, 0, 0.0)
        for slope in slopes:
            rows = y + np.rint((x - width // 2) * slope).astype(int)
            response = np.maximum.reduce([signal[(rows + offset).clip(0, height - 1), x] for offset in (-1, 0, 1)])
            scores = np.minimum(response, 65).mean(axis=1)
            index = int(scores.argmax())
            if scores[index] > strongest[0]:
                strongest = float(scores[index]), index, float(slope)
            better = scores > best_scores
            best_scores[better] = scores[better]
            best_slopes[better] = slope
        score, index, slope = strongest
        for _ in range(6 if swept else 1):
            if score < 15:
                break
            yield (score, int(y[index, 0]), slope), signal
            # 同一条杆身会在相邻几行得高分，留出位置给其他轴线。
            best_scores[max(0, index - 8):index + 9] = 0
            index = int(best_scores.argmax())
            score, slope = float(best_scores[index]), float(best_slopes[index])


def collar_edges(frame, x, y, slope, size):
    # 沿轴套周围的椭圆采样，寻找轴线上下朝向一致的边缘，容许盘片从画面边缘被裁掉。
    angle = np.deg2rad([35, 55, 75, 105, 125, 145, 215, 235, 255, 285, 305, 325])
    radii = np.linspace(max(4, size * .20), size * .8, 7)
    stretch = np.array([.6, 1., 1.5])
    along = stretch[:, None, None] * radii[None, :, None] * np.cos(angle)
    across = radii[None, :, None] * np.sin(angle)
    norm = np.sqrt(1 + slope * slope)
    dx = (along - slope * across) / norm
    dy = (slope * along + across) / norm

    def sample(scale):
        cols = np.rint(x + dx * scale).astype(int)
        rows = np.rint(y + dy * scale).astype(int)
        height, width = frame.shape
        valid = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        values = frame[rows.clip(0, height - 1), cols.clip(0, width - 1)].astype(float)
        return values, valid

    inner, inside = sample(.76)
    outer, outside = sample(1.24)
    edge = np.where(inside & outside, np.clip(inner - outer, -55, 55), 0)
    upper, lower = edge[..., :6].mean(axis=-1), edge[..., 6:].mean(axis=-1)
    aligned = np.maximum(np.minimum(upper, lower), np.minimum(-upper, -lower))
    return float(aligned.max())


def plate_candidates(first, axis, signal, motion, box_width, box_height):
    score, intercept, slope = axis
    if score < 15:
        return []
    height, width = motion.shape
    portrait = height > width
    x = np.arange(width)
    y = np.rint(intercept + (x - width // 2) * slope).astype(int)
    above = np.arange(-round(height * .078), -round(height * .027), 4)[:, None]
    below = -above
    upper = motion[(y + above).clip(0, height - 1), x].mean(axis=0)
    lower = motion[(y + below).clip(0, height - 1), x].mean(axis=0)
    moving = np.minimum(upper, lower)
    beam = np.maximum.reduce([signal[(y + offset).clip(0, height - 1), x] for offset in range(-2, 3)])
    beam = np.minimum(beam, 75)
    center = np.average(x, weights=beam)
    step = max(2, round(width * .01))
    inward_offsets = np.arange(max(1, round(width * .02)), round(width * .13))
    outward_offsets = np.arange(max(1, round(width * .007)), round(width * .04))
    candidates = []
    for side in (-1, 1):
        side_candidates = []
        for position in range(max(box_width // 2, step), width - box_width // 2, step):
            if (position - center) * side < width * .095:
                continue
            top = y[position] - box_height // 2
            if top < 0 or top + box_height > height:
                continue
            inward = (position - side * inward_offsets).clip(0, width - 1)
            outward = (position + side * outward_offsets).clip(0, width - 1)
            # 盘片在杆身两端。向内应接到亮线，向外盘片上下都应随杆身移动。
            disk_motion = .65 * moving[outward].mean() + .35 * moving[position - step:position + step + 1].mean()
            shaft = beam[inward].mean()
            if disk_motion < (13 if portrait else 20) or shaft < 14:
                continue
            rim = collar_edges(first, position, int(y[position]), slope, box_height)
            if rim < 12:
                continue
            support = disk_motion ** .65 * shaft ** .35 * (1 - .45 * min(beam[outward].mean() / shaft, 1))
            side_candidates.append((float(support * (min(rim / 16, 1.8) if portrait else 1)),
                                    (position - box_width // 2, int(top), box_width, box_height)))
        if portrait and side_candidates:
            # 竖屏里杆身可能伸出画面。只在各端最外侧通过验证的区域试跟，避开中段和手臂。
            edge = max(item[1][0] * side for item in side_candidates)
            side_candidates = [item for item in side_candidates if edge - item[1][0] * side <= box_width]
        candidates.extend(sorted(side_candidates, reverse=True)[:4])
    return [box for _, box in sorted(candidates, reverse=True)]


def verified_plate_box(frames, sample_times, source_width, source_height, *, swept=False, original_frames=None,
                       compare_targets=False):
    height, width = frames.shape[1:]
    if np.ptp(frames[0]) < 8:
        return None
    low, background, high = np.quantile(frames[::3], [.15, .5, .85], axis=0)
    box_scale = min(width / 603, height / 439)
    box_width = max(10, round(36 * box_scale))
    box_height = max(10, round(44 * box_scale))
    minimum_sweep_travel = 2.5 * box_height
    tested = set()
    for axis, signal in bar_axis_candidates(frames[0], background, swept=swept):
        for box in plate_candidates(frames[0], axis, signal, high - low, box_width, box_height):
            if box in tested:
                continue
            tested.add(box)
            try:
                rows = track_plate(iter(frames), box, times=sample_times, allow_recovery=False)
                if compare_targets and np.ptp(np.quantile(rows, [.1, .9])) < box_height:
                    continue
                # 横移后仍可能有残留视差。要求候选的升降明显超过局部盘心框的高度。
                if swept and np.ptp(np.quantile(rows, [.1, .9])) < minimum_sweep_travel:
                    continue
                peaks = find_peaks(sample_times, rows * (source_height / height))
                if not peaks:
                    continue
                # 对齐插值和裁出画面的区域可能使背景看起来在动。横移素材再用原始帧
                # 试跟到第一次到顶，确认上推过程中始终能匹配到同一处纹理。
                if swept and original_frames is not None:
                    until_peak = peaks[0] + 1
                    original_rows = track_plate(iter(original_frames[:until_peak]), box,
                                                times=sample_times[:until_peak], allow_recovery=False)
                    if np.ptp(np.quantile(original_rows, [.1, .9])) < minimum_sweep_travel:
                        continue
            except ValueError:
                continue
            left, top, w, h = box
            right = round((left + w) * source_width / width)
            bottom = round((top + h) * source_height / height)
            left = round(left * source_width / width)
            top = round(top * source_height / height)
            return left, top, right - left, bottom - top
    return None


def camera_sweeps_sideways(maps, width, height):
    origin = np.linalg.solve(maps[0], [width / 2, height / 2, 1])
    columns = np.asarray(maps)[:, 0] @ origin
    return np.ptp(np.quantile(columns, [.1, .9])) > .05 * width


def end_rim_contrast(gray, center, radius):
    # 边缘应绕杆端形成一圈。立柱与横杆交叉时通常只有一两侧出现强边缘。
    angles = np.arange(20) * (2 * np.pi / 20)
    rays = np.array([np.cos(angles), np.sin(angles)])
    def ring(scale):
        x, y = np.rint(center[:, None] + radius * scale * rays).astype(int)
        return gray[y.clip(0, gray.shape[0]-1), x.clip(0, gray.shape[1]-1)].astype(float)
    best = 0.
    for scale in (.8, 1., 1.2):
        contrast = ring(scale - .22) - ring(scale + .12)
        best = max(best, np.quantile(contrast, .25), np.quantile(-contrast, .25))
    return best


def verified_shaft_box(frames, times, maps, source_width, source_height):
    height, width = frames[0].shape
    short = min(height, width)
    circles = cv2.HoughCircles(frames[0], cv2.HOUGH_GRADIENT, 1, max(6, short * .025),
                               param1=90, param2=15, minRadius=max(3, round(short * .012)),
                               maxRadius=max(8, round(short * .04)))
    if circles is None:
        return None
    caps = [c for c in circles[0, :64] if end_rim_contrast(frames[0], c[:2], c[2]) >= 13]
    if not caps:
        return None
    centers = np.round(np.array(caps)[:, :2]).astype(np.float32)
    positions = centers.copy()
    valid = np.ones(len(centers), bool)
    relative = []
    # 先用稀疏光流批量筛掉架子上的圆头，再精跟少数有完整升降的候选。
    indices = np.arange(0, len(frames), 3)
    previous = frames[0]
    for index in indices:
        if index:
            points, found, _ = cv2.calcOpticalFlowPyrLK(previous, frames[index], positions, None)
            if points is None:
                return None
            valid &= found.ravel().astype(bool)
            positions = points.reshape(-1, 2)
        inverse = np.linalg.inv(maps[index])
        relative.append(positions @ inverse[1, :2] + inverse[1, 2])
        previous = frames[index]
    rows = np.array(relative)
    travel = np.ptp(np.quantile(rows, [.1, .9], axis=0), axis=0)
    size = max(6, round(short / 30))
    for i in np.argsort(-travel):
        if not valid[i] or travel[i] < short * .09:
            continue
        x, y = centers[i].astype(int) - size // 2
        if x < 0 or y < 0 or x + size > width or y + size > height:
            continue
        try:
            if not find_peaks(times[indices], rows[:, i] * source_height / height):
                continue
            points = track_plate(iter(frames), (x, y, size, size), times=times,
                                 return_points=True, allow_recovery=False, adapt_template=True)
            corrected = points_in_reference(points, maps)[:, 1]
            if np.ptp(np.quantile(corrected, [.1, .9])) < short * .09:
                continue
            if not find_peaks(times, corrected * source_height / height):
                continue
        except ValueError:
            continue
        return (round(x * source_width / width), round(y * source_height / height),
                round(size * source_width / width), round(size * source_height / height))
    return None


def shaft_trial_rank(path):
    """用可见帧数量和末端覆盖排序，避免把短程匹配分数当作整段成功率。"""
    return int(np.count_nonzero(path[:, 1] >= 0)), len(path)


def prefer_stable_shaft(video, source_width, source_height, times, seed, frames, maps):
    # 首帧杆端失锁时先保留中心补充纹理，再考虑沿同一杆身的其他点。
    if times[-1] < 7 or times[-1] > 40 or len(times) > 1800:
        return seed
    _, box, _ = seed

    def full_trial(candidate):
        camera_maps = []
        try:
            path = plate_points(video, candidate, len(times), recovery_times=times,
                                camera_maps=camera_maps, adapt_template=True)
        except PlateTrackingLost as error:
            path = error.points
        try:
            peaks, _ = find_visible_peaks(times[:len(path)], path, camera_maps=camera_maps)
        except ValueError:
            peaks = []
        return shaft_trial_rank(path), len(peaks)

    try:
        previous_rank, previous_count = full_trial(box)
        if previous_rank[0] == len(times):
            return seed

        best = seed
        left, top, width, height = box
        extra_x, extra_y = round(width * .4), round(height * .4)
        expanded = left - extra_x, top - extra_y, width + 2 * extra_x, height + 2 * extra_y
        if left >= extra_x and top >= extra_y and (
                left + width + extra_x <= source_width and top + height + extra_y <= source_height
        ):
            rank, count = full_trial(expanded)
            if rank > previous_rank and count >= max(1, previous_count):
                best, previous_rank, previous_count = (0, expanded, "shaft"), rank, count
                if rank[1] == len(times):
                    return best

        height, width = frames[0].shape
        sx, sy = source_width / width, source_height / height
        seed_x = (box[0] + box[2] / 2) / sx
        seed_y = (box[1] + box[3] / 2) / sy
        size = max(6, round(box[2] / sx))
        reference = np.median(stabilize_samples(frames, maps)[::3], axis=0)
        axis = next((axis for axis, _ in bar_axis_candidates(frames[0], reference, swept=True)
                     if abs(axis[1] + axis[2] * (seed_x - width // 2) - seed_y) < size * .55), None)
        if axis is None:
            return best

        with closing(stream_seed_frames(video, width, height, times)) as samples:
            indices, images = zip(*samples)
        sample_times = times[list(indices)]
        camera = CameraMotion()
        camera_maps = [camera.update(frame) for frame in images]
        _, intercept, slope = axis
        shortlist = []
        for x in range(round(width * .15), round(width * .85), max(4, width // 80)):
            if abs(x - seed_x) < width * .11:
                continue
            y = round(intercept + slope * (x - width // 2))
            left, top = x - size // 2, y - size // 2
            if not (0 <= left <= width - size and 0 <= top <= height - size):
                continue
            patch_box = (left, top, size, size)
            try:
                path = track_plate(iter(images), patch_box, times=sample_times,
                                   return_points=True, adapt_template=True)
                if shaft_trial_rank(path)[0] < len(images) * .9:
                    continue
                rows = points_in_reference(path, camera_maps)[:, 1] * sy
                peaks, _ = find_visible_peaks(sample_times, np.column_stack((path[:, 0], rows)))
                if len(peaks) < max(1, previous_count):
                    continue
            except ValueError:
                continue
            candidate = (round(left * sx), round(top * sy), round(size * sx), round(size * sy))
            shortlist.append((shaft_trial_rank(path), abs(x - seed_x), candidate))

        # 在原片时间轴上重新验证领先候选，筛掉抽帧时碰巧稳定的框。
        for _, _, candidate in sorted(shortlist, reverse=True)[:3]:
            rank, count = full_trial(candidate)
            if rank > previous_rank and count >= max(1, previous_count):
                best, previous_rank, previous_count = (0, candidate, "shaft"), rank, count
                if rank[0] == len(times):
                    break
        return best
    except (ValueError, subprocess.CalledProcessError):
        return seed


def find_initial_plate(video, source_width, source_height, times, *, automatic=False):
    scale = min(.5, 640 / max(source_width, source_height))
    width, height = int(source_width * scale), int(source_height * scale)
    if min(width, height) < 96 or times[-1] < 1:
        return None
    frame_times = np.asarray(times)
    indices = np.unique(frame_times.searchsorted(np.arange(0, min(times[-1], 4.0), .04)))
    frames = read_seed_frames(video, width, height, indices)
    camera = CameraMotion()
    maps = [camera.update(frame) for frame in frames]
    swept = camera_sweeps_sideways(maps, width, height)
    def select(images, timestamps, maps, swept, start):
        box = verified_plate_box(stabilize_samples(images, maps), timestamps, source_width, source_height,
                                 swept=swept, original_frames=images, compare_targets=automatic)
        if box is not None:
            return (start, box, "plate") if automatic else (start, box)
        if automatic:
            box = verified_shaft_box(images, timestamps, maps, source_width, source_height)
            if box is not None:
                return start, box, "shaft"
        return None

    seed = select(frames, frame_times[indices], maps, swept, 0)
    if seed is not None:
        if automatic and seed[2] == "shaft":
            return prefer_stable_shaft(video, source_width, source_height, frame_times, seed, frames, maps)
        return seed
    if times[-1] < 1.5:
        return None

    # 逐步移动四秒验证窗口，同时保留原片帧编号，避免从较晚的起点改写时间轴。
    camera = CameraMotion()
    window = deque()
    last_tested = 0
    with closing(stream_seed_frames(video, width, height, frame_times)) as samples:
        sample = next(samples, None)
        for start_seconds in np.arange(.5, times[-1] - 1.0 + 1e-6, .5):
            while window and frame_times[window[0][0]] < start_seconds:
                window.popleft()
            while sample is not None and frame_times[sample[0]] < start_seconds + 4.0:
                if frame_times[sample[0]] >= start_seconds:
                    index, frame = sample
                    window.append((index, frame, camera.update(frame)))
                sample = next(samples, None)
            if not window or window[0][0] == last_tested:
                continue
            window_indices, images, window_maps = zip(*window)
            last_tested = window_indices[0]
            swept = swept or camera_sweeps_sideways(window_maps, width, height)
            if swept:
                # 从候选起点重新估计镜头移动，避免把取杠时累积的透视误差带进动作窗口。
                window_camera = CameraMotion()
                window_maps = [window_camera.update(frame) for frame in images]
            seed = select(images, frame_times[list(window_indices)], window_maps, swept, last_tested)
            if seed is not None:
                if automatic and seed[2] == "shaft":
                    seed = seek_earlier_shaft(video, source_width, source_height, frame_times, seed)
                    if seed[0] == 0:
                        return prefer_stable_shaft(video, source_width, source_height, frame_times, seed, frames, maps)
                return seed
    return None


def seek_earlier_shaft(video, width, height, times, seed):
    start, (left, top, w, h), mode = seed
    if start > 96 or times[start] > 4:
        return seed
    frames = read_seed_frames(video, width // 2, height // 2, np.arange(start + 1))
    reversed_times = times[start] - times[:start + 1][::-1]
    box = (left // 2, top // 2, (left + w) // 2 - left // 2, (top + h) // 2 - top // 2)
    try:
        backward = track_plate(iter(frames[::-1]), box, times=reversed_times,
                               return_points=True, adapt_template=True)
        if backward[-1, 0] < 0:
            return seed
        _, _, bw, bh = box
        x, y = backward[-1] - np.array([(bw - 1) // 2, (bh - 1) // 2])
        # 倒追到首帧后重新正向追踪，只有再次到达原选点才采用更早起点。
    except ValueError:
        return seed
    shift = max(2, bw // 6)
    # 开口或相邻轴套纹理都可以作参考，只在同一局部区域尝试。
    for offset in (0, -shift, shift):
        try:
            forward = track_plate(iter(frames), (x + offset, y, bw, bh), times=times[:start + 1],
                                  return_points=True, adapt_template=True)
        except ValueError:
            continue
        if np.all(forward >= 0) and np.max(np.abs(forward[-1] - backward[0])) <= max(4, min(bw, bh) // 3):
            return 0, (int((x + offset) * 2), int(y * 2), w, h), mode
    return seed
