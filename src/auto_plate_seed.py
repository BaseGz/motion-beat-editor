"""Find an initial plate tracking box in fixed-camera barbell footage."""

import subprocess
from collections import deque
from contextlib import closing

import numpy as np

from .camera_motion import CameraMotion, stabilize_samples
from .probe_bench_alignment import find_peaks, track_plate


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


def stream_seed_frames(video, width, height, times):
    intervals = np.diff(times)
    stride = max(1, round(.04 / np.median(intervals[intervals > 0])))
    indices = range(0, len(times), stride)
    frame_size = width * height
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn",
        "-vf", f"select='not(mod(n,{stride}))',scale={width}:{height},format=gray",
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


def moving_bar_axis(first, background):
    height, width = first.shape
    x = np.arange(round(width * .12), round(width * .9), 3)
    y = np.arange(round(height * .06), round(height * .83))[:, None]
    shift = max(3, round(height * .012))
    # 静止器械的亮线会留在背景里。用亮线和画面变化共同给杆身打分。
    ridge = np.maximum(first[shift:-shift] - (first[:-2 * shift] + first[2 * shift:]) / 2, 0)
    signal = np.pad(ridge * np.clip(abs(first[shift:-shift] - background[shift:-shift]) / 16, 0, 1),
                    ((shift, shift), (0, 0)))
    best = (0.0, 0, 0.0)
    for slope in np.linspace(-.225, .225, 37):
        rows = y + np.rint((x - width // 2) * slope).astype(int)
        response = np.maximum.reduce([signal[(rows + offset).clip(0, height - 1), x] for offset in (-1, 0, 1)])
        scores = np.minimum(response, 65).mean(axis=1)
        index = int(scores.argmax())
        if scores[index] > best[0]:
            best = float(scores[index]), int(y[index, 0]), float(slope)
    return best, signal


def plate_candidates(axis, signal, motion, box_width, box_height):
    score, intercept, slope = axis
    if score < 15:
        return []
    height, width = motion.shape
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
            if disk_motion >= 20 and shaft >= 14:
                support = disk_motion ** .65 * shaft ** .35 * (1 - .45 * min(beam[outward].mean() / shaft, 1))
                side_candidates.append((float(support), (position - box_width // 2, int(top), box_width, box_height)))
        candidates.extend(sorted(side_candidates, reverse=True)[:4])
    return [box for _, box in sorted(candidates, reverse=True)]


def verified_plate_box(frames, sample_times, source_width, source_height):
    height, width = frames.shape[1:]
    if np.ptp(frames[0]) < 8:
        return None
    low, background, high = np.quantile(frames[::3], [.15, .5, .85], axis=0)
    axis, signal = moving_bar_axis(frames[0], background)
    box_scale = min(width / 603, height / 439)
    box_width = max(10, round(36 * box_scale))
    box_height = max(10, round(44 * box_scale))
    for box in plate_candidates(axis, signal, high - low, box_width, box_height):
        try:
            rows = track_plate(iter(frames), box)
            if not find_peaks(sample_times, rows * (source_height / height)):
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


def find_initial_plate(video, source_width, source_height, times):
    scale = min(.5, 640 / max(source_width, source_height))
    width, height = int(source_width * scale), int(source_height * scale)
    if min(width, height) < 96 or times[-1] < 1:
        return None
    frame_times = np.asarray(times)
    indices = np.unique(frame_times.searchsorted(np.arange(0, min(times[-1], 4.0), .04)))
    frames = read_seed_frames(video, width, height, indices)
    camera = CameraMotion()
    first_box = verified_plate_box(stabilize_samples(frames, [camera.update(frame) for frame in frames]),
                                   frame_times[indices], source_width, source_height)
    if first_box is not None:
        return 0, first_box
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
            window_indices, images, maps = zip(*window)
            last_tested = window_indices[0]
            box = verified_plate_box(stabilize_samples(images, maps), frame_times[list(window_indices)],
                                     source_width, source_height)
            if box is not None:
                return last_tested, box
    return None
