"""Locate bench press repetitions, export an event clip, or align music."""

import argparse
import json
import subprocess
from bisect import bisect_left
from itertools import chain
from pathlib import Path

import numpy as np

if __package__:
    from .camera_motion import CameraMotion, points_in_reference
else:
    from camera_motion import CameraMotion, points_in_reference


PROBE_WIDTH = 56
PLATE_SEARCH_RADIUS = 9
PLATE_MATCH_THRESHOLD = 0.65
PLATE_RECOVERY_THRESHOLD = 0.78
PLATE_RECOVERY_MARGIN = 0.06
PLATE_RECOVERY_FRAMES = 3
PLATE_LONG_RECOVERY_FRAMES = 5
PLATE_SHORT_RECOVERY_SECONDS = 1.25
PLATE_AUTO_RECOVERY_SECONDS = 3.5
PLATE_REVIEW_SEARCH_SECONDS = 5.0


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


def match_plate(frame, template, template_energy, left, top, radius, *, check_distinct=False):
    height, width = template.shape
    frame_height, frame_width = frame.shape
    radius_x, radius_y = radius
    x0, x1 = max(0, left - radius_x), min(frame_width - width, left + radius_x)
    y0, y1 = max(0, top - radius_y), min(frame_height - height, top + radius_y)
    nearby = frame[y0:y1 + height, x0:x1 + width].astype(np.float32)
    if check_distinct and nearby.min() == nearby.max():
        return left, top, 0.0, False
    windows = np.lib.stride_tricks.sliding_window_view(nearby, template.shape)

    # 归一化匹配把亮度与对比度变化的影响减小，保留模板中的纹理关系。
    correlation = np.einsum("ijab,ab->ij", windows, template)
    window_energy = np.einsum("ijab,ijab->ij", windows, windows)
    window_energy -= windows.sum(axis=(-2, -1)) ** 2 / template.size
    scores = correlation / np.sqrt(np.maximum(window_energy * template_energy, 1.0))
    dy, dx = map(int, np.unravel_index(scores.argmax(), scores.shape))
    score = float(scores[dy, dx])
    distinct = False
    if check_distinct and score >= PLATE_RECOVERY_THRESHOLD:
        # 同一个盘心附近的高分像素属于同一候选。只比较离它更远的其他候选。
        separation = max(4, min(width, height) // 3)
        scores[max(0, dy - separation):dy + separation + 1, max(0, dx - separation):dx + separation + 1] = -1
        distinct = score - float(scores.max()) >= PLATE_RECOVERY_MARGIN
    return x0 + dx, y0 + dy, score, distinct


def recover_plate(frames, template, template_energy, left, top, times, missing_index):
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
        x, y, score, distinct = match_plate(frame, template, template_energy, left, top, radius, check_distinct=True)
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


def track_plate(frames, box, *, return_points=False, times=None):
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
    template -= template.mean()
    template_energy = np.square(template).sum()
    if template_energy == 0:
        raise ValueError("The plate box needs a visible edge or texture")

    center_x, center_y = (width - 1) // 2, (height - 1) // 2
    points = [(left + center_x, top + center_y)]
    small_radius = (PLATE_SEARCH_RADIUS, PLATE_SEARCH_RADIUS)
    following = enumerate(frames, start=1)
    for index, frame in following:
        x, y, score, _ = match_plate(frame, template, template_energy, left, top, small_radius)
        if score >= PLATE_MATCH_THRESHOLD:
            left, top = x, y
            points.append((left + center_x, top + center_y))
            continue
        if times is None:
            raise PlateTrackingLost(index + 1, np.array(points))
        recovered, hint = recover_plate(
            chain(((index, frame),), following), template, template_energy, left, top, times, index,
        )
        if not recovered:
            raise PlateTrackingLost(index + 1, np.array(points), hint_frame_number=hint)
        # 遮挡帧没有可观测的位置，保留空缺供后续分段计数和预览。
        points.extend([(-1, -1)] * (recovered[0][0] - index))
        points.extend((x + center_x, y + center_y) for _, x, y, _ in recovered)
        _, left, top, _ = recovered[-1]
    path = np.array(points)
    return path if return_points else path[:, 1]


def plate_points(video, box, frame_count, *, start_frame=0, recovery_times=None, camera_maps=None):
    geometry = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x", str(video),
    ]).decode().strip()
    width, height = map(int, geometry.split("x"))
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
            tracked_points = track_plate(decoded_frames(), scaled_box, return_points=True, times=recovery_times)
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


def find_peaks(times, positions):
    high, low = np.quantile(positions, [0.1, 0.9])
    travel = low - high
    if travel < 20:
        raise ValueError("Bar motion in this crop is too small for this probe")

    # 先确认轨迹进入低位，再接受随后的高位。开头处于高位或顶端小幅晃动都不会单独计数。
    tops = sustained_intervals(times, positions < high + 0.35 * travel, 0.30)
    bottoms = sustained_intervals(times, positions >= high + 0.65 * travel, 0.10)
    low_ends = [stop - 1 for _, stop in bottoms]
    peaks = []
    last_top_end = 0
    for start, stop in tops:
        preceding_low = bisect_left(low_ends, start) - 1
        if preceding_low < 0 or low_ends[preceding_low] < last_top_end:
            continue
        interval = positions[start:stop]
        # 从这次上推进入高位的时段取首个接近顶端的画面。
        near_peak = np.flatnonzero(interval <= interval.min() + 3)
        peaks.append(int(start + near_peak[0]))
        last_top_end = stop
    return peaks


def find_visible_peaks(times, path, *, camera_maps=()):
    # 计数用相对背景的高度，页面仍用原片坐标画出盘心和遮挡区间。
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
