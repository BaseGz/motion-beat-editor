"""Check barbell timing in a fixed camera clip and align it to a chosen music time."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


PROBE_WIDTH = 56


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


def bar_rows(video, roi, frame_count):
    left, top, width, height = roi
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an", "-sn",
        "-vf", f"crop={width}:{height}:{left}:{top},scale={PROBE_WIDTH}:{height},format=gray",
        "-fps_mode", "passthrough", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, PROBE_WIDTH)
    if len(frames) != frame_count:
        raise ValueError("Decoded frames do not match the timestamp count")

    rows = frames.mean(axis=2)
    # 固定机位下，减去每行的时间中位亮度，让上下移动的杠铃亮线更突出。
    residual = rows - np.median(rows, axis=0)
    band = np.lib.stride_tricks.sliding_window_view(residual, 9, axis=1).mean(axis=-1)
    positions = band.argmax(axis=1) + top + 4
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(positions, 4, mode="edge"), 9)
    return np.median(windows, axis=1)


def find_peaks(times, positions):
    high, low = np.quantile(positions, [0.1, 0.9])
    if low - high < 20:
        raise ValueError("Bar motion in this crop is too small for this probe")

    # 每段持续接近高位的轨迹只记作一次推举候选。
    near_top = positions < high + 0.35 * (low - high)
    changes = np.flatnonzero(np.diff(near_top.astype(int), prepend=0, append=0))
    peaks = []
    for start, stop in zip(changes[::2], changes[1::2]):
        if start == 0 or times[stop - 1] - times[start] < 0.30:
            continue
        interval = positions[start:stop]
        # 到顶时可能停留多帧，首版取首次进入最高点 3 像素范围的那一帧。
        near_peak = np.flatnonzero(interval <= interval.min() + 3)
        peaks.append(int(start + near_peak[0]))
    return peaks


def render(video, music, output, audio_start):
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(video),
        "-ss", f"{audio_start:.6f}", "-i", str(music),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "fast",
        "-crf", "19", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        str(output),
    ], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--roi", nargs=4, type=int, required=True, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--rep", type=int, default=3)
    parser.add_argument("--music", type=Path)
    parser.add_argument("--song-time", type=float, default=67.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rep < 1 or args.roi[2] < 2 or args.roi[3] < 9:
        parser.error("Use a positive rep number and a crop at least 2 × 9 px")
    if args.output and args.music is None:
        parser.error("Rendering requires --music")

    times = frame_times(args.video)
    positions = bar_rows(args.video, args.roi, len(times))
    peaks = find_peaks(times, positions)
    if args.rep > len(peaks):
        raise ValueError(f"Only {len(peaks)} candidate repetitions found")

    frame = peaks[args.rep - 1]
    # 配乐从这个位置开始播放，指定的音乐时间就会和视频顶点同时出现。
    audio_start = args.song_time - times[frame]
    if args.output:
        if audio_start < 0:
            raise ValueError("Music would need silence before its start for this alignment")
        render(args.video, args.music, args.output, audio_start)
    print(json.dumps({
        "candidates_seconds": [round(float(times[i]), 6) for i in peaks],
        "reference_frame_index": frame,
        "video_peak_seconds": round(float(times[frame]), 6),
        "song_target_seconds": args.song_time,
        "audio_start_seconds": round(float(audio_start), 6),
    }, indent=2))


if __name__ == "__main__":
    main()
