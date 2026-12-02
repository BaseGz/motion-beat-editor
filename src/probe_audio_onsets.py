"""Find candidate sound attacks near a chosen time in a local audio file."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16_000
WINDOW = 512
HOP = 80


def onset_candidates(path, target, radius):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
        "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "f32le", "pipe:1",
    ])
    samples = np.frombuffer(raw, dtype=np.float32)
    if not 0 <= target < len(samples) / SAMPLE_RATE:
        raise ValueError("The target time must be inside the audio")

    # 多读搜索窗口两侧的音频，避免用一小段音频决定各频段的常见强度。
    first = max(0, int((target - radius - 3) * SAMPLE_RATE))
    last = min(len(samples), int((target + radius + 3) * SAMPLE_RATE))
    if last - first < WINDOW + 3 * HOP:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(samples[first:last], WINDOW)[::HOP]
    magnitude = np.abs(np.fft.rfft(frames * np.hanning(WINDOW), axis=1))
    # 只统计频谱能量往上跳的部分，找声音开始的瞬间。
    growth = np.maximum(0, np.diff(np.log1p(magnitude), axis=0))
    frequencies = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)

    bands = []
    for low, high in [(45, 190), (190, 1700), (1700, 6900)]:
        growth_in_band = growth[:, (low <= frequencies) & (frequencies < high)].mean(axis=1)
        smooth = np.convolve(growth_in_band, [0.25, 0.5, 0.25], mode="same")
        bands.append(smooth / max(np.quantile(smooth, 0.85), 1e-8))
    # 稍微强调低频，让明显的低频冲击更容易进入候选。
    strength = (bands[0] * 2 + bands[1] + bands[2]) / 4
    times = (first + (np.arange(len(strength)) + 1) * HOP + WINDOW / 2) / SAMPLE_RATE

    peaks = np.flatnonzero((strength[1:-1] >= strength[:-2]) & (strength[1:-1] > strength[2:])) + 1
    candidates = []
    for i in peaks[np.argsort(strength[peaks])[::-1]]:
        time = float(times[i])
        if abs(time - target) > radius or strength[i] < 0.4:
            continue
        if all(abs(time - candidate["seconds"]) >= 0.085 for candidate in candidates):
            candidates.append({"seconds": round(time, 3), "strength": round(float(strength[i]), 3)})
        if len(candidates) == 6:
            break
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("music", type=Path)
    parser.add_argument("--around", type=float, required=True)
    parser.add_argument("--radius", type=float, default=0.75)
    args = parser.parse_args()
    if not np.isfinite(args.around) or not np.isfinite(args.radius) or args.radius <= 0:
        parser.error("Specify a finite target and a positive radius in seconds")
    print(json.dumps(onset_candidates(args.music, args.around, args.radius), indent=2))


if __name__ == "__main__":
    main()
