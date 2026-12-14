"""在原跟踪点失锁后尝试切换到同一根杠铃上的新点。"""

from bisect import bisect_left

import cv2
import numpy as np

from .auto_plate_seed import read_seed_frames
from .camera_motion import points_in_reference
from .probe_bench_alignment import PlateTrackingLost, plate_points
from .tracking_assist import assisted_seed, encode_preview


def merge_bar_paths(times, primary, primary_fixed, alternate, alternate_fixed, alternate_start, loss):
    end = alternate_start + len(alternate)
    if end <= loss + 1 or end < len(primary):
        return None
    switched = max(loss + 1, alternate_start)
    keep_until = loss
    adjustment = None
    earliest = bisect_left(times, times[loss] - .2)
    for cut in range(loss, max(earliest, alternate_start + 6) - 1, -1):
        overlap = max(alternate_start, bisect_left(times, times[cut] - .75))
        local_start, local_cut = overlap - alternate_start, cut - alternate_start
        if cut - overlap < 6 or times[cut - 1] - times[overlap] < .15:
            continue
        if np.any(primary[overlap:cut, 1] < 0) or np.any(alternate[local_start:local_cut + 1, 1] < 0):
            continue
        old_rows = primary_fixed[overlap:cut, 1]
        new_rows = alternate_fixed[local_start:local_cut, 1]
        if min(np.ptp(old_rows), np.ptp(new_rows)) < 12:
            continue
        # 旧点可能在正式失锁前已漂移，最多回退 0.2 秒找最近一次可靠交接。
        difference = old_rows - new_rows
        center = np.median(difference)
        if np.quantile(np.abs(difference - center), .9) <= 6 and abs(difference[-1] - center) <= 6:
            adjustment = center
            switched = keep_until = cut
            break
    # 证据不足时留下空缺，计数器不能跨空缺补出一个动作。
    points = np.full((end, 2), -1, dtype=int)
    rows = np.full(end, -1., dtype=float)
    points[:keep_until] = primary[:keep_until]
    rows[:keep_until] = primary_fixed[:keep_until, 1]
    points[switched:] = alternate[switched - alternate_start:]
    rows[switched:] = alternate_fixed[switched - alternate_start:, 1] + (adjustment if adjustment is not None else 0)
    visible = np.flatnonzero(points[switched:, 1] >= 0)
    if not len(visible):
        return None
    return points, rows, switched + int(visible[0])


def try_bar_relay(video, width, height, times, start, primary, maps, loss, select):
    if loss == 0 or times[-1] - times[start + loss] < .6:
        return None
    fixed = points_in_reference(primary / 2, maps) * 2
    last_visible = start + loss - 1
    scale = min(.5, 640 / max(width, height))
    frame = read_seed_frames(video, round(width * scale), round(height * scale), [last_visible])[0]
    reference = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    original = tuple(np.rint(primary[loss - 1] * scale).astype(int))
    cv2.circle(reference, original, 12, (0, 220, 255), 2)
    cv2.putText(reference, f"{times[last_visible]:.3f}s", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 1)
    image = encode_preview(reference)
    if image is None:
        return None
    loss_frame = start + loss
    search_start = max(start, bisect_left(times, times[loss_frame] - 1.))
    candidate = assisted_seed(video, width, height, times, select, include_candidate_details=True,
                              search_start=search_start, relay_reference=image,
                              continue_past=bisect_left(times, times[loss_frame] + .4))
    if candidate is None:
        return None
    alternate_start = candidate["start_frame"]
    alternate_maps = []
    try:
        alternate = plate_points(
            video, candidate["box"], len(times), start_frame=alternate_start,
            recovery_times=times[alternate_start:], camera_maps=alternate_maps,
            adapt_template=candidate["tracking"] == "shaft", local_features=candidate["tracking"] == "feature",
        )
    except PlateTrackingLost as error:
        alternate = error.points
    if alternate_start - start < len(maps):
        # 两次跟踪各有参考帧，有重叠时将备用轨迹换到原来的参考坐标。
        alternate_maps = np.asarray(alternate_maps) @ maps[alternate_start - start]
    alternate_fixed = points_in_reference(alternate / 2, alternate_maps) * 2
    return merge_bar_paths(times[start:], primary, fixed, alternate, alternate_fixed, alternate_start - start, loss)
