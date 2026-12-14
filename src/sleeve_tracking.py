"""利用同轴的铜色轴套跟踪空杆，支持绕拍和变焦。"""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .camera_motion import CameraMotion, points_in_reference
from .probe_bench_alignment import find_peaks, smooth_rows


@dataclass
class SleeveTrack:
    box: tuple
    points: np.ndarray
    peaks: list


def sleeve_pair(frame):
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (1, 75, 46), (20, 255, 229))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        center, (w, h), angle = cv2.minAreaRect(contour)
        if h > w:
            w, h, angle = h, w, angle - 90
        if h >= 4 and 3.5 * h <= w <= 12 * h and cv2.contourArea(contour) > .48 * w * h:
            candidates.append((np.array(center), w, h, angle))

    # 空杆两端应相隔一段杆身且共轴。优先取投影较大的近端，降低镜中器材的干扰。
    candidates.sort(key=lambda item: item[1] * item[2], reverse=True)
    for near, far in combinations(candidates, 2):
        delta = far[0] - near[0]
        distance = np.linalg.norm(delta)
        length = max(near[1], far[1])
        if not (max(.25 * frame.shape[1], 2.4 * length) <= distance <= 6 * length):
            continue
        if length > 3 * min(near[1], far[1]):
            continue
        axis = np.degrees(np.arctan2(delta[1], delta[0]))
        if all(abs((item[3] - axis + 90) % 180 - 90) <= 8 for item in (near, far)):
            return near
    return None


def long_sleeve(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    copper = cv2.inRange(hsv, (1, 70, 42), (23, 255, 245))
    contours, _ = cv2.findContours(copper, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        center, (length, thickness), angle = cv2.minAreaRect(contour)
        if thickness > length:
            length, thickness, angle = thickness, length, angle - 90
        if (abs((angle + 90) % 180 - 90) <= 35
                and length >= .14 * frame.shape[1] and thickness >= 5
                and 4 * thickness <= length <= 13 * thickness
                and cv2.contourArea(contour) >= .48 * length * thickness):
            candidates.append((np.array(center), length, thickness, angle))

    # 近端轴套可能贴边，远端轮廓也可能与背景连在一起。沿轴心找中间杆身和对侧铜色。
    for center, length, thickness, angle in sorted(candidates, key=lambda item: item[1], reverse=True):
        axis = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        height, width = copper.shape
        for direction in (axis, -axis):
            offsets = np.linspace(.6, 3.1, 101)
            line = np.rint(center + offsets[:, None] * direction * length).astype(int)
            x, y = line.T
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            x, y, offsets = x[inside], y[inside], offsets[inside]
            inner = (offsets >= .65) & (offsets <= 1.8)
            far = offsets >= 1.9
            if np.count_nonzero(inner) < 30 or np.count_nonzero(far) < 12:
                continue
            shaft = hsv[y[inner], x[inner]]
            metallic = (shaft[:, 1] < 62) & (shaft[:, 2] >= 100)
            # 要求对侧有连续的铜色段，拒绝只靠零散暖色像素形成的候选。
            other_end = copper[y[far], x[far]] > 0
            if metallic.mean() >= .55 and np.convolve(other_end.astype(int), np.ones(8), "valid").max() >= 7:
                return center, .94 * length, .84 * thickness, angle
    return None


def match_sleeve(frame, predicted, angle, length, thickness):
    # 每帧只在速度预测点附近比较三个方向，避免把固定纹理当成唯一依据。
    radius, half = int(length * .82), int(length * .61)
    center = np.rint(predicted).astype(int)
    crop = cv2.getRectSubPix(frame, (2 * radius + 1,) * 2, tuple(map(int, center)))
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (0, 52, 42), (21, 255, 240))
    mask = cv2.GaussianBlur(mask, (5, 5), 1.)
    limit = radius - half
    y, x = np.ogrid[-limit:limit+1, -limit:limit+1]
    penalty = .13 * (x*x + y*y) / limit**2
    best = None
    for direction in (angle, angle - 3, angle + 3):
        template = np.zeros((2 * half + 1,) * 2, np.uint8)
        corners = cv2.boxPoints(((half, half), (length, thickness), direction))
        cv2.fillConvexPoly(template, np.rint(corners).astype(np.int32), 255)
        scores = cv2.matchTemplate(mask, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(scores - penalty)
        if best is None or score > best[0]:
            best = score, center + location - limit, direction
    return best


def track_sleeve(video, times):
    if len(times) > 1800:
        return None
    capture = cv2.VideoCapture(str(video))
    points, maps, scores = [], [], []
    try:
        for i in range(len(times)):
            ok, frame = capture.read()
            if not ok:
                return None
            if i == 0:
                height, width = frame.shape[:2]
                scale = min(1., 640 / max(height, width))
                size = round(width * scale), round(height * scale)
                if min(size) < 48:
                    return None
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if i == 0:
                seed = long_sleeve(frame)
                zoom_aware = seed is not None
                if seed is None:
                    seed = sleeve_pair(frame)
                if seed is None:
                    return None
                center, length, thickness, angle = seed
                velocity = np.zeros(2)
                # 近景变焦时更频繁地刷新背景参考帧，避免相邻参考帧尺度差太多。
                camera = CameraMotion(reference_frames=8 if zoom_aware else 18)
            matrix = camera.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if zoom_aware and maps:
                # 先用背景估计变焦对坐标和大小的影响，再搜索杠铃自身的位移。
                delta = matrix @ np.linalg.inv(maps[-1])
                center = delta[:2, :2] @ center + delta[:2, 2]
                angle += np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))
            zoom = np.linalg.norm(matrix[:2, 0]) if zoom_aware else 1.
            if not .35 <= zoom <= 2.5:
                return None
            score, point, angle = match_sleeve(frame, center + velocity, angle, length * zoom, thickness * zoom)
            if score < .35 or np.any(point < 0) or np.any(point >= size):
                return None
            velocity = .55 * (point - center) + .45 * velocity
            center = point
            scores.append(score)
            points.append(point)
            maps.append(matrix)
    finally:
        capture.release()

    if not scores or np.median(scores) < .6:
        return None
    # 镜头移动时仅用相对背景的高度计数，页面画点仍用原视频坐标。
    rows = points_in_reference(np.array(points), maps)[:, 1] / scale
    path = np.rint(np.array(points) / scale).astype(int)
    try:
        # 绕拍时轴套投影会变化。顶端停留期间允许约 4% 行程的高度误差。
        high, low = np.quantile(rows, [.1, .9])
        peaks = find_peaks(
            times, smooth_rows(rows), top_tolerance=max(3, .04 * (low - high)),
            allow_opening_ascent=zoom_aware,
        )
    except ValueError:
        return None
    if not peaks:
        return None
    x, y = map(int, path[0])
    radius = max(6, round(thickness / scale))
    if not (radius <= x <= width - radius and radius <= y <= height - radius):
        return None
    return SleeveTrack((x - radius, y - radius, 2 * radius, 2 * radius), path, peaks)
