"""Estimate camera motion from background features across the frame."""

import cv2
import numpy as np


class CameraMotion:
    def __init__(self, reference_frames=18):
        self.frame = None
        self.features = None
        self.reference_map = np.eye(3)
        self.last_map = np.eye(3)
        self.age = 0
        self.reference_frames = reference_frames

    def set_reference(self, frame):
        self.frame = frame
        self.reference_map = self.last_map
        self.age = 0
        # 从不同区域取特征，减少某个路人或杠铃单独主导镜头估计的机会。
        features = []
        height, width = frame.shape
        y_edges = np.linspace(0, height, 4, dtype=int)
        x_edges = np.linspace(0, width, 5, dtype=int)
        for top, bottom in zip(y_edges[:-1], y_edges[1:]):
            for left, right in zip(x_edges[:-1], x_edges[1:]):
                corners = cv2.goodFeaturesToTrack(frame[top:bottom, left:right], 14, .02, 5)
                if corners is not None:
                    features.append(corners + np.float32([left, top]))
        self.features = np.concatenate(features) if features else None

    def update(self, image):
        height, width = image.shape
        if min(height, width) < 48 or np.ptp(image) < 8:
            return self.last_map
        scale = min(1.0, 320 / width)
        frame = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        if self.features is None or len(self.features) < 12:
            self.set_reference(frame)
            return self.last_map

        self.age += 1
        following, found, _ = cv2.calcOpticalFlowPyrLK(self.frame, frame, self.features, None)
        if following is None or found.sum() < 12:
            return self.last_map
        previous = self.features[found.ravel() == 1]
        following = following[found.ravel() == 1]
        backward, returned, _ = cv2.calcOpticalFlowPyrLK(frame, self.frame, following, None)
        if backward is None:
            return self.last_map
        consistent = (returned.ravel() == 1) & (np.linalg.norm(backward - previous, axis=2).ravel() < 1)
        previous, following = previous[consistent], following[consistent]
        if len(previous) < 12:
            return self.last_map

        transform, inliers = cv2.estimateAffinePartial2D(previous, following, ransacReprojThreshold=1.4)
        if transform is None or inliers.sum() < max(12, .55 * len(previous)):
            return self.last_map
        coverage = np.ptp(previous[inliers.ravel() == 1, 0], axis=0)
        if np.any(coverage < np.array(frame.shape[::-1]) * [.4, .35]):
            return self.last_map

        # 矩阵把参考帧坐标映射到当前帧。遮挡时保留上一次有足够背景支持的估计。
        transform[:, 2] /= scale
        self.last_map = np.vstack((transform, [0, 0, 1])) @ self.reference_map
        if self.age >= self.reference_frames:
            self.set_reference(frame)
        return self.last_map


def stabilize_samples(frames, maps):
    reference = np.linalg.inv(maps[0])
    height, width = frames[0].shape
    corners = np.array([[0, 0, 1], [width, 0, 1], [0, height, 1], [width, height, 1]])
    stabilized = []
    for frame, matrix in zip(frames, maps):
        shift = (matrix @ reference)[:2]
        if np.max(np.abs(corners @ shift.T - corners[:, :2])) >= 1:
            frame = cv2.warpAffine(frame, shift, (width, height), dst=frames[0].copy(),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_TRANSPARENT)
        stabilized.append(frame)
    return np.stack(stabilized)


def points_in_reference(points, maps):
    corrected = points.astype(float)
    visible = points[:, 1] >= 0
    if not np.any(visible):
        return corrected
    coordinates = np.column_stack((points[visible], np.ones(visible.sum())))
    inverse = np.linalg.inv(np.asarray(maps[:len(points)])[visible])
    corrected[visible] = np.einsum("ijk,ik->ij", inverse, coordinates)[:, :2]
    return corrected
