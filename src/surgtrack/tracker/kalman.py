"""Constant-velocity 8-state Kalman filter for surgical instrument bounding boxes.

State vector: ``[cx, cy, aspect_ratio, height, vx, vy, va, vh]``.
Implemented with pure-Python matrix operations so tracking runs identically in
lightweight edge or CI environments even without NumPy, while staying compact
(8x8 fixed dimensions) and sub-millisecond per frame.
"""

from __future__ import annotations

import math


def _zeros(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _eye(n: int) -> list[list[float]]:
    m = _zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    out = _zeros(rows, cols)
    for i in range(rows):
        ai = a[i]
        oi = out[i]
        for k in range(inner):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def _transpose(a: list[list[float]]) -> list[list[float]]:
    rows, cols = len(a), len(a[0])
    return [[a[r][c] for r in range(rows)] for c in range(cols)]


def _matadd(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _matsub(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[a[i][j] - b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def _invert_matrix(m: list[list[float]]) -> list[list[float]]:
    """Gauss-Jordan elimination for small square covariance matrices (4x4)."""
    n = len(m)
    aug = [m[i][:] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            aug[pivot_row][col] = 1e-12
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        inv_pivot = 1.0 / pivot
        for j in range(2 * n):
            aug[col][j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(2 * n):
                aug[r][j] -= factor * aug[col][j]

    return [row[n:] for row in aug]


def bbox_to_xyah(bbox: tuple[float, float, float, float]) -> list[float]:
    """Convert ``(x1, y1, x2, y2)`` to ``[cx, cy, aspect_ratio, height]``."""
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return [cx, cy, w / h, h]


def xyah_to_bbox(xyah: list[float]) -> tuple[float, float, float, float]:
    """Convert ``[cx, cy, aspect_ratio, height]`` to ``(x1, y1, x2, y2)``."""
    cx, cy, a, h = xyah
    h_clamped = max(1.0, h)
    w_clamped = max(1.0, a * h_clamped)
    return (
        cx - 0.5 * w_clamped,
        cy - 0.5 * h_clamped,
        cx + 0.5 * w_clamped,
        cy + 0.5 * h_clamped,
    )


class KalmanBoxTracker:
    """8-state Kalman filter with velocity-damped occlusion prediction."""

    def __init__(
        self,
        initial_bbox: tuple[float, float, float, float],
        velocity_damping: float = 0.88,
    ) -> None:
        self._ndim = 4
        self._dt = 1.0
        self._velocity_damping = velocity_damping

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

        # State transition F (8x8)
        self._F = _eye(8)
        for i in range(4):
            self._F[i][4 + i] = self._dt

        # Observation matrix H (4x8)
        self._H = _zeros(4, 8)
        for i in range(4):
            self._H[i][i] = 1.0

        mean_pos = bbox_to_xyah(initial_bbox)
        self.mean: list[float] = mean_pos + [0.0, 0.0, 0.0, 0.0]

        h = max(1.0, mean_pos[3])
        std = [
            2.0 * self._std_weight_position * h,
            2.0 * self._std_weight_position * h,
            1e-2,
            2.0 * self._std_weight_position * h,
            10.0 * self._std_weight_velocity * h,
            10.0 * self._std_weight_velocity * h,
            1e-5,
            10.0 * self._std_weight_velocity * h,
        ]
        self.covariance: list[list[float]] = _zeros(8, 8)
        for i, s in enumerate(std):
            self.covariance[i][i] = s * s

    def predict(self, occluded: bool = False) -> tuple[float, float, float, float]:
        """Advance state by one frame. Applies velocity damping during occlusion."""
        h = max(1.0, self.mean[3])
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = _zeros(8, 8)
        for i, s in enumerate(std_pos + std_vel):
            motion_cov[i][i] = s * s

        if occluded:
            for i in range(4, 8):
                self.mean[i] *= self._velocity_damping

        mean_col = [[v] for v in self.mean]
        pred_col = _matmul(self._F, mean_col)
        self.mean = [row[0] for row in pred_col]
        self.mean[2] = max(0.05, min(20.0, self.mean[2]))
        self.mean[3] = max(4.0, self.mean[3])

        ft = _transpose(self._F)
        self.covariance = _matadd(_matmul(_matmul(self._F, self.covariance), ft), motion_cov)
        return self.bbox

    def update(self, bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Incorporate an observed bounding box measurement."""
        z = bbox_to_xyah(bbox)
        h = max(1.0, self.mean[3])
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = _zeros(4, 4)
        for i, s in enumerate(std):
            innovation_cov[i][i] = s * s

        ht = _transpose(self._H)
        projected_mean = _matmul(self._H, [[v] for v in self.mean])
        projected_cov = _matadd(
            _matmul(_matmul(self._H, self.covariance), ht),
            innovation_cov,
        )

        # Kalman gain K = P * H^T * S^-1
        s_inv = _invert_matrix(projected_cov)
        kalman_gain = _matmul(_matmul(self.covariance, ht), s_inv)

        innovation = [[z[i] - projected_mean[i][0]] for i in range(4)]
        delta = _matmul(kalman_gain, innovation)
        self.mean = [self.mean[i] + delta[i][0] for i in range(8)]
        self.mean[2] = max(0.05, min(20.0, self.mean[2]))
        self.mean[3] = max(4.0, self.mean[3])

        # P = P - K * S * K^T
        kt = _transpose(kalman_gain)
        self.covariance = _matsub(
            self.covariance,
            _matmul(_matmul(kalman_gain, projected_cov), kt),
        )
        return self.bbox

    def gating_distance(self, bbox: tuple[float, float, float, float]) -> float:
        """Compute squared Mahalanobis distance between predicted box and measurement."""
        z = bbox_to_xyah(bbox)
        h = max(1.0, self.mean[3])
        innovation_cov = _zeros(4, 4)
        for i, s in enumerate(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ]
        ):
            innovation_cov[i][i] = s * s

        ht = _transpose(self._H)
        projected_cov = _matadd(_matmul(_matmul(self._H, self.covariance), ht), innovation_cov)
        s_inv = _invert_matrix(projected_cov)
        diff = [[z[i] - self.mean[i]] for i in range(4)]
        right = _matmul(s_inv, diff)
        dist = sum(diff[i][0] * right[i][0] for i in range(4))
        return max(0.0, dist)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return xyah_to_bbox(self.mean[:4])

    @property
    def velocity(self) -> tuple[float, float]:
        return (self.mean[4], self.mean[5])

    @property
    def speed(self) -> float:
        return math.hypot(self.mean[4], self.mean[5])
