"""Unit tests for the 8-state Kalman box tracker."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.tracker.kalman import KalmanBoxTracker, bbox_to_xyah, xyah_to_bbox


class TestKalmanBoxTracker(unittest.TestCase):
    def test_xyah_roundtrip(self) -> None:
        box = (100.0, 120.0, 220.0, 200.0)
        xyah = bbox_to_xyah(box)
        restored = xyah_to_bbox(xyah)
        for a, b in zip(box, restored, strict=False):
            self.assertAlmostEqual(a, b, places=5)

    def test_constant_velocity_tracks_motion(self) -> None:
        kf = KalmanBoxTracker((100.0, 100.0, 180.0, 160.0))
        for step in range(1, 10):
            kf.predict()
            kf.update((100.0 + step * 10.0, 100.0, 180.0 + step * 10.0, 160.0))

        vx, vy = kf.velocity
        self.assertGreater(vx, 5.0)
        self.assertAlmostEqual(vy, 0.0, delta=1.0)

        pred = kf.predict(occluded=False)
        self.assertGreater(pred[0], 185.0)

    def test_occlusion_velocity_damping(self) -> None:
        kf = KalmanBoxTracker((50.0, 50.0, 130.0, 110.0), velocity_damping=0.5)
        for step in range(1, 6):
            kf.predict()
            kf.update((50.0 + step * 12.0, 50.0, 130.0 + step * 12.0, 110.0))
        vx_before = kf.velocity[0]
        kf.predict(occluded=True)
        vx_after = kf.velocity[0]
        self.assertLess(abs(vx_after), abs(vx_before))


if __name__ == "__main__":
    unittest.main()
