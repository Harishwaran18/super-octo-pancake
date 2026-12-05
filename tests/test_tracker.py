"""Unit tests for ByteTrack two-stage association & Transformer Re-ID occlusion recovery."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.config import ReIDConfig, TrackerConfig
from surgtrack.tracker.bytetrack_reid import SurgTrackTracker
from surgtrack.types import ToolDetection, TrackStatus


def _unit_emb(seed: int) -> list[float]:
    vec = [0.0] * 128
    idx = (seed * 19) % 128
    vec[idx] = 1.0
    vec[(idx + 5) % 128] = 0.4
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


class TestSurgTrackTracker(unittest.TestCase):
    def test_bytetrack_low_conf_recovery(self) -> None:
        tracker = SurgTrackTracker(
            tracker_cfg=TrackerConfig(min_hits=1, high_conf_thresh=0.55, low_conf_thresh=0.20),
            reid_cfg=ReIDConfig(enabled=True),
        )
        # Frame 1: high-confidence detection establishes ID 1
        t1 = tracker.update(
            [
                ToolDetection(
                    (100, 100, 200, 180), 0.90, 2, "large_needle_driver", embedding=_unit_emb(1)
                )
            ]
        )
        self.assertEqual(len(t1), 1)
        self.assertEqual(t1[0].track_id, 1)

        # Frame 2: partial smoke drops detector conf to 0.30 (ByteTrack Stage 2 range)
        t2 = tracker.update([ToolDetection((106, 102, 206, 182), 0.30, 2, "large_needle_driver")])
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0].track_id, 1)
        self.assertEqual(t2[0].status, TrackStatus.ACTIVE)

    def test_long_occlusion_reid_recovery_preserves_id(self) -> None:
        tracker = SurgTrackTracker(
            tracker_cfg=TrackerConfig(
                min_hits=1, max_occlusion_frames=120, reid_spatial_gate_px=300.0
            ),
            reid_cfg=ReIDConfig(enabled=True, max_cosine_distance=0.30),
        )
        # Establish two distinct instruments
        for f in range(5):
            tracks = tracker.update(
                [
                    ToolDetection(
                        (100 + f * 4, 150, 180 + f * 4, 210),
                        0.92,
                        2,
                        "large_needle_driver",
                        embedding=_unit_emb(1),
                    ),
                    ToolDetection(
                        (400, 300, 480, 360), 0.91, 0, "bipolar_forceps", embedding=_unit_emb(2)
                    ),
                ]
            )
        id_map = {tr.class_name: tr.track_id for tr in tracks}
        driver_id = id_map["large_needle_driver"]

        # Occlude large_needle_driver completely behind tissue for 45 frames (1.5s @ 30fps)
        for _ in range(45):
            tracks = tracker.update(
                [
                    ToolDetection(
                        (400, 300, 480, 360), 0.91, 0, "bipolar_forceps", embedding=_unit_emb(2)
                    ),
                ]
            )
        occ = [tr for tr in tracks if tr.track_id == driver_id]
        self.assertEqual(len(occ), 1)
        self.assertEqual(occ[0].status, TrackStatus.OCCLUDED)

        # Re-emerge shifted by 130px on other side of tissue (IoU == 0, only Re-ID can match!)
        tracks = tracker.update(
            [
                ToolDetection(
                    (260, 155, 340, 215), 0.89, 2, "large_needle_driver", embedding=_unit_emb(1)
                ),
                ToolDetection(
                    (400, 300, 480, 360), 0.91, 0, "bipolar_forceps", embedding=_unit_emb(2)
                ),
            ]
        )
        recovered = [tr for tr in tracks if tr.class_name == "large_needle_driver"]
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0].track_id, driver_id)
        self.assertTrue(recovered[0].reid_recovered)
        self.assertGreater(recovered[0].reid_similarity or 0.0, 0.95)

    def test_temporal_class_smoothing(self) -> None:
        tracker = SurgTrackTracker(
            tracker_cfg=TrackerConfig(min_hits=1, class_smoothing_window=7),
            reid_cfg=ReIDConfig(enabled=True),
        )
        for _ in range(5):
            tracker.update(
                [
                    ToolDetection(
                        (100, 100, 180, 160), 0.90, 0, "bipolar_forceps", embedding=_unit_emb(3)
                    )
                ]
            )
        # Single-frame misclassification flicker should be smoothed out
        res = tracker.update(
            [
                ToolDetection(
                    (102, 100, 182, 160), 0.82, 1, "prograsp_forceps", embedding=_unit_emb(3)
                )
            ]
        )
        self.assertEqual(res[0].class_name, "bipolar_forceps")


if __name__ == "__main__":
    unittest.main()
