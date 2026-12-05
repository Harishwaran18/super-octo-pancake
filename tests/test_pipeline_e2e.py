"""End-to-end integration tests for SurgTrackPipeline and optional PyTorch Re-ID."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.config import SurgTrackConfig
from surgtrack.eval.metrics import evaluate_tracking
from surgtrack.pipeline import SurgTrackPipeline
from surgtrack.types import SafetySeverity, ToolDetection


def _emb(seed: int) -> list[float]:
    vec = [0.0] * 128
    vec[(seed * 13) % 128] = 1.0
    vec[(seed * 13 + 4) % 128] = 0.5
    n = math.sqrt(sum(v * v for v in vec))
    return [v / n for v in vec]


class TestPipelineE2E(unittest.TestCase):
    def test_e2e_occlusion_zero_id_switches_and_retention_alarm(self) -> None:
        cfg = SurgTrackConfig()
        cfg.detector.backend = "synthetic"
        cfg.frame_width = 640
        cfg.frame_height = 480
        cfg.tracker.min_hits = 1
        cfg.tracker.max_occlusion_frames = 80
        cfg.safety.occlusion_warning_frames = 10
        cfg.safety.missing_alarm_frames = 20
        cfg.safety.min_track_age_for_inventory = 3

        pipeline = SurgTrackPipeline(cfg=cfg)
        gt_frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        pred_frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}

        alarm_triggered = False
        recovered_event_seen = False

        for f in range(1, 90):
            dets: list[ToolDetection] = []
            gt_list: list[tuple[int, tuple[float, float, float, float]]] = []

            # Tool 1 occluded frames 25..49, re-emerges frame 50+
            if not (25 <= f < 50):
                b1 = (120.0 + f * 2.5, 200.0, 190.0 + f * 2.5, 250.0)
                dets.append(ToolDetection(b1, 0.91, 2, "large_needle_driver", embedding=_emb(1)))
                gt_list.append((1, b1))

            # Tool 2 vanishes mid-frame at f >= 55 without exiting edge -> triggers alarm
            if f < 55:
                b2 = (300.0, 240.0, 360.0, 290.0)
                dets.append(ToolDetection(b2, 0.88, 5, "clip_applier", embedding=_emb(2)))
                gt_list.append((2, b2))

            res = pipeline.process_detections(dets, frame_size=(640, 480))
            gt_frames[f] = gt_list
            pred_frames[f] = [
                (tr.track_id, tr.bbox) for tr in res.tracks if tr.time_since_update == 0
            ]
            if res.safety.alarm_active and res.safety.highest_severity == SafetySeverity.CRITICAL:
                alarm_triggered = True
            if any(ev.event_type == "INSTRUMENT_RECOVERED" for ev in res.safety.new_events):
                recovered_event_seen = True

        report = evaluate_tracking(gt_frames, pred_frames)
        self.assertEqual(report.id_switches, 0)
        self.assertAlmostEqual(report.occlusion_recovery_rate, 1.0)
        self.assertTrue(recovered_event_seen)
        self.assertTrue(alarm_triggered)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch not installed")
    def test_torch_reid_forward_shape(self) -> None:
        import torch

        from surgtrack.reid.transformer_reid import build_torch_reid_model

        model = build_torch_reid_model(embed_dim=128, crop_size=128)
        crops = torch.rand(2, 3, 128, 128)
        masks = torch.ones(2, 1, 128, 128)
        out = model(crops, masks)
        self.assertEqual(tuple(out.shape), (2, 128))


if __name__ == "__main__":
    unittest.main()
