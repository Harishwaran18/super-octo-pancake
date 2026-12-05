"""Tests for multi-center dataset adapters, taxonomy mapping, and MOT metrics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.datasets.adapters import MultiCenterSampler, SurgicalSequence, load_cholectrack_json
from surgtrack.datasets.taxonomy import HARMONIZED_INSTRUMENT_CLASSES, map_label
from surgtrack.eval.metrics import evaluate_tracking


class TestDatasetsAndMetrics(unittest.TestCase):
    def test_harmonized_taxonomy_across_all_datasets(self) -> None:
        self.assertEqual(len(HARMONIZED_INSTRUMENT_CLASSES), 7)
        self.assertEqual(map_label("endovis2017", "Large Needle Driver")[1], "large_needle_driver")
        self.assertEqual(
            map_label("endovis2018", "monopolar_curved_scissors")[1], "monopolar_curved_scissors"
        )
        self.assertEqual(map_label("cholectrack20", "clipper")[1], "clip_applier")
        self.assertEqual(map_label("m2cai16", "bipolar")[1], "bipolar_forceps")
        self.assertEqual(map_label("autolaparo", "needle holder")[1], "large_needle_driver")

    def test_cholectrack_json_loader_and_multicenter_sampler(self) -> None:
        payload = {
            "images": [
                {"id": 1, "frame_index": 0, "width": 1280, "height": 720},
                {"id": 2, "frame_index": 1, "width": 1280, "height": 720},
            ],
            "categories": [{"id": 1, "name": "bipolar"}, {"id": 2, "name": "clipper"}],
            "annotations": [
                {
                    "id": 10,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": [100, 100, 80, 60],
                    "track_id": 7,
                },
                {
                    "id": 11,
                    "image_id": 2,
                    "category_id": 2,
                    "bbox": [200, 150, 70, 50],
                    "track_id": 9,
                    "occluded": True,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "ct_sample.json"
            p.write_text(json.dumps(payload), encoding="utf-8")
            seq1 = load_cholectrack_json(p, center_id="hospital_a")
            seq2 = SurgicalSequence("ev_01", "endovis2018", "hospital_b", "nephrectomy", 1280, 720)
            sampler = MultiCenterSampler([seq1, seq2], seed=7)
            batch = sampler.sample_balanced_batch(6)
            self.assertEqual(seq1.num_frames, 2)
            self.assertEqual(len(batch), 6)
            self.assertEqual(sampler.centers, ["hospital_a", "hospital_b"])

    def test_mot_metrics_and_occlusion_recovery_rate(self) -> None:
        gt = {
            0: [(1, (100, 100, 160, 160))],
            1: [(1, (105, 100, 165, 160))],
            # Occlusion gap at frame 2
            3: [(1, (120, 100, 180, 160))],
        }
        pred_perfect = {
            0: [(10, (100, 100, 160, 160))],
            1: [(10, (105, 100, 165, 160))],
            3: [(10, (120, 100, 180, 160))],
        }
        report = evaluate_tracking(gt, pred_perfect)
        self.assertEqual(report.id_switches, 0)
        self.assertAlmostEqual(report.mota, 1.0)
        self.assertAlmostEqual(report.idf1, 1.0)
        self.assertEqual(report.occlusion_events, 1)
        self.assertAlmostEqual(report.occlusion_recovery_rate, 1.0)


if __name__ == "__main__":
    unittest.main()
