"""Unit tests for the OR Instrument Counting & Retention Safety Layer."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.config import SafetyConfig
from surgtrack.safety.instrument_counter import InstrumentSafetyMonitor
from surgtrack.types import SafetySeverity, TrackedInstrument, TrackStatus


def _track(
    tid: int,
    bbox: tuple[float, float, float, float],
    age: int = 10,
    velocity: tuple[float, float] = (0.0, 0.0),
    reid_recovered: bool = False,
) -> TrackedInstrument:
    return TrackedInstrument(
        track_id=tid,
        bbox=bbox,
        class_id=0,
        class_name="bipolar_forceps",
        confidence=0.90,
        status=TrackStatus.ACTIVE,
        age_frames=age,
        time_since_update=0,
        reid_recovered=reid_recovered,
        velocity=velocity,
    )


class TestInstrumentSafetyMonitor(unittest.TestCase):
    def test_safe_trocar_boundary_exit_produces_no_alarm(self) -> None:
        monitor = InstrumentSafetyMonitor(
            cfg=SafetyConfig(exit_margin_px=40.0, min_track_age_for_inventory=3),
            frame_size=(640, 480),
        )
        # Tool visible in inventory, then moves to left boundary and exits
        for f in range(1, 5):
            monitor.update(f, [_track(1, (80.0, 200.0, 160.0, 260.0), age=f)])
        monitor.update(5, [_track(1, (10.0, 200.0, 90.0, 260.0), age=5, velocity=(-6.0, 0.0))])

        # Frame 6: tool has exited through left port
        summary = monitor.update(6, [])
        self.assertEqual(summary.exited_safely, 1)
        self.assertEqual(summary.expected_in_field, 0)
        self.assertFalse(summary.alarm_active)
        self.assertEqual(summary.highest_severity, SafetySeverity.OK)

    def test_intra_frame_disappearance_triggers_warning_then_alarm_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            audit_file = Path(tmpdir) / "safety_audit.jsonl"
            monitor = InstrumentSafetyMonitor(
                cfg=SafetyConfig(
                    fps=30.0,
                    exit_margin_px=30.0,
                    occlusion_warning_frames=3,
                    missing_alarm_frames=6,
                    min_track_age_for_inventory=3,
                    audit_log_path=str(audit_file),
                ),
                frame_size=(640, 480),
            )
            # Establish tool firmly inside center of surgical field
            for f in range(1, 6):
                monitor.update(f, [_track(1, (260.0, 200.0, 340.0, 260.0), age=f)])

            # Tool vanishes mid-frame (no edge exit!)
            s_warn = None
            for f in range(6, 9):
                s_warn = monitor.update(f, [])
            assert s_warn is not None
            self.assertEqual(s_warn.highest_severity, SafetySeverity.WARNING)
            self.assertFalse(s_warn.alarm_active)

            # Exceeds missing_alarm_frames -> CRITICAL ALARM
            s_alarm = None
            for f in range(9, 13):
                s_alarm = monitor.update(f, [])
            assert s_alarm is not None
            self.assertTrue(s_alarm.alarm_active)
            self.assertEqual(s_alarm.unaccounted_missing, 1)
            self.assertEqual(s_alarm.highest_severity, SafetySeverity.CRITICAL)

            # Tool re-identified -> alarm clears and RECOVERED event emitted
            s_rec = monitor.update(
                13, [_track(1, (275.0, 205.0, 355.0, 265.0), age=13, reid_recovered=True)]
            )
            self.assertFalse(s_rec.alarm_active)
            self.assertEqual(s_rec.unaccounted_missing, 0)
            self.assertEqual(s_rec.highest_severity, SafetySeverity.RECOVERED)

            lines = [
                json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()
            ]
            event_types = [entry["event_type"] for entry in lines]
            self.assertIn("PROLONGED_OCCLUSION_WARNING", event_types)
            self.assertIn("MISSING_INSTRUMENT_ALARM", event_types)
            self.assertIn("INSTRUMENT_RECOVERED", event_types)


if __name__ == "__main__":
    unittest.main()
