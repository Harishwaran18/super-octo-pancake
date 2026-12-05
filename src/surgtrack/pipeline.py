"""End-to-end SurgTrack pipeline orchestrating detection, tracking, Re-ID, and safety."""

from __future__ import annotations

import time
from typing import Any

from surgtrack.config import SurgTrackConfig, load_config
from surgtrack.detector.yolov8_seg import YOLOv8SegDetector
from surgtrack.safety.instrument_counter import InstrumentSafetyMonitor
from surgtrack.tracker.bytetrack_reid import SurgTrackTracker
from surgtrack.types import FrameResult, ToolDetection


class SurgTrackPipeline:
    """High-level inference pipeline for surgical robotics & video review."""

    def __init__(
        self,
        cfg: SurgTrackConfig | None = None,
        detector: Any | None = None,
    ) -> None:
        self.cfg = cfg or SurgTrackConfig()
        self.detector = detector or YOLOv8SegDetector(self.cfg.detector)
        self.tracker = SurgTrackTracker(
            tracker_cfg=self.cfg.tracker,
            reid_cfg=self.cfg.reid,
        )
        self.safety = InstrumentSafetyMonitor(
            cfg=self.cfg.safety,
            frame_size=(self.cfg.frame_width, self.cfg.frame_height),
        )
        self._frame_idx = 0

    @classmethod
    def from_yaml(cls, config_path: str) -> SurgTrackPipeline:
        return cls(cfg=load_config(config_path))

    def reset(self) -> None:
        self._frame_idx = 0
        self.tracker.reset()
        self.safety.reset()

    def process_detections(
        self,
        detections: list[ToolDetection],
        frame: Any | None = None,
        frame_size: tuple[int, int] | None = None,
    ) -> FrameResult:
        """Run tracking, Re-ID, and safety reconciliation from pre-computed detections."""
        self._frame_idx += 1
        size = frame_size or (self.cfg.frame_width, self.cfg.frame_height)

        t0 = time.perf_counter()
        tracks = self.tracker.update(detections, frame=frame)
        t_track = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        safety_summary = self.safety.update(
            frame_idx=self._frame_idx,
            tracks=tracks,
            frame_size=size,
        )
        t_safety = (time.perf_counter() - t1) * 1000.0

        return FrameResult(
            frame_idx=self._frame_idx,
            frame_size=size,
            detections=detections,
            tracks=tracks,
            safety=safety_summary,
            latency_ms={
                "detector": 0.0,
                "tracker_reid": round(t_track, 3),
                "safety": round(t_safety, 3),
                "total": round(t_track + t_safety, 3),
            },
        )

    def process_frame(self, frame: Any) -> FrameResult:
        """Run full YOLOv8-seg + ByteTrack + Transformer Re-ID + Safety on an image."""
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        detections = self.detector.predict(frame)
        t_det = (time.perf_counter() - t0) * 1000.0

        result = self.process_detections(detections, frame=frame, frame_size=(w, h))
        result.latency_ms["detector"] = round(t_det, 3)
        result.latency_ms["total"] = round(t_det + result.latency_ms["total"], 3)
        return result
