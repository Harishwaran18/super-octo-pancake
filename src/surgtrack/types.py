"""Core data structures for SurgTrack detection, tracking, and safety auditing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TrackStatus(str, Enum):
    """Lifecycle states for a tracked surgical instrument."""

    TENTATIVE = "tentative"
    ACTIVE = "active"
    OCCLUDED = "occluded"
    EXITED = "exited"
    LOST = "lost"


class SafetySeverity(str, Enum):
    """Alert severity levels emitted by the OR instrument counting layer."""

    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"
    RECOVERED = "recovered"


@dataclass
class ToolDetection:
    """Single per-frame instrument segmentation & detection output.

    Attributes:
        bbox: Bounding box in ``[x1, y1, x2, y2]`` pixel coordinates.
        confidence: Detector confidence score in ``[0.0, 1.0]``.
        class_id: Harmonized integer class index.
        class_name: Human-readable instrument name.
        mask: Optional 2D binary/float segmentation mask or polygon points.
        embedding: Optional L2-normalized Re-ID descriptor vector.
    """

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    mask: Any | None = None
    embedding: list[float] | None = None

    @property
    def area(self) -> float:
        w = max(0.0, self.bbox[2] - self.bbox[0])
        h = max(0.0, self.bbox[3] - self.bbox[1])
        return w * h

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5)


@dataclass
class TrackedInstrument:
    """State snapshot of a tracked surgical tool for a given frame."""

    track_id: int
    bbox: tuple[float, float, float, float]
    class_id: int
    class_name: str
    confidence: float
    status: TrackStatus
    age_frames: int
    time_since_update: int
    reid_recovered: bool = False
    reid_similarity: float | None = None
    mask: Any | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    history: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class SafetyEvent:
    """Auditable event emitted by the intraoperative instrument counting layer."""

    frame_idx: int
    timestamp_sec: float
    event_type: str
    severity: SafetySeverity
    track_id: int
    class_name: str
    message: str
    last_bbox: tuple[float, float, float, float]
    expected_count: int
    visible_count: int
    occluded_count: int
    unaccounted_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "event_type": self.event_type,
            "severity": self.severity.value,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "message": self.message,
            "last_bbox": [round(v, 2) for v in self.last_bbox],
            "expected_count": self.expected_count,
            "visible_count": self.visible_count,
            "occluded_count": self.occluded_count,
            "unaccounted_count": self.unaccounted_count,
        }


@dataclass
class SafetySummary:
    """Per-frame instrument count reconciliation and alarm status."""

    frame_idx: int
    expected_in_field: int
    active_visible: int
    occluded_pending: int
    exited_safely: int
    unaccounted_missing: int
    alarm_active: bool
    highest_severity: SafetySeverity
    active_alarms: list[SafetyEvent] = field(default_factory=list)
    new_events: list[SafetyEvent] = field(default_factory=list)


@dataclass
class FrameResult:
    """Complete pipeline output for a single surgical video frame."""

    frame_idx: int
    frame_size: tuple[int, int]
    detections: list[ToolDetection]
    tracks: list[TrackedInstrument]
    safety: SafetySummary
    latency_ms: dict[str, float] = field(default_factory=dict)
