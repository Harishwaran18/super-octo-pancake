"""SurgTrack: Real-time occlusion-resilient surgical tool tracking & safety."""

from surgtrack.config import SurgTrackConfig, load_config
from surgtrack.pipeline import SurgTrackPipeline
from surgtrack.safety.instrument_counter import InstrumentSafetyMonitor
from surgtrack.tracker.bytetrack_reid import SurgTrackTracker
from surgtrack.types import (
    FrameResult,
    SafetyEvent,
    SafetySeverity,
    SafetySummary,
    ToolDetection,
    TrackedInstrument,
    TrackStatus,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FrameResult",
    "InstrumentSafetyMonitor",
    "SafetyEvent",
    "SafetySeverity",
    "SafetySummary",
    "SurgTrackConfig",
    "SurgTrackPipeline",
    "SurgTrackTracker",
    "ToolDetection",
    "TrackStatus",
    "TrackedInstrument",
    "load_config",
]
