"""Configuration dataclasses and YAML/JSON config loader for SurgTrack."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DetectorConfig:
    """YOLOv8-seg surgical instrument detector settings."""

    backend: str = "ultralytics"  # ultralytics | onnx | tensorrt | synthetic
    weights_path: str = "weights/yolov8n-seg-surgtrack.pt"
    imgsz: int = 640
    conf_threshold: float = 0.25
    iou_threshold: float = 0.50
    half: bool = True
    device: str = "cuda:0"
    max_det: int = 16


@dataclass
class ReIDConfig:
    """Mask-aware Transformer Re-Identification settings."""

    enabled: bool = True
    weights_path: str | None = None
    embed_dim: int = 128
    crop_size: int = 128
    patch_size: int = 16
    num_heads: int = 4
    num_layers: int = 2
    ema_alpha: float = 0.85
    max_cosine_distance: float = 0.35
    conditional_only: bool = True  # Run Re-ID only on new/unmatched tracks for 30+ FPS


@dataclass
class TrackerConfig:
    """Hybrid ByteTrack + Occlusion Recovery Bank parameters."""

    high_conf_thresh: float = 0.55
    low_conf_thresh: float = 0.20
    iou_match_thresh: float = 0.30
    low_iou_match_thresh: float = 0.20
    min_hits: int = 2
    max_occlusion_frames: int = 150  # 5.0 seconds @ 30 FPS
    reid_spatial_gate_px: float = 280.0
    class_smoothing_window: int = 10
    velocity_damping: float = 0.88


@dataclass
class SafetyConfig:
    """Intraoperative instrument counting & retention alarm parameters."""

    enabled: bool = True
    fps: float = 30.0
    exit_margin_px: float = 36.0
    outward_velocity_thresh: float = 1.0
    occlusion_warning_frames: int = 45  # 1.5s @ 30 FPS
    missing_alarm_frames: int = 120  # 4.0s @ 30 FPS
    min_track_age_for_inventory: int = 5
    audit_log_path: str | None = None


@dataclass
class SurgTrackConfig:
    """Top-level configuration aggregating detector, Re-ID, tracker, and safety."""

    profile_name: str = "rtx4060-30fps"
    frame_width: int = 1280
    frame_height: int = 720
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    reid: ReIDConfig = field(default_factory=ReIDConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(instance: Any, overrides: dict[str, Any]) -> Any:
    for key, value in overrides.items():
        if hasattr(instance, key):
            current = getattr(instance, key)
            if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
                _merge_dataclass(current, value)
            else:
                setattr(instance, key, value)
    return instance


def load_config(path: str | Path | None = None) -> SurgTrackConfig:
    """Load configuration from a YAML or JSON file, falling back to defaults."""
    cfg = SurgTrackConfig()
    if path is None:
        return cfg

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")

    if config_path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml  # type: ignore

            data = yaml.safe_load(text) or {}
        except ImportError:
            data = _parse_simple_yaml(text)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config file: {config_path}")

    return _merge_dataclass(cfg, data)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal fallback parser for flat/nested key:value YAML when PyYAML is absent."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        line = stripped.strip()
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()

        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if not val:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _coerce_scalar(val)
    return root


def _coerce_scalar(val: str) -> Any:
    low = val.lower()
    if low in ("null", "none", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val
