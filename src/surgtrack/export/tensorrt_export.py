"""ONNX and TensorRT FP16/INT8 export helpers & real-time latency budgeting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from surgtrack.reid.transformer_reid import build_torch_reid_model


@dataclass(frozen=True)
class HardwareLatencyBudget:
    """Stage-wise latency budget for real-time surgical tracking targets."""

    target_name: str
    target_fps: float
    max_frame_ms: float
    detector_ms: float
    reid_conditional_ms: float
    tracker_kalman_ms: float
    safety_audit_ms: float

    @property
    def total_budget_ms(self) -> float:
        return (
            self.detector_ms
            + self.reid_conditional_ms
            + self.tracker_kalman_ms
            + self.safety_audit_ms
        )

    @property
    def theoretical_fps(self) -> float:
        return 1000.0 / max(1e-3, self.total_budget_ms)


HARDWARE_PROFILES: dict[str, HardwareLatencyBudget] = {
    "rtx4060": HardwareLatencyBudget(
        target_name="NVIDIA RTX 4060 (Desktop / OR Workstation, FP16 TensorRT)",
        target_fps=30.0,
        max_frame_ms=33.3,
        detector_ms=11.5,
        reid_conditional_ms=2.2,
        tracker_kalman_ms=0.8,
        safety_audit_ms=0.3,
    ),
    "jetson_orin": HardwareLatencyBudget(
        target_name="NVIDIA Jetson Orin (Edge OR Cart, INT8/FP16 TensorRT)",
        target_fps=15.0,
        max_frame_ms=66.7,
        detector_ms=34.0,
        reid_conditional_ms=6.5,
        tracker_kalman_ms=1.6,
        safety_audit_ms=0.5,
    ),
}


def export_yolov8_seg_tensorrt(
    weights_path: str | Path,
    imgsz: int = 640,
    half: bool = True,
    int8: bool = False,
    data_yaml: str | None = None,
    workspace_gb: int = 4,
) -> Path:
    """Export YOLOv8-seg PyTorch weights to TensorRT ``.engine``."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(weights_path), task="segment")
    export_kwargs: dict[str, Any] = {
        "format": "engine",
        "imgsz": imgsz,
        "half": half and not int8,
        "int8": int8,
        "workspace": workspace_gb,
        "simplify": True,
    }
    if int8 and data_yaml:
        export_kwargs["data"] = data_yaml

    exported = model.export(**export_kwargs)
    return Path(str(exported))


def export_reid_onnx(
    output_path: str | Path,
    weights_path: str | Path | None = None,
    crop_size: int = 128,
    embed_dim: int = 128,
    opset: int = 17,
) -> Path:
    """Export the Mask-Aware Transformer Re-ID head to dynamic-batch ONNX."""
    import torch

    model = build_torch_reid_model(embed_dim=embed_dim, crop_size=crop_size)
    if weights_path:
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state, strict=False)
    model.eval()

    dummy_crops = torch.randn(1, 3, crop_size, crop_size)
    dummy_masks = torch.ones(1, 1, crop_size, crop_size)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        (dummy_crops, dummy_masks),
        str(out),
        input_names=["crops", "masks"],
        output_names=["embeddings"],
        dynamic_axes={
            "crops": {0: "batch"},
            "masks": {0: "batch"},
            "embeddings": {0: "batch"},
        },
        opset_version=opset,
    )
    return out
