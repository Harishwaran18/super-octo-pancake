"""Latency & FPS benchmark script for RTX 4060 (30 FPS) and Jetson Orin (15 FPS)."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.config import SurgTrackConfig  # noqa: E402
from surgtrack.export.tensorrt_export import HARDWARE_PROFILES  # noqa: E402
from surgtrack.pipeline import SurgTrackPipeline  # noqa: E402
from surgtrack.types import ToolDetection  # noqa: E402


def run_tracker_stress_benchmark(num_frames: int = 600, num_tools: int = 4) -> dict[str, float]:
    """Measure CPU overhead of ByteTrack + Re-ID gallery + Safety monitor."""
    cfg = SurgTrackConfig()
    cfg.detector.backend = "synthetic"
    pipeline = SurgTrackPipeline(cfg=cfg)

    t_start = time.perf_counter()
    for fidx in range(num_frames):
        dets: list[ToolDetection] = []
        for tid in range(num_tools):
            # Simulate brief periodic occlusion on tool 0
            if tid == 0 and 150 <= fidx < 195:
                continue
            cx = 220.0 + tid * 210.0 + 45.0 * math.sin(fidx * 0.05 + tid)
            cy = 240.0 + 35.0 * math.cos(fidx * 0.04 + tid)
            emb = [0.0] * 128
            emb[(tid * 11) % 128] = 1.0
            emb[(tid * 11 + 1) % 128] = 0.25
            dets.append(
                ToolDetection(
                    bbox=(cx - 60, cy - 35, cx + 60, cy + 35),
                    confidence=0.88 if fidx % 12 != 0 else 0.38,
                    class_id=tid,
                    class_name=f"tool_{tid}",
                    embedding=emb,
                )
            )
        pipeline.process_detections(dets, frame_size=(1280, 720))

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    per_frame_ms = elapsed_ms / num_frames
    return {
        "frames": float(num_frames),
        "tools_per_frame": float(num_tools),
        "tracker_safety_ms_per_frame": round(per_frame_ms, 4),
        "tracker_safety_max_fps": round(1000.0 / max(1e-6, per_frame_ms), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SurgTrack latency & FPS targets")
    parser.add_argument(
        "--profile",
        choices=list(HARDWARE_PROFILES.keys()),
        default="rtx4060",
    )
    parser.add_argument("--frames", type=int, default=600)
    parser.add_argument(
        "--synthetic", action="store_true", help="Benchmark tracker/safety CPU loop"
    )
    args = parser.parse_args()

    budget = HARDWARE_PROFILES[args.profile]
    print(f"Target Hardware: {budget.target_name}")
    print(
        f"Latency Budget: detector={budget.detector_ms} ms | "
        f"reid(cond)={budget.reid_conditional_ms} ms | "
        f"tracker={budget.tracker_kalman_ms} ms | "
        f"safety={budget.safety_audit_ms} ms | "
        f"total={budget.total_budget_ms:.1f} ms "
        f"({budget.theoretical_fps:.1f} FPS vs {budget.target_fps:.0f} FPS target)"
    )

    if args.synthetic:
        stats = run_tracker_stress_benchmark(num_frames=args.frames)
        print(
            f"Measured Tracker+Safety CPU Overhead ({int(stats['frames'])} frames, "
            f"{int(stats['tools_per_frame'])} tools): "
            f"{stats['tracker_safety_ms_per_frame']:.3f} ms/frame "
            f"({stats['tracker_safety_max_fps']:.1f} FPS ceiling)"
        )


if __name__ == "__main__":
    main()
