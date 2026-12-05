"""Console CLI entrypoint for SurgTrack (`surgtrack-run`)."""

from __future__ import annotations

import argparse
from pathlib import Path

from surgtrack.config import load_config
from surgtrack.pipeline import SurgTrackPipeline
from surgtrack.viz.overlay import render_frame_overlay


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SurgTrack: Real-time surgical tool tracking & instrument safety CLI"
    )
    parser.add_argument("--source", required=True, help="Path to surgical video file")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    parser.add_argument("--weights", default=None, help="Override YOLOv8-seg weights path")
    parser.add_argument("--reid-weights", default=None, help="Override Transformer Re-ID weights")
    parser.add_argument("--save-video", default=None, help="Optional output annotated MP4 path")
    parser.add_argument(
        "--save-audit", default="runs/safety_audit.jsonl", help="Safety audit JSONL"
    )
    args = parser.parse_args()

    import cv2  # type: ignore

    cfg = load_config(args.config)
    if args.weights:
        cfg.detector.weights_path = args.weights
    if args.reid_weights:
        cfg.reid.weights_path = args.reid_weights
    if args.save_audit:
        cfg.safety.audit_log_path = args.save_audit

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cfg.frame_width = width
    cfg.frame_height = height
    cfg.safety.fps = fps

    writer = None
    if args.save_video:
        out_path = Path(args.save_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    pipeline = SurgTrackPipeline(cfg=cfg)
    frame_count = 0
    total_ms = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pipeline.process_frame(frame)
            frame_count += 1
            total_ms += res.latency_ms.get("total", 0.0)
            if writer is not None:
                writer.write(render_frame_overlay(frame, res))
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    avg_fps = (1000.0 * frame_count / total_ms) if total_ms > 0 else 0.0
    print(f"Processed {frame_count} frames | Avg throughput: {avg_fps:.1f} FPS")


if __name__ == "__main__":
    main()
