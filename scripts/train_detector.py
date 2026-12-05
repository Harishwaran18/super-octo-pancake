"""Multi-center YOLOv8-seg training script for surgical instrument segmentation."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8-seg on harmonized multi-center surgical tool datasets"
    )
    parser.add_argument(
        "--data",
        default="configs/multicenter_train.yaml",
        help="Path to multi-center dataset YAML",
    )
    parser.add_argument("--model", default="yolov8n-seg.pt", help="Base YOLOv8-seg checkpoint")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input resolution")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", default="0", help="CUDA device id or cpu")
    parser.add_argument("--project", default="runs/segment", help="Output directory")
    parser.add_argument("--name", default="surgtrack-yolov8n-seg", help="Run name")
    args = parser.parse_args()

    from ultralytics import YOLO  # type: ignore

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        # Domain-generalization augmentations for cross-hospital robustness
        hsv_h=0.025,
        hsv_s=0.45,
        hsv_v=0.35,
        degrees=15.0,
        translate=0.10,
        scale=0.35,
        fliplr=0.50,
        mosaic=0.50,
        copy_paste=0.25,
        close_mosaic=15,
        amp=True,
    )


if __name__ == "__main__":
    main()
