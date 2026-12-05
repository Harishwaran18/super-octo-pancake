# NVIDIA Jetson Orin & RTX 4060 Deployment Guide

SurgTrack is engineered around strict stage-wise latency budgets:
- **Desktop / OR Workstation (RTX 4060)**: **>= 30 FPS** (`<= 33.3 ms` per frame)
- **In-OR Edge Cart (Jetson Orin)**: **>= 15 FPS** (`<= 66.7 ms` per frame)

## 1. Export YOLOv8-seg to TensorRT

On the target device (TensorRT engines are GPU-architecture specific):

```bash
# RTX 4060 (FP16 TensorRT @ 640x640)
python -c "from surgtrack.export import export_yolov8_seg_tensorrt; export_yolov8_seg_tensorrt('weights/yolov8n-seg-surgtrack.pt', imgsz=640, half=True)"

# Jetson Orin (INT8 TensorRT @ 512x512 with calibration YAML)
python -c "from surgtrack.export import export_yolov8_seg_tensorrt; export_yolov8_seg_tensorrt('weights/yolov8n-seg-surgtrack.pt', imgsz=512, int8=True, data_yaml='configs/multicenter_train.yaml')"
```

## 2. Export Transformer Re-ID Head to ONNX / TensorRT

```bash
python -c "from surgtrack.export import export_reid_onnx; export_reid_onnx('weights/surgtrack-reid-vit.onnx', weights_path='weights/surgtrack-reid-vit.pt', crop_size=96)"

# Build dynamic-batch TensorRT engine on Jetson Orin
trtexec --onnx=weights/surgtrack-reid-vit.onnx \
  --saveEngine=weights/surgtrack-reid-vit.engine \
  --fp16 \
  --minShapes=crops:1x3x96x96,masks:1x1x96x96 \
  --optShapes=crops:4x3x96x96,masks:4x1x96x96 \
  --maxShapes=crops:8x3x96x96,masks:8x1x96x96
```

## 3. Run Edge Inference

```bash
# Jetson Orin max-performance clock lock (run once per boot)
sudo nvpmodel -m 0
sudo jetson_clocks

# Run SurgTrack edge profile with OR safety audit log
surgtrack-run \
  --source /dev/video0 \
  --config configs/jetson_orin.yaml \
  --save-audit runs/orin_safety_audit.jsonl
```
