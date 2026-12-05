---
name: Bug report
about: Report a tracking failure, ID switch, safety alarm false positive, or export bug
title: "[Bug]: "
labels: bug
---

## Describe the Bug
A clear description of the bug (e.g., ID switch after >2s tissue occlusion, false missing-instrument alarm on trocar withdrawal, TensorRT FP16 crash).

## Environment
- Hardware (e.g., RTX 4060, Jetson Orin 16GB/64GB):
- OS & CUDA / TensorRT version:
- Python & PyTorch / Ultralytics version:
- Precision (FP32 / FP16 / INT8):

## Reproduction Steps
1. Config used (`configs/...`):
2. Command run:
3. Expected vs. observed behavior:

## Logs / Metrics
Paste relevant `SafetyEvent` JSONL lines or traceback (do not include patient-identifiable surgical video).
