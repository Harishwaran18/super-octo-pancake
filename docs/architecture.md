# SurgTrack Architecture

SurgTrack closes the gap between **5–10 FPS frame-only surgical detectors** (e.g., m2cai16 and EndoVis 2017/2018 per-frame baselines) and **production 30 FPS intraoperative tracking + safety monitoring**.

## End-to-End Pipeline

```mermaid
flowchart LR
    V["Endoscopic / Robotic Video<br/>(1280x720 @ 30 FPS)"] --> D["YOLOv8n-seg (FP16/INT8)<br/>Masks + BBoxes + Tool Class"]
    D -->|"High Conf >= 0.55"| S1["Stage 1: IoU + Re-ID<br/>Optimal Assignment"]
    D -->|"Low Conf 0.20..0.55"| S2["Stage 2: ByteTrack<br/>Partial Occlusion Recovery"]
    S1 -->|"Unmatched High Det"| R["Conditional Mask-Aware<br/>Transformer Re-ID Head"]
    R --> S3["Stage 3: Occlusion Bank<br/>Cosine + Spatial Gate Match"]
    S1 --> K["8-State Kalman Filter<br/>Velocity-Damped Occlusion"]
    S2 --> K
    S3 --> K
    K --> M["Instrument Safety Layer<br/>Trocar Exit vs. Intra-Frame Loss"]
    M --> O["HUD Overlay + JSONL Safety Audit"]
```

## Key Design Decisions

### 1. Conditional Mask-Aware Transformer Re-ID (`src/surgtrack/reid/transformer_reid.py`)
- **Problem**: Metallic instrument shafts look nearly identical; naive bounding-box crops include bleeding, tissue, and smoke that poison appearance embeddings.
- **Solution**:
  - The YOLOv8-seg instance mask softly attenuates background pixels (`0.15 + 0.85 * mask`) before a lightweight 4x ConvStem + 2-layer Transformer Encoder (`embed_dim=128`).
  - Embeddings are extracted **conditionally** only for newly entering tools, Stage-1 active disambiguation, and Stage-3 occlusion recovery—keeping Re-ID overhead under `2.2 ms` on RTX 4060.
  - Prototypes are maintained in `ReIDGallery` using Exponential Moving Average (`ema_alpha=0.85`) over confirmed high-confidence frames.

### 2. Three-Stage Hybrid Association (`src/surgtrack/tracker/bytetrack_reid.py`)
- **Stage 1**: High-confidence detections (`>= 0.55`) match active tracks via `0.70 * (1 - IoU) + 0.30 * cosine_dist`.
- **Stage 2 (ByteTrack)**: Low-confidence detections (`0.20..0.55`) caused by electrocautery smoke or partial tissue occlusion recover unmatched confirmed tracks via IoU.
- **Stage 3 (Occlusion Bank)**: Unmatched high-confidence detections query `OccludedTrackBank` (retained up to `150 frames` = 5.0 s at 30 FPS) using Re-ID cosine distance (`<= 0.35`) and a dynamically expanding spatial gate around the velocity-damped Kalman prediction.

### 3. Intraoperative Instrument Safety State Machine (`src/surgtrack/safety/instrument_counter.py`)
- **Confirmed Inventory**: Tools tracked for `>= min_track_age_for_inventory` frames enter the active OR inventory.
- **Safe Boundary Exit**: If a track disappears while touching/crossing the frame perimeter (`exit_margin_px`) with outward velocity (trocar withdrawal), it is logged as `SAFE_BOUNDARY_EXIT`.
- **Intra-Frame Retention Alarm**: If a tool vanishes in the interior of the frame without boundary exit:
  - `>= occlusion_warning_frames` (1.5 s): `PROLONGED_OCCLUSION_WARNING`
  - `>= missing_alarm_frames` (4.0 s): `MISSING_INSTRUMENT_ALARM` (CRITICAL)
  - Re-identification automatically emits `INSTRUMENT_RECOVERED` and clears the active alarm, preserving a complete JSONL audit log for postoperative review.
