# SurgTrack

**Real-Time Occlusion-Resilient Surgical Tool Tracking, Transformer Re-ID, and Intraoperative Instrument Counting**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/Harishwaran18/super-octo-pancake/actions/workflows/ci.yml/badge.svg)](https://github.com/Harishwaran18/super-octo-pancake/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Harishwaran18/super-octo-pancake/actions/workflows/codeql.yml/badge.svg)](https://github.com/Harishwaran18/super-octo-pancake/actions/workflows/codeql.yml)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/Harishwaran18/super-octo-pancake/badge)](https://securityscorecards.dev/viewer/?uri=github.com/Harishwaran18/super-octo-pancake)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](.pre-commit-config.yaml)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

SurgTrack bridges the production gap between **5–10 FPS per-frame surgical detectors** (m2cai16, EndoVis 2017/2018 baselines) and **real-time intraoperative multi-instrument tracking** for robotic surgery platforms (Intuitive da Vinci, Medtronic Hugo, CMR Surgical Versius) and surgical video review intelligence (Theator, Surgical Theater).

---

## Side-by-Side Occlusion & Safety Demo

> **Left:** Naive per-frame detector drops the instrument behind tissue and assigns a **new ID (`ID 1 -> ID 4`)** upon re-emergence with zero safety monitoring.
> **Right:** **SurgTrack** maintains Kalman prediction during tissue occlusion, restores **`ID 1 [RE-ID]`** via Mask-Aware Transformer Re-ID, and raises **`ALARM: TOOL MISSING!`** when an instrument vanishes mid-frame without exiting a trocar port.

![SurgTrack Occlusion Recovery and Safety Demo](assets/occlusion_demo.gif)

---

## Why SurgTrack? (Clinical & Robotics Gap)

| Capability | Legacy Benchmarks (EndoVis / m2cai16) | **SurgTrack** |
| :--- | :--- | :--- |
| **Granularity** | Per-frame bounding box / mask only | Instance segmentation + **persistent Track IDs** |
| **Tissue / Tool Occlusion** | Drops track; spawns new ID on return | **ByteTrack + Mask-Aware Transformer Re-ID** (up to 5s occlusion bank) |
| **Electrocautery Smoke / Blur** | Missed detections when conf < 0.5 | **ByteTrack Stage-2** low-confidence recovery (`0.20..0.55`) |
| **OR Patient Safety** | None | **Instrument Counting Safety Layer** (trocar exit vs. intra-frame loss alarm) |
| **Cross-Hospital Generalization** | Single-center overfitting | Harmonized **7-class multi-center taxonomy** & balanced sampler |
| **Throughput Target** | 5–10 FPS offline | **30+ FPS** (RTX 4060 FP16) / **15+ FPS** (Jetson Orin INT8/FP16) |

---

## System Architecture

```mermaid
flowchart LR
    A["Surgical Video Stream"] --> B["YOLOv8n-seg<br/>(Instance Masks + Classes)"]
    B --> C["ByteTrack 2-Stage<br/>IoU + Kalman Association"]
    B -->|"Unmatched / New"| D["Mask-Aware Transformer<br/>Re-ID Head (128-d)"]
    D --> E["Occlusion Recovery Bank<br/>(Cosine + Spatial Gate)"]
    C --> F["Instrument Safety Monitor"]
    E --> F
    F --> G["HUD Overlay + JSONL OR Audit"]
```

See [docs/architecture.md](docs/architecture.md) for mathematical details on velocity-damped Kalman prediction, mask-weighted patch tokenization, and the retention alarm state machine.

---

## Multi-Center Dataset Harmonization

SurgTrack unifies label spaces across four surgical vision benchmarks into 7 canonical instrument classes (`src/surgtrack/datasets/taxonomy.py`):

| Dataset | Modality / Platform | Procedure | Annotations Used |
| :--- | :--- | :--- | :--- |
| **EndoVis 2017** | da Vinci Xi (Robotic) | Porcine abdominal | Instance segmentation masks |
| **EndoVis 2018** | da Vinci Xi (Robotic) | Robotic nephrectomy | Scene + instrument segmentation |
| **CholecTrack20** | Laparoscopic 2D (Multi-center) | Cholecystectomy | Persistent track IDs + occlusion flags |
| **m2cai16-tool-locations** | Laparoscopic 2D | Cholecystectomy | Spatial tool bounding boxes |
| **AutoLaparo** | Laparoscopic 2D | Hysterectomy | Tool segmentation & motion |

---

## Hardware Latency Budgets

Configured via [`configs/default.yaml`](configs/default.yaml) (RTX 4060) and [`configs/jetson_orin.yaml`](configs/jetson_orin.yaml) (Jetson Orin):

| Target Hardware | Precision & Input | Detector | Conditional Re-ID | Tracker + Safety | Total Budget | Target FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA RTX 4060** | TensorRT FP16 @ 640px | 11.5 ms | 2.2 ms | 1.1 ms | **14.8 ms** | **>= 30 FPS** |
| **NVIDIA Jetson Orin** | TensorRT INT8/FP16 @ 512px | 34.0 ms | 6.5 ms | 2.1 ms | **42.6 ms** | **>= 15 FPS** |

Run the stage-wise profiler and CPU tracker stress test:
```bash
python scripts/benchmark_fps.py --profile rtx4060 --synthetic
python scripts/benchmark_fps.py --profile jetson_orin --synthetic
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/Harishwaran18/super-octo-pancake.git
cd super-octo-pancake

# Full ML / Vision environment (PyTorch, Ultralytics YOLOv8-seg, OpenCV, ONNX)
pip install -e ".[vision,export,dev]"
```

### 2. Run the Portfolio Occlusion Demo (Zero GPU Required)

```bash
python scripts/generate_demo.py --backend pure --output assets/occlusion_demo.gif
# Or render 640x480 MP4 with OpenCV HUD:
python scripts/generate_demo.py --backend opencv --output runs/demo.mp4
```

### 3. Run Inference on Surgical Video

```bash
surgtrack-run \
  --source path/to/cholecystectomy.mp4 \
  --config configs/default.yaml \
  --weights weights/yolov8n-seg-surgtrack-fp16.engine \
  --reid-weights weights/surgtrack-reid-vit.pt \
  --save-video runs/tracked_output.mp4 \
  --save-audit runs/safety_audit.jsonl
```

### 4. Multi-Center Training & TensorRT Export

```bash
# 1. Train YOLOv8n-seg across harmonized datasets
python scripts/train_detector.py --data configs/multicenter_train.yaml --epochs 120 --imgsz 640

# 2. Train Mask-Aware Transformer Re-ID head with synthetic tissue occlusion
python scripts/train_reid.py --epochs 30 --batch-size 32 --output weights/surgtrack-reid-vit.pt

# 3. Export for RTX 4060 / Jetson Orin (see docs/deployment_jetson_orin.md)
```

---

## Repository Structure

```text
SurgTrack/
├── .github/                  # CI workflow, issue templates, PR template
├── assets/                   # Animated occlusion & safety demo GIF
├── configs/                  # RTX 4060, Jetson Orin, and multi-center train YAML
├── docs/                     # Architecture & Jetson Orin deployment guides
├── scripts/                  # Training, inference, benchmarking, demo generator
├── src/surgtrack/
│   ├── datasets/             # EndoVis, CholecTrack20, m2cai16, AutoLaparo adapters
│   ├── detector/             # YOLOv8-seg (PyTorch / ONNX / TensorRT)
│   ├── eval/                 # MOTA, IDF1, IDSW, Occlusion Recovery Rate
│   ├── export/               # TensorRT FP16/INT8 & ONNX export helpers
│   ├── reid/                 # Mask-Aware Transformer Re-ID + EMA gallery
│   ├── safety/               # Instrument counting & retention alarm state machine
│   ├── tracker/              # 8-state Kalman + ByteTrack + Occlusion Recovery Bank
│   └── viz/                  # OpenCV surgical HUD & safety banner renderer
├── tests/                    # Unit & end-to-end tests (unittest & pytest)
├── .editorconfig             # Cross-editor formatting defaults
├── .pre-commit-config.yaml   # Ruff lint/format and repository hygiene hooks
├── AUTHORS.md                # Maintainers and contributor recognition
├── CHANGELOG.md              # Keep a Changelog release history
├── CITATION.cff              # GitHub citation metadata
├── CODE_OF_CONDUCT.md        # Contributor Covenant v2.1
├── CONTRIBUTING.md           # Contributor workflow & benchmark standards
├── Dockerfile                # Reproducible inference container
├── GOVERNANCE.md             # Decision making, roles, and release process
├── LICENSE                   # Apache License 2.0
├── NOTICE                    # Attribution & research-use clinical disclaimer
├── README.md                 # Project overview and quickstart
├── ROADMAP.md                # Directional project roadmap
├── SECURITY.md               # Vulnerability & PHI/clinical data policy
└── SUPPORT.md                # Support channels and scope
```

---

## Testing

Core tracking, occlusion recovery, safety counting, multi-center taxonomy, and MOT metric tests run with **zero external dependencies**:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
# Or with pytest, ruff, and coverage:
pytest -v --cov=surgtrack --cov-report=term-missing
ruff check src tests scripts
ruff format --check src tests scripts
```

### Local development workflow

```bash
pip install -e ".[vision,export,dev]"
pre-commit install          # enable lint/format hooks
make test-core              # zero-dependency unit tests
make lint                   # ruff lint
make format                 # ruff formatter
make coverage               # pytest + coverage report
make build                  # sdist + wheel
```

CI runs the zero-dependency suite on Python 3.10–3.13, the PyTorch/ML suite,
ruff lint and format checks, and a distribution build on every push and pull
request.

---

## Community & Governance

- **Governance**: [GOVERNANCE.md](GOVERNANCE.md) describes roles, lazy-consensus decisions, and the release process.
- **Support**: [SUPPORT.md](SUPPORT.md) lists documentation, discussion, and bug-report channels.
- **Roadmap**: [ROADMAP.md](ROADMAP.md) tracks near-, mid-, and long-term work.
- **Release history**: [CHANGELOG.md](CHANGELOG.md) follows Keep a Changelog and Semantic Versioning.
- **Contributors**: [AUTHORS.md](AUTHORS.md) recognizes maintainers and contributors.
- **Automation**: CI, CodeQL, OpenSSF Scorecard, Dependabot, issue labeler, stale management, and tag-driven releases run from `.github/`.

## Contributing & License

- **Contributions**: Please read [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md) before opening a PR.
- **Security & Clinical Data**: See [SECURITY.md](SECURITY.md). Never commit PHI or raw clinical patient videos.
- **License**: Distributed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.
