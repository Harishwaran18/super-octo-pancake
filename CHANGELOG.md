# Changelog

All notable changes to SurgTrack are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Advanced open-source project health files: `CODEOWNERS`, `GOVERNANCE.md`,
  `SUPPORT.md`, `ROADMAP.md`, `AUTHORS.md`, and this changelog.
- Automated security analysis with CodeQL and the OpenSSF Scorecard.
- Dependabot update policy for Python packages, GitHub Actions, and Docker.
- Pre-commit hooks and an `.editorconfig` for consistent local development.
- Tag-driven release workflow that builds and attaches distributions.
- Issue labeler and stale-issue automation.
- Container image (`Dockerfile`) for reproducible inference environments.
- Packaging metadata for typed distributions (`py.typed`, `MANIFEST.in`).
- Coverage configuration and additional Makefile targets.

### Changed

- Hardened CI with read-only permissions, concurrency cancellation, dependency
  caching, formatting checks, and a distribution build job.
- Updated repository URLs to the canonical project location.

### Fixed

- Resolved all `ruff` lint findings, including explicit `zip(strict=...)`,
  unused imports, unused loop variables, and import ordering.

## [0.1.0] - 2026-12-04

### Added

- YOLOv8n-seg instance segmentation detector with PyTorch, ONNX, and TensorRT
  execution paths.
- Two-stage ByteTrack association with low-confidence recovery.
- 8-state Kalman filter with velocity damping during occlusion.
- Mask-aware Transformer Re-ID head with EMA occlusion-recovery gallery.
- Intraoperative instrument counting safety monitor with trocar-exit handling,
  warning/alarm state machine, and JSONL audit logging.
- Harmonized 7-class multi-center taxonomy for EndoVis 2017/2018,
  CholecTrack20, m2cai16-tool-locations, and AutoLaparo.
- MOT evaluation metrics: MOTA, IDF1, ID switches, and occlusion recovery rate.
- TensorRT FP16/INT8 and ONNX export helpers with hardware latency profiles.
- OpenCV surgical HUD and safety banner renderer.
- Zero-dependency core test suite and portfolio occlusion demo generator.
- Documentation for architecture and Jetson Orin deployment.

[Unreleased]: https://github.com/Harishwaran18/super-octo-pancake/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Harishwaran18/super-octo-pancake/releases/tag/v0.1.0
