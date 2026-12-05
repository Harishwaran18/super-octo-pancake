# Contributing to SurgTrack

Thank you for your interest in contributing to **SurgTrack** — real-time surgical tool segmentation, occlusion-resilient tracking, and intraoperative instrument counting.

## Ways to Contribute

- **Dataset Adapters**: Add parsers or multi-center taxonomy mappings in `src/surgtrack/datasets/` (e.g., new robotic platforms, laparoscopic procedures, or custom hospital annotation schemas).
- **Tracking & Re-ID Improvements**: Improve Kalman motion priors, ByteTrack association costs, or Transformer Re-ID architectures in `src/surgtrack/tracker/` and `src/surgtrack/reid/`.
- **Safety Layer & OR Auditing**: Strengthen instrument exit detection, retained-tool alarms, and JSONL audit schemas in `src/surgtrack/safety/`.
- **Edge Deployment & Benchmarks**: Optimize ONNX/TensorRT FP16/INT8 export pipelines for Jetson Orin and desktop GPUs in `src/surgtrack/export/`.
- **Tests & Documentation**: Expand unit tests, edge-case occlusion simulations, and deployment guides.

## Development Setup

```bash
# 1. Clone the repository
git clone https://github.com/Harishwaran18/super-octo-pancake.git
cd super-octo-pancake

# 2. Create a virtual environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install package in editable mode with dev dependencies
pip install -e ".[dev]"

# 4. Install pre-commit hooks
pre-commit install

# 5. Run tests, lint, and formatting checks
make test-core
make lint
make format
```

The pre-commit configuration runs `ruff` and `ruff-format` plus repository
hygiene checks (trailing whitespace, final newline, YAML/TOML/JSON validity,
large-file detection, and merge-conflict markers).

Note: Core tracking, safety monitoring, metrics, and dataset taxonomy tests are designed to run with **zero heavy GPU dependencies** via `python -m unittest discover -s tests`.

## Coding Standards

1. **Type Annotations**: All public functions, dataclasses, and methods under `src/surgtrack/` must include PEP 484 type hints.
2. **Formatting & Linting**: Follow `ruff` rules configured in `pyproject.toml` (line length 100, sorted imports, clean docstrings).
3. **Zero-Regression Safety Guarantees**: Changes to `src/surgtrack/safety/` or `src/surgtrack/tracker/` must include unit tests covering occlusion recovery and intra-frame disappearance alarm behavior.
4. **Reproducible Benchmarks**: Any PR claiming FPS or accuracy gains must specify hardware (GPU/SoC), input resolution, precision (FP32/FP16/INT8), batch size, and dataset split.
5. **No Clinical PHI or Proprietary Data**: Never commit patient-identifiable surgical videos, hospital metadata, or non-redistributable challenge weights/datasets.

## Pull Request Process

1. Fork the repository and create a feature branch from `main`:
   - `feat/<short-name>` for new capabilities
   - `fix/<short-name>` for bug fixes
   - `perf/<short-name>` for latency/TensorRT optimizations
   - `docs/<short-name>` for documentation updates
2. Keep commits focused and descriptive (Conventional Commits recommended, e.g. `feat(reid): add mask-pooled token attention`).
3. Ensure all tests pass (`pytest` and `python -m unittest discover -s tests`) and `ruff check` reports zero errors.
4. Fill out the Pull Request template completely, linking related issues and benchmark outputs.

## Review, Release & Governance

- **Review**: Every pull request needs at least one maintainer approval. Changes
  to `src/surgtrack/safety/` or `src/surgtrack/tracker/` require explicit safety
  review and tests for occlusion recovery and alarm behavior.
- **CI gates**: The zero-dependency test matrix (Python 3.10–3.13), the
  PyTorch/ML suite, `ruff check`, `ruff format --check`, and the distribution
  build must all pass before merge.
- **Releases**: Maintainers update `CHANGELOG.md` and the version in
  `pyproject.toml`, then push an annotated `v*.*.*` tag. The release workflow
  builds and verifies the distributions and publishes a GitHub release.
- **Governance**: See [GOVERNANCE.md](GOVERNANCE.md) for roles, decision making,
  and maintainer responsibilities.
- **Support**: See [SUPPORT.md](SUPPORT.md) for help channels and scope.

## License Agreement

By submitting a contribution to this repository, you agree that your contribution will be licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).
