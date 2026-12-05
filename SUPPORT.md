# Support

Thanks for using SurgTrack. This page explains where to get help and what to
expect from the project maintainers.

## Documentation

Start with the project documentation:

- [`README.md`](README.md) for installation, quickstart, and hardware targets.
- [`docs/architecture.md`](docs/architecture.md) for the tracking, Re-ID, and
  safety algorithms.
- [`docs/deployment_jetson_orin.md`](docs/deployment_jetson_orin.md) for edge
  deployment.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) for development and pull request rules.
- [`CHANGELOG.md`](CHANGELOG.md) for release history.

## Questions and Ideas

Use [GitHub Discussions](https://github.com/Harishwaran18/super-octo-pancake/discussions)
for usage questions, research ideas, benchmark comparisons, and deployment
experiences. Please include your hardware, input resolution, precision, and
dataset split when reporting performance numbers.

## Bug Reports

Open an issue with the bug report template and include:

- SurgTrack version and Python version.
- Operating system and GPU / Jetson hardware.
- The command you ran and the full traceback.
- A minimal reproduction that does not contain patient data or PHI.

## Feature Requests

Open an issue with the feature request template. Describe the clinical or
robotics workflow, the expected behavior, and how you would measure success.

## Security Issues

Do **not** open a public issue. Follow the private disclosure process in
[`SECURITY.md`](SECURITY.md).

## Scope and Disclaimer

SurgTrack is a research and engineering toolkit, not a cleared medical device.
Maintainers cannot provide clinical advice, regulatory certification, or
guarantees for intraoperative use. See [`NOTICE`](NOTICE) for the full
disclaimer.
