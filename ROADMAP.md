# Roadmap

This roadmap is directional, not a commitment. Priorities may change based on
community feedback, dataset availability, and safety review. Discussion happens
in [GitHub Discussions](https://github.com/Harishwaran18/super-octo-pancake/discussions).

## Near Term (0.2.x)

- [ ] Publish reference weights and reproducible training logs for the
      harmonized multi-center taxonomy.
- [ ] Add ONNX Runtime and TensorRT parity tests against the PyTorch detector.
- [ ] Expand occlusion-recovery evaluation with per-procedure breakdowns.
- [ ] Add a small, anonymized synthetic benchmark fixture for CI.
- [ ] Improve Jetson Orin throughput measurements with thermal and power caps.

## Mid Term (0.3.x - 0.4.x)

- [ ] Support additional robotic platforms and instrument taxonomies.
- [ ] Add multi-camera and endoscopic viewpoint fusion.
- [ ] Provide a structured audit schema and export to common OR analytics tools.
- [ ] Add calibration utilities for trocar-port and frame-of-reference setup.
- [ ] Publish a model card and datasheet for each released checkpoint.

## Long Term (1.0+)

- [ ] Stabilize the public Python API and audit schema.
- [ ] Add prospective, IRB-approved evaluation protocols with clinical partners.
- [ ] Provide reference integrations for surgical video review platforms.
- [ ] Complete a regulatory gap analysis for FDA and EU MDR pathways.

## How to Contribute

Pick an item, open an issue to claim it, and read [`CONTRIBUTING.md`](CONTRIBUTING.md).
Safety-related work always needs tests and maintainer review.
