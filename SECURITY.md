# Security & Clinical Data Policy

## Reporting a Vulnerability

If you discover a security vulnerability in SurgTrack (e.g., unsafe model weight deserialization, path traversal in dataset parsers, or safety-audit tampering), please **do not** open a public GitHub issue. Instead, report it privately via **GitHub Security Advisories** (`Security` -> `Advisories` -> `Report a vulnerability`).

We aim to acknowledge reports within 48 hours and provide a remediation timeline within 7 days.

## Protected Health Information (PHI) & Surgical Video Handling

- **Never upload patient-identifiable data**: Do not attach raw clinical videos, DICOM headers, hospital MRNs, or non-anonymized OR recordings to GitHub issues, discussions, or pull requests.
- **Model Deserialization**: When loading PyTorch checkpoints in production or hospital edge environments, prefer `weights_only=True` or verified ONNX / TensorRT engine artifacts to prevent arbitrary pickle execution.
- **Regulatory Scope**: SurgTrack is an open research and engineering toolkit. Any clinical deployment requires formal verification, HIPAA/GDPR compliance, and regulatory clearance (FDA / EU MDR).
