# SurgTrack inference container.
#
# Build:
#   docker build -t surgtrack:latest .
#   docker build --build-arg SURGTRACK_EXTRAS=vision,export -t surgtrack:latest .
#
# Run:
#   docker run --rm -v "$PWD/runs:/app/runs" surgtrack:latest --help
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# OpenCV and video I/O system libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ARG SURGTRACK_EXTRAS=vision

COPY pyproject.toml README.md LICENSE NOTICE MANIFEST.in ./
COPY src ./src
RUN python -m pip install --upgrade pip \
    && python -m pip install ".[${SURGTRACK_EXTRAS}]"

COPY configs ./configs
COPY scripts ./scripts

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/runs \
    && chown -R appuser:appuser /app
USER appuser

ENTRYPOINT ["surgtrack-run"]
CMD ["--help"]
