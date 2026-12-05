"""Run SurgTrack tracking + OR safety counting on video or CholecTrack JSON."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgtrack.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
