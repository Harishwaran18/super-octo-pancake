"""OpenCV visualization HUD for surgical tool segmentation, tracking, and safety."""

from __future__ import annotations

from typing import Any

from surgtrack.types import FrameResult, SafetySeverity, TrackStatus

# Distinct high-contrast BGR palette for stable instrument IDs
_ID_PALETTE: tuple[tuple[int, int, int], ...] = (
    (80, 220, 100),  # Emerald
    (255, 190, 50),  # Cyan-Blue
    (60, 175, 255),  # Amber-Orange
    (240, 110, 230),  # Magenta
    (220, 230, 80),  # Teal
    (120, 140, 255),  # Coral
)


def _color_for_id(track_id: int) -> tuple[int, int, int]:
    return _ID_PALETTE[(track_id - 1) % len(_ID_PALETTE)]


def render_frame_overlay(frame: Any, result: FrameResult) -> Any:
    """Render masks, stable track IDs, trajectory trails, and OR safety HUD."""
    import cv2
    import numpy as np

    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # 1. Draw segmentation masks + bounding boxes + trajectories
    for tr in result.tracks:
        color = _color_for_id(tr.track_id)
        x1, y1, x2, y2 = [int(round(v)) for v in tr.bbox]
        is_occ = tr.status == TrackStatus.OCCLUDED

        if tr.mask is not None and hasattr(tr.mask, "shape") and not is_occ:
            mask_resized = cv2.resize(
                tr.mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
            )
            bool_mask = mask_resized > 0.5
            tint = np.zeros_like(canvas)
            tint[:, :] = color
            canvas[bool_mask] = cv2.addWeighted(canvas, 0.65, tint, 0.35, 0.0)[bool_mask]

        thickness = 1 if is_occ else 2
        if is_occ:
            # Dashed/muted box for Kalman-predicted occluded track
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 160, 160), thickness)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        # Trajectory trail
        if len(tr.history) >= 2:
            pts = [(int(px), int(py)) for px, py in tr.history[-24:]]
            for i in range(1, len(pts)):
                cv2.line(canvas, pts[i - 1], pts[i], color, 2)

        tag = f"ID {tr.track_id} | {tr.class_name.replace('_', ' ')}"
        if is_occ:
            tag += f" [OCCLUDED {tr.time_since_update}f]"
        elif tr.reid_recovered and tr.reid_similarity is not None:
            tag += f" [Re-ID {tr.reid_similarity:.2f}]"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty = max(th + 8, y1)
        bg_color = (50, 50, 200) if tr.reid_recovered else (30, 30, 30)
        cv2.rectangle(canvas, (x1, ty - th - 8), (x1 + tw + 8, ty), bg_color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, ty - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 2. Top-right OR Instrument Inventory & Safety Banner
    safety = result.safety
    panel_w = 340
    panel_h = 112
    px1 = max(8, w - panel_w - 12)
    py1 = 12
    overlay_panel = canvas.copy()
    cv2.rectangle(overlay_panel, (px1, py1), (px1 + panel_w, py1 + panel_h), (20, 24, 30), -1)
    canvas = cv2.addWeighted(overlay_panel, 0.78, canvas, 0.22, 0.0)

    status_color = (80, 220, 100)
    status_label = "OR INVENTORY: VERIFIED"
    if safety.highest_severity == SafetySeverity.CRITICAL:
        status_color = (50, 50, 245)
        status_label = "ALARM: UNACCOUNTED TOOL"
    elif safety.highest_severity == SafetySeverity.WARNING:
        status_color = (40, 190, 255)
        status_label = "WARN: TOOL OCCLUDED"
    elif safety.highest_severity == SafetySeverity.RECOVERED:
        status_color = (240, 210, 60)
        status_label = "RECOVERED VIA RE-ID"

    cv2.rectangle(canvas, (px1, py1), (px1 + panel_w, py1 + 28), status_color, -1)
    cv2.putText(
        canvas,
        status_label,
        (px1 + 10, py1 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    lines = [
        f"Expected in Field: {safety.expected_in_field}   Visible: {safety.active_visible}",
        f"Occluded Pending:  {safety.occluded_pending}   Exited Safely: {safety.exited_safely}",
        f"Unaccounted Missing: {safety.unaccounted_missing}",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (px1 + 10, py1 + 52 + idx * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (230, 235, 240),
            1,
            cv2.LINE_AA,
        )

    return canvas
