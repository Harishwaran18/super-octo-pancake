"""Intraoperative Instrument Counting & Retention Safety Layer.

Solves a critical surgical safety gap:
- When an instrument withdraws cleanly through a trocar/port at the edge of the
  laparoscopic/endoscopic field of view, the monitor marks it as ``EXITED_SAFELY``
  and decrements the expected in-field instrument inventory.
- When an instrument disappears *inside* the surgical field (without touching a
  frame boundary or moving outward across a port edge), it enters a tracked
  occlusion grace window. If it does not reappear or re-identify within
  ``occlusion_warning_frames`` (WARNING) and ``missing_alarm_frames`` (CRITICAL),
  the safety layer triggers an auditable ``MISSING_INSTRUMENT_ALARM``!
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from surgtrack.config import SafetyConfig
from surgtrack.types import (
    SafetyEvent,
    SafetySeverity,
    SafetySummary,
    TrackedInstrument,
    TrackStatus,
)


@dataclass
class _InventoryRecord:
    track_id: int
    class_name: str
    first_seen_frame: int
    last_visible_frame: int
    last_bbox: tuple[float, float, float, float]
    last_velocity: tuple[float, float]
    confirmed_in_inventory: bool = False
    exited_safely: bool = False
    warned: bool = False
    alarmed: bool = False


class InstrumentSafetyMonitor:
    """Tracks expected vs. visible instruments and alarms on intra-frame loss."""

    def __init__(
        self,
        cfg: SafetyConfig | None = None,
        frame_size: tuple[int, int] = (1280, 720),
    ) -> None:
        self.cfg = cfg or SafetyConfig()
        self.frame_width, self.frame_height = frame_size
        self._records: dict[int, _InventoryRecord] = {}
        self._event_history: list[SafetyEvent] = []
        self._audit_path = Path(self.cfg.audit_log_path) if self.cfg.audit_log_path else None
        if self._audit_path is not None:
            self._audit_path.parent.mkdir(parents=True, exist_ok=True)
            self._audit_path.write_text("", encoding="utf-8")

    def reset(self) -> None:
        self._records.clear()
        self._event_history.clear()

    @property
    def event_history(self) -> list[SafetyEvent]:
        return list(self._event_history)

    def _is_boundary_exit(
        self,
        bbox: tuple[float, float, float, float],
        velocity: tuple[float, float],
    ) -> bool:
        """Determine whether the last observed pose indicates a safe trocar/frame exit."""
        x1, y1, x2, y2 = bbox
        vx, vy = velocity
        m = self.cfg.exit_margin_px
        v_th = self.cfg.outward_velocity_thresh

        near_left = x1 <= m
        near_right = x2 >= (self.frame_width - m)
        near_top = y1 <= m
        near_bottom = y2 >= (self.frame_height - m)

        # Very close to edge (deep withdrawal) OR touching edge with outward motion
        strict_edge = m * 0.45
        if x1 <= strict_edge or x2 >= (self.frame_width - strict_edge):
            return True
        if y1 <= strict_edge or y2 >= (self.frame_height - strict_edge):
            return True

        if near_left and vx <= -v_th:
            return True
        if near_right and vx >= v_th:
            return True
        if near_top and vy <= -v_th:
            return True
        if near_bottom and vy >= v_th:
            return True

        return False

    def update(
        self,
        frame_idx: int,
        tracks: list[TrackedInstrument],
        frame_size: tuple[int, int] | None = None,
    ) -> SafetySummary:
        """Reconcile active/occluded tracks against expected OR instrument inventory."""
        if frame_size is not None:
            self.frame_width, self.frame_height = frame_size

        new_events: list[SafetyEvent] = []
        seen_this_frame: dict[int, TrackedInstrument] = {tr.track_id: tr for tr in tracks}

        # 1. Update visible tracks & handle recovery from occlusion/alarm
        for tid, tr in seen_this_frame.items():
            if tr.status == TrackStatus.ACTIVE and tr.time_since_update == 0:
                rec = self._records.get(tid)
                if rec is None:
                    rec = _InventoryRecord(
                        track_id=tid,
                        class_name=tr.class_name,
                        first_seen_frame=frame_idx,
                        last_visible_frame=frame_idx,
                        last_bbox=tr.bbox,
                        last_velocity=tr.velocity,
                        confirmed_in_inventory=(
                            tr.age_frames >= self.cfg.min_track_age_for_inventory
                        ),
                    )
                    self._records[tid] = rec
                else:
                    was_missing = rec.warned or rec.alarmed
                    rec.class_name = tr.class_name
                    rec.last_visible_frame = frame_idx
                    rec.last_bbox = tr.bbox
                    rec.last_velocity = tr.velocity
                    rec.exited_safely = False
                    if (
                        frame_idx - rec.first_seen_frame + 1
                    ) >= self.cfg.min_track_age_for_inventory:
                        rec.confirmed_in_inventory = True
                    if was_missing:
                        rec.warned = False
                        rec.alarmed = False
                        new_events.append(
                            self._make_event(
                                frame_idx=frame_idx,
                                event_type="INSTRUMENT_RECOVERED",
                                severity=SafetySeverity.RECOVERED,
                                track_id=tid,
                                class_name=rec.class_name,
                                message=(
                                    f"Recovered ID #{tid} ({rec.class_name}) via Re-ID"
                                    if tr.reid_recovered
                                    else f"Recovered ID #{tid} ({rec.class_name})"
                                ),
                                last_bbox=rec.last_bbox,
                            )
                        )

        # 2. Evaluate all confirmed inventory records that are NOT currently visible
        for tid, rec in self._records.items():
            if not rec.confirmed_in_inventory or rec.exited_safely:
                continue

            tr = seen_this_frame.get(tid)
            is_visible_now = (
                tr is not None and tr.time_since_update == 0 and tr.status == TrackStatus.ACTIVE
            )
            if is_visible_now:
                continue

            frames_missing = frame_idx - rec.last_visible_frame
            if frames_missing <= 0:
                continue

            # Check whether the disappearance occurred cleanly at a trocar/frame edge
            if frames_missing == 1 and self._is_boundary_exit(rec.last_bbox, rec.last_velocity):
                rec.exited_safely = True
                new_events.append(
                    self._make_event(
                        frame_idx=frame_idx,
                        event_type="SAFE_BOUNDARY_EXIT",
                        severity=SafetySeverity.OK,
                        track_id=tid,
                        class_name=rec.class_name,
                        message=f"ID #{tid} ({rec.class_name}) exited surgical field at frame boundary",
                        last_bbox=rec.last_bbox,
                    )
                )
                continue

            if frames_missing >= self.cfg.missing_alarm_frames and not rec.alarmed:
                rec.alarmed = True
                rec.warned = True
                new_events.append(
                    self._make_event(
                        frame_idx=frame_idx,
                        event_type="MISSING_INSTRUMENT_ALARM",
                        severity=SafetySeverity.CRITICAL,
                        track_id=tid,
                        class_name=rec.class_name,
                        message=(
                            f"ALARM: ID #{tid} ({rec.class_name}) vanished intra-frame "
                            f"for {frames_missing} frames without exiting frame!"
                        ),
                        last_bbox=rec.last_bbox,
                    )
                )
            elif (
                frames_missing >= self.cfg.occlusion_warning_frames
                and not rec.warned
                and not rec.alarmed
            ):
                rec.warned = True
                new_events.append(
                    self._make_event(
                        frame_idx=frame_idx,
                        event_type="PROLONGED_OCCLUSION_WARNING",
                        severity=SafetySeverity.WARNING,
                        track_id=tid,
                        class_name=rec.class_name,
                        message=(
                            f"WARNING: ID #{tid} ({rec.class_name}) occluded intra-frame "
                            f"for {frames_missing} frames"
                        ),
                        last_bbox=rec.last_bbox,
                    )
                )

        summary = self._build_summary(frame_idx, seen_this_frame, new_events)

        # Backfill counts into newly emitted events before logging
        for ev in new_events:
            ev.expected_count = summary.expected_in_field
            ev.visible_count = summary.active_visible
            ev.occluded_count = summary.occluded_pending
            ev.unaccounted_count = summary.unaccounted_missing
            self._event_history.append(ev)
            self._write_audit(ev)

        return summary

    def _build_summary(
        self,
        frame_idx: int,
        seen_this_frame: dict[int, TrackedInstrument],
        new_events: list[SafetyEvent],
    ) -> SafetySummary:
        confirmed = [r for r in self._records.values() if r.confirmed_in_inventory]
        exited = sum(1 for r in confirmed if r.exited_safely)
        in_field = [r for r in confirmed if not r.exited_safely]

        visible = 0
        occluded_pending = 0
        unaccounted = 0
        active_alarms: list[SafetyEvent] = []

        for r in in_field:
            tr = seen_this_frame.get(r.track_id)
            if tr is not None and tr.time_since_update == 0 and tr.status == TrackStatus.ACTIVE:
                visible += 1
            elif r.alarmed:
                unaccounted += 1
                active_alarms.append(
                    self._make_event(
                        frame_idx=frame_idx,
                        event_type="MISSING_INSTRUMENT_ALARM",
                        severity=SafetySeverity.CRITICAL,
                        track_id=r.track_id,
                        class_name=r.class_name,
                        message=f"UNACCOUNTED ID #{r.track_id} ({r.class_name})",
                        last_bbox=r.last_bbox,
                    )
                )
            else:
                occluded_pending += 1

        if unaccounted > 0:
            highest = SafetySeverity.CRITICAL
        elif any(r.warned for r in in_field):
            highest = SafetySeverity.WARNING
        elif any(ev.severity == SafetySeverity.RECOVERED for ev in new_events):
            highest = SafetySeverity.RECOVERED
        else:
            highest = SafetySeverity.OK

        return SafetySummary(
            frame_idx=frame_idx,
            expected_in_field=len(in_field),
            active_visible=visible,
            occluded_pending=occluded_pending,
            exited_safely=exited,
            unaccounted_missing=unaccounted,
            alarm_active=unaccounted > 0,
            highest_severity=highest,
            active_alarms=active_alarms,
            new_events=new_events,
        )

    def _make_event(
        self,
        frame_idx: int,
        event_type: str,
        severity: SafetySeverity,
        track_id: int,
        class_name: str,
        message: str,
        last_bbox: tuple[float, float, float, float],
    ) -> SafetyEvent:
        fps = max(1.0, self.cfg.fps)
        return SafetyEvent(
            frame_idx=frame_idx,
            timestamp_sec=frame_idx / fps,
            event_type=event_type,
            severity=severity,
            track_id=track_id,
            class_name=class_name,
            message=message,
            last_bbox=last_bbox,
            expected_count=0,
            visible_count=0,
            occluded_count=0,
            unaccounted_count=0,
        )

    def _write_audit(self, event: SafetyEvent) -> None:
        if self._audit_path is None:
            return
        with self._audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict()) + "\n")
