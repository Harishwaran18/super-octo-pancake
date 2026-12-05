"""Hybrid ByteTrack + Transformer Re-ID occlusion-recovery tracker.

Three-stage per-frame association pipeline:
1. High-confidence detections (``>= high_conf_thresh``) matched against active
   and recently occluded tracks using fused IoU + Re-ID cosine cost.
2. Low-confidence detections (``low_conf_thresh <= conf < high_conf_thresh``)
   matched via ByteTrack IoU association against remaining active tracks (recovers
   partially occluded tools with low detector confidence).
3. Remaining unmatched high-confidence detections are queried against the
   **Occlusion Recovery Bank** using Transformer Re-ID embeddings and a spatial
   plausibility gate, restoring original track IDs after multi-second occlusion.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from surgtrack.config import ReIDConfig, TrackerConfig
from surgtrack.reid.transformer_reid import ReIDExtractor, ReIDGallery, cosine_distance
from surgtrack.tracker.kalman import KalmanBoxTracker
from surgtrack.types import ToolDetection, TrackedInstrument, TrackStatus


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union for two ``(x1, y1, x2, y2)`` boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def _linear_assignment(cost_matrix: list[list[float]]) -> list[tuple[int, int]]:
    """Optimal bipartite matching using SciPy Hungarian or greedy-exact fallback."""
    if not cost_matrix or not cost_matrix[0]:
        return []

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(np.asarray(cost_matrix, dtype=float))
        return list(zip(row_ind.tolist(), col_ind.tolist(), strict=False))
    except ImportError:
        # Deterministic lowest-cost greedy assignment fallback when SciPy is absent
        pairs: list[tuple[float, int, int]] = []
        for r, row in enumerate(cost_matrix):
            for c, val in enumerate(row):
                pairs.append((val, r, c))
        pairs.sort(key=lambda item: item[0])
        used_r: set[int] = set()
        used_c: set[int] = set()
        matches: list[tuple[int, int]] = []
        for _, r, c in pairs:
            if r not in used_r and c not in used_c:
                used_r.add(r)
                used_c.add(c)
                matches.append((r, c))
        return matches


@dataclass
class _InternalTrack:
    track_id: int
    kalman: KalmanBoxTracker
    class_id: int
    class_name: str
    confidence: float
    status: TrackStatus
    hits: int = 1
    age_frames: int = 1
    time_since_update: int = 0
    last_observed_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_observed_frame: int = 0
    last_mask: Any | None = None
    reid_recovered: bool = False
    reid_similarity: float | None = None
    class_history: deque[tuple[int, str]] = field(default_factory=deque)
    center_history: deque[tuple[float, float]] = field(default_factory=deque)

    def smoothed_class(self) -> tuple[int, str]:
        if not self.class_history:
            return self.class_id, self.class_name
        counts = Counter(self.class_history)
        return counts.most_common(1)[0][0]


class SurgTrackTracker:
    """Occlusion-resilient multi-instrument tracker combining ByteTrack & Re-ID."""

    def __init__(
        self,
        tracker_cfg: TrackerConfig | None = None,
        reid_cfg: ReIDConfig | None = None,
        reid_extractor: ReIDExtractor | None = None,
    ) -> None:
        self.cfg = tracker_cfg or TrackerConfig()
        self.reid_cfg = reid_cfg or ReIDConfig()
        self.reid_extractor = reid_extractor or ReIDExtractor(
            weights_path=self.reid_cfg.weights_path,
            embed_dim=self.reid_cfg.embed_dim,
            crop_size=self.reid_cfg.crop_size,
            patch_size=self.reid_cfg.patch_size,
            num_heads=self.reid_cfg.num_heads,
            num_layers=self.reid_cfg.num_layers,
        )
        self.gallery = ReIDGallery(
            ema_alpha=self.reid_cfg.ema_alpha,
            max_age_frames=self.cfg.max_occlusion_frames,
        )

        self._next_id = 1
        self._frame_idx = 0
        self._tracks: dict[int, _InternalTrack] = {}
        self._occluded_ids: set[int] = set()

    def reset(self) -> None:
        """Clear all active tracks, occlusion bank, and ID counters."""
        self._next_id = 1
        self._frame_idx = 0
        self._tracks.clear()
        self._occluded_ids.clear()
        self.gallery = ReIDGallery(
            ema_alpha=self.reid_cfg.ema_alpha,
            max_age_frames=self.cfg.max_occlusion_frames,
        )

    def update(
        self,
        detections: list[ToolDetection],
        frame: Any | None = None,
    ) -> list[TrackedInstrument]:
        """Process one frame of detections and return tracked surgical tools."""
        self._frame_idx += 1

        # 1. Predict next state for all active and occluded tracks
        for track in self._tracks.values():
            is_occ = track.time_since_update > 0
            track.kalman.predict(occluded=is_occ)
            track.age_frames += 1
            track.time_since_update += 1
            track.reid_recovered = False
            track.reid_similarity = None

        # Partition detections into high-confidence and ByteTrack low-confidence pools
        high_dets: list[ToolDetection] = []
        low_dets: list[ToolDetection] = []
        for det in detections:
            if det.confidence >= self.cfg.high_conf_thresh:
                high_dets.append(det)
            elif det.confidence >= self.cfg.low_conf_thresh:
                low_dets.append(det)

        # Conditional Re-ID: extract embeddings for high-confidence detections
        if self.reid_cfg.enabled and high_dets:
            need_extract = [d for d in high_dets if d.embedding is None]
            if need_extract:
                extracted = self.reid_extractor.extract_batch(frame, need_extract)
                for det, emb in zip(need_extract, extracted, strict=False):
                    det.embedding = emb

        active_ids = [
            tid
            for tid, tr in self._tracks.items()
            if tr.status in (TrackStatus.ACTIVE, TrackStatus.TENTATIVE)
        ]

        # Stage 1: Match high-confidence detections with active tracks (IoU + Re-ID)
        matched_s1, unmatched_active, unmatched_high = self._match_stage(
            track_ids=active_ids,
            dets=high_dets,
            iou_thresh=self.cfg.iou_match_thresh,
            use_reid=self.reid_cfg.enabled,
        )
        for tid, det_idx in matched_s1:
            self._apply_update(self._tracks[tid], high_dets[det_idx], recovered=False)

        # Stage 2 (ByteTrack): Match low-confidence detections to remaining active tracks
        confirmed_unmatched = [
            tid for tid in unmatched_active if self._tracks[tid].status == TrackStatus.ACTIVE
        ]
        matched_s2, still_unmatched_active, _ = self._match_stage(
            track_ids=confirmed_unmatched,
            dets=low_dets,
            iou_thresh=self.cfg.low_iou_match_thresh,
            use_reid=False,
        )
        for tid, det_idx in matched_s2:
            self._apply_update(self._tracks[tid], low_dets[det_idx], recovered=False)

        # Keep tentative unmatched tracks in their own bucket
        unmatched_tentative = [
            tid for tid in unmatched_active if self._tracks[tid].status == TrackStatus.TENTATIVE
        ]

        # Mark missed confirmed active tracks as OCCLUDED
        for tid in still_unmatched_active:
            tr = self._tracks[tid]
            tr.status = TrackStatus.OCCLUDED
            self._occluded_ids.add(tid)

        for tid in unmatched_tentative:
            tr = self._tracks[tid]
            if tr.time_since_update > 3:
                tr.status = TrackStatus.LOST

        # Stage 3: Occlusion Recovery via Transformer Re-ID Gallery
        still_unmatched_high: list[int] = []
        if self.reid_cfg.enabled and unmatched_high and self._occluded_ids:
            still_unmatched_high = self._recover_occluded_tracks(
                high_dets=high_dets,
                unmatched_det_indices=unmatched_high,
            )
        else:
            still_unmatched_high = unmatched_high

        # Spawn new tracks for genuinely new tools entering the surgical field
        for det_idx in still_unmatched_high:
            self._spawn_track(high_dets[det_idx])

        # Prune expired occluded/lost tracks beyond max_occlusion_frames
        self._prune_tracks()

        # Build output snapshots
        outputs: list[TrackedInstrument] = []
        for tid in sorted(self._tracks):
            tr = self._tracks[tid]
            if tr.status == TrackStatus.LOST:
                continue
            if tr.status == TrackStatus.TENTATIVE and tr.hits < self.cfg.min_hits:
                continue
            cls_id, cls_name = tr.smoothed_class()
            bbox = tr.last_observed_bbox if tr.time_since_update == 0 else tr.kalman.bbox
            outputs.append(
                TrackedInstrument(
                    track_id=tr.track_id,
                    bbox=bbox,
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=tr.confidence,
                    status=tr.status,
                    age_frames=tr.age_frames,
                    time_since_update=tr.time_since_update,
                    reid_recovered=tr.reid_recovered,
                    reid_similarity=tr.reid_similarity,
                    mask=tr.last_mask if tr.time_since_update == 0 else None,
                    velocity=tr.kalman.velocity,
                    history=list(tr.center_history),
                )
            )
        return outputs

    def _match_stage(
        self,
        track_ids: list[int],
        dets: list[ToolDetection],
        iou_thresh: float,
        use_reid: bool,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not track_ids or not dets:
            return [], list(track_ids), list(range(len(dets)))

        big_cost = 1e6
        cost_matrix: list[list[float]] = []

        for tid in track_ids:
            tr = self._tracks[tid]
            pred_box = tr.kalman.bbox
            entry = self.gallery.get(tid) if use_reid else None
            row: list[float] = []
            for det in dets:
                iou = compute_iou(pred_box, det.bbox)
                if iou < iou_thresh:
                    row.append(big_cost)
                    continue
                iou_cost = 1.0 - iou
                if use_reid and entry is not None and det.embedding is not None:
                    emb_dist = cosine_distance(det.embedding, entry.prototype)
                    cost = 0.70 * iou_cost + 0.30 * min(1.0, emb_dist)
                else:
                    cost = iou_cost
                row.append(cost)
            cost_matrix.append(row)

        assignments = _linear_assignment(cost_matrix)
        matched: list[tuple[int, int]] = []
        matched_t: set[int] = set()
        matched_d: set[int] = set()

        for r, c in assignments:
            if cost_matrix[r][c] < big_cost * 0.5:
                tid = track_ids[r]
                matched.append((tid, c))
                matched_t.add(tid)
                matched_d.add(c)

        unmatched_t = [tid for tid in track_ids if tid not in matched_t]
        unmatched_d = [i for i in range(len(dets)) if i not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _recover_occluded_tracks(
        self,
        high_dets: list[ToolDetection],
        unmatched_det_indices: list[int],
    ) -> list[int]:
        """Match newly re-appearing tools against the occluded Re-ID bank."""
        occ_ids = [
            tid
            for tid in sorted(self._occluded_ids)
            if tid in self._tracks
            and self._tracks[tid].time_since_update <= self.cfg.max_occlusion_frames
        ]
        if not occ_ids:
            return unmatched_det_indices

        big_cost = 1e6
        cost_matrix: list[list[float]] = []

        for tid in occ_ids:
            tr = self._tracks[tid]
            entry = self.gallery.get(tid)
            pred_cx, pred_cy = self._box_center(tr.kalman.bbox)
            last_cx, last_cy = self._box_center(tr.last_observed_bbox)

            row: list[float] = []
            for det_idx in unmatched_det_indices:
                det = high_dets[det_idx]
                if entry is None or det.embedding is None:
                    row.append(big_cost)
                    continue

                # Spatial plausibility gate relative to damped Kalman & last known position
                det_cx, det_cy = det.center
                dist_pred = math.hypot(det_cx - pred_cx, det_cy - pred_cy)
                dist_last = math.hypot(det_cx - last_cx, det_cy - last_cy)
                spatial_dist = min(dist_pred, dist_last)
                # Expand gate gently over occlusion duration
                dynamic_gate = self.cfg.reid_spatial_gate_px + min(
                    180.0, tr.time_since_update * 1.5
                )
                if spatial_dist > dynamic_gate:
                    row.append(big_cost)
                    continue

                cos_dist = cosine_distance(det.embedding, entry.prototype)
                if cos_dist > self.reid_cfg.max_cosine_distance:
                    row.append(big_cost)
                    continue

                spatial_norm = spatial_dist / max(1.0, dynamic_gate)
                row.append(0.80 * cos_dist + 0.20 * spatial_norm)
            cost_matrix.append(row)

        assignments = _linear_assignment(cost_matrix)
        recovered_dets: set[int] = set()
        for r, c in assignments:
            if cost_matrix[r][c] < big_cost * 0.5:
                tid = occ_ids[r]
                det_idx = unmatched_det_indices[c]
                det = high_dets[det_idx]
                tr = self._tracks[tid]
                entry = self.gallery.get(tid)
                sim = 1.0 - cosine_distance(det.embedding or [], entry.prototype if entry else [])
                self._apply_update(tr, det, recovered=True, reid_sim=sim)
                self._occluded_ids.discard(tid)
                recovered_dets.add(det_idx)

        return [idx for idx in unmatched_det_indices if idx not in recovered_dets]

    def _apply_update(
        self,
        track: _InternalTrack,
        det: ToolDetection,
        recovered: bool,
        reid_sim: float | None = None,
    ) -> None:
        track.kalman.update(det.bbox)
        track.last_observed_bbox = det.bbox
        track.last_observed_frame = self._frame_idx
        track.last_mask = det.mask
        track.confidence = det.confidence
        track.hits += 1
        track.time_since_update = 0
        track.reid_recovered = recovered
        track.reid_similarity = reid_sim
        track.class_id = det.class_id
        track.class_name = det.class_name

        track.class_history.append((det.class_id, det.class_name))
        if len(track.class_history) > self.cfg.class_smoothing_window:
            track.class_history.popleft()

        track.center_history.append(det.center)
        if len(track.center_history) > 45:
            track.center_history.popleft()

        if track.hits >= self.cfg.min_hits:
            track.status = TrackStatus.ACTIVE

        if det.embedding is not None and det.confidence >= self.cfg.high_conf_thresh:
            self.gallery.update(
                track_id=track.track_id,
                class_id=det.class_id,
                embedding=det.embedding,
                bbox=det.bbox,
                frame_idx=self._frame_idx,
            )

    def _spawn_track(self, det: ToolDetection) -> None:
        tid = self._next_id
        self._next_id += 1
        status = TrackStatus.ACTIVE if self.cfg.min_hits <= 1 else TrackStatus.TENTATIVE
        tr = _InternalTrack(
            track_id=tid,
            kalman=KalmanBoxTracker(det.bbox, velocity_damping=self.cfg.velocity_damping),
            class_id=det.class_id,
            class_name=det.class_name,
            confidence=det.confidence,
            status=status,
            hits=1,
            age_frames=1,
            time_since_update=0,
            last_observed_bbox=det.bbox,
            last_observed_frame=self._frame_idx,
            last_mask=det.mask,
        )
        tr.class_history.append((det.class_id, det.class_name))
        tr.center_history.append(det.center)
        self._tracks[tid] = tr

        if det.embedding is not None:
            self.gallery.update(
                track_id=tid,
                class_id=det.class_id,
                embedding=det.embedding,
                bbox=det.bbox,
                frame_idx=self._frame_idx,
            )

    def _prune_tracks(self) -> None:
        to_remove: list[int] = []
        for tid, tr in self._tracks.items():
            if tr.status == TrackStatus.LOST:
                to_remove.append(tid)
            elif (
                tr.status == TrackStatus.OCCLUDED
                and tr.time_since_update > self.cfg.max_occlusion_frames
            ):
                to_remove.append(tid)
        for tid in to_remove:
            self._tracks.pop(tid, None)
            self._occluded_ids.discard(tid)
            self.gallery.remove(tid)

    @staticmethod
    def _box_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        return ((bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5)
