"""Multi-object tracking, occlusion recovery, and safety alarm evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass

from surgtrack.tracker.bytetrack_reid import _linear_assignment, compute_iou
from surgtrack.types import SafetyEvent, SafetySeverity


@dataclass
class MOTReport:
    """Standard surgical multi-object tracking & safety metrics."""

    frames_evaluated: int
    gt_objects: int
    tp: int
    fp: int
    fn: int
    id_switches: int
    mota: float
    idf1: float
    occlusion_events: int
    occlusion_recovered: int
    occlusion_recovery_rate: float


def evaluate_tracking(
    gt_frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    pred_frames: dict[int, list[tuple[int, tuple[float, float, float, float]]]],
    iou_threshold: float = 0.50,
) -> MOTReport:
    """Evaluate MOTA, IDF1, ID Switches (IDSW), and Occlusion Recovery Rate (ORR).

    Args:
        gt_frames: Mapping ``frame_idx -> [(gt_track_id, bbox), ...]``.
        pred_frames: Mapping ``frame_idx -> [(pred_track_id, bbox), ...]``.
        iou_threshold: Minimum IoU for a TP match.
    """
    all_frames = sorted(set(gt_frames.keys()) | set(pred_frames.keys()))
    last_gt_to_pred: dict[int, int] = {}
    gt_seen_frames: dict[int, list[int]] = {}
    gt_matched_preds: dict[int, list[tuple[int, int]]] = {}
    gt_id_counts: dict[int, int] = {}
    pred_id_counts: dict[int, int] = {}
    pair_counts: dict[tuple[int, int], int] = {}

    tp = 0
    fp = 0
    fn = 0
    id_switches = 0
    total_gt = 0

    for fidx in all_frames:
        gts = gt_frames.get(fidx, [])
        preds = pred_frames.get(fidx, [])
        total_gt += len(gts)

        for gid, _ in gts:
            gt_seen_frames.setdefault(gid, []).append(fidx)
            gt_id_counts[gid] = gt_id_counts.get(gid, 0) + 1
        for pid, _ in preds:
            pred_id_counts[pid] = pred_id_counts.get(pid, 0) + 1

        if not gts and not preds:
            continue
        if not gts:
            fp += len(preds)
            continue
        if not preds:
            fn += len(gts)
            continue

        big_cost = 1e6
        cost: list[list[float]] = []
        for _gid, gbox in gts:
            row: list[float] = []
            for _pid, pbox in preds:
                iou = compute_iou(gbox, pbox)
                row.append(1.0 - iou if iou >= iou_threshold else big_cost)
            cost.append(row)

        matches = _linear_assignment(cost)
        matched_g: set[int] = set()
        matched_p: set[int] = set()

        for r, c in matches:
            if cost[r][c] < big_cost * 0.5:
                gid = gts[r][0]
                pid = preds[c][0]
                matched_g.add(r)
                matched_p.add(c)
                tp += 1

                if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                    id_switches += 1
                last_gt_to_pred[gid] = pid
                gt_matched_preds.setdefault(gid, []).append((fidx, pid))
                pair_counts[(gid, pid)] = pair_counts.get((gid, pid), 0) + 1

        fn += len(gts) - len(matched_g)
        fp += len(preds) - len(matched_p)

    mota = 1.0 - ((fn + fp + id_switches) / total_gt) if total_gt > 0 else 1.0

    # Global ID matching for IDF1
    gt_keys = sorted(gt_id_counts.keys())
    pred_keys = sorted(pred_id_counts.keys())
    idtp = 0
    if gt_keys and pred_keys:
        id_cost = [[-float(pair_counts.get((gk, pk), 0)) for pk in pred_keys] for gk in gt_keys]
        for r, c in _linear_assignment(id_cost):
            idtp += pair_counts.get((gt_keys[r], pred_keys[c]), 0)
    denom = sum(gt_id_counts.values()) + sum(pred_id_counts.values())
    idf1 = (2.0 * idtp / denom) if denom > 0 else 1.0

    # Occlusion Recovery Rate (ORR): fraction of >1 frame GT gaps where same pred_id returns
    occ_events = 0
    occ_recovered = 0
    for gid, frames in gt_seen_frames.items():
        match_map = dict(gt_matched_preds.get(gid, []))
        for i in range(1, len(frames)):
            if frames[i] - frames[i - 1] > 1:
                occ_events += 1
                prev_pid = match_map.get(frames[i - 1])
                curr_pid = match_map.get(frames[i])
                if prev_pid is not None and curr_pid is not None and prev_pid == curr_pid:
                    occ_recovered += 1

    orr = (occ_recovered / occ_events) if occ_events > 0 else 1.0

    return MOTReport(
        frames_evaluated=len(all_frames),
        gt_objects=total_gt,
        tp=tp,
        fp=fp,
        fn=fn,
        id_switches=id_switches,
        mota=mota,
        idf1=idf1,
        occlusion_events=occ_events,
        occlusion_recovered=occ_recovered,
        occlusion_recovery_rate=orr,
    )


def summarize_safety_alarms(events: list[SafetyEvent]) -> dict[str, int]:
    """Count safety alarms, warnings, safe exits, and recoveries."""
    counts = {
        "safe_exits": 0,
        "warnings": 0,
        "critical_alarms": 0,
        "recoveries": 0,
    }
    for ev in events:
        if ev.event_type == "SAFE_BOUNDARY_EXIT":
            counts["safe_exits"] += 1
        elif ev.severity == SafetySeverity.WARNING:
            counts["warnings"] += 1
        elif ev.severity == SafetySeverity.CRITICAL:
            counts["critical_alarms"] += 1
        elif ev.severity == SafetySeverity.RECOVERED:
            counts["recoveries"] += 1
    return counts
