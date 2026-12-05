"""Unified multi-center dataset adapters and domain-balanced sampler.

Supports loading sequence annotations from:
- CholecTrack20 (COCO-track JSON with track IDs and occlusion metadata)
- m2cai16-tool-locations (per-frame XML/JSON bounding boxes)
- EndoVis 2017 / 2018 (YOLO-seg / COCO instance segmentation manifests)
- AutoLaparo (frame-level tool bounding boxes + masks)
"""

from __future__ import annotations

import json
import random
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from surgtrack.datasets.taxonomy import map_label


@dataclass
class AnnotatedToolBox:
    """Harmonized ground-truth instrument annotation for one frame."""

    frame_idx: int
    track_id: int
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    occluded: bool = False
    polygon: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class SurgicalSequence:
    """Multi-center surgical video sequence with hospital/platform metadata."""

    sequence_id: str
    dataset_name: str
    center_id: str
    procedure_type: str
    frame_width: int
    frame_height: int
    frames: dict[int, list[AnnotatedToolBox]] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def iter_frames(self) -> Iterator[tuple[int, list[AnnotatedToolBox]]]:
        for fidx in sorted(self.frames):
            yield fidx, self.frames[fidx]


def load_cholectrack_json(
    json_path: str | Path,
    center_id: str = "ihu_strasbourg",
) -> SurgicalSequence:
    """Parse a CholecTrack20-style COCO tracking JSON into a ``SurgicalSequence``."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    categories = {c["id"]: c["name"] for c in data.get("categories", [])}
    images = {img["id"]: img for img in data.get("images", [])}

    width = 1280
    height = 720
    if images:
        first_img = next(iter(images.values()))
        width = int(first_img.get("width", 1280))
        height = int(first_img.get("height", 720))

    seq = SurgicalSequence(
        sequence_id=Path(json_path).stem,
        dataset_name="cholectrack20",
        center_id=center_id,
        procedure_type="cholecystectomy",
        frame_width=width,
        frame_height=height,
    )

    for ann in data.get("annotations", []):
        img_meta = images.get(ann["image_id"], {})
        frame_idx = int(img_meta.get("frame_index", ann["image_id"]))
        x, y, w, h = ann["bbox"]
        raw_name = categories.get(ann["category_id"], "grasper")
        cid, cname = map_label("cholectrack20", raw_name)
        tid = int(ann.get("track_id", ann.get("instance_id", ann["id"])))
        occ = bool(ann.get("occluded", False) or ann.get("iscrowd", 0) == 1)

        seq.frames.setdefault(frame_idx, []).append(
            AnnotatedToolBox(
                frame_idx=frame_idx,
                track_id=tid,
                class_id=cid,
                class_name=cname,
                bbox=(float(x), float(y), float(x + w), float(y + h)),
                occluded=occ,
            )
        )
    return seq


def parse_m2cai16_voc_xml(
    xml_path: str | Path,
    frame_idx: int,
    sequence_id: str = "m2cai16_seq",
    center_id: str = "tum_m2cai",
) -> list[AnnotatedToolBox]:
    """Parse a single Pascal-VOC XML frame annotation from m2cai16-tool-locations."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    items: list[AnnotatedToolBox] = []

    for idx, obj in enumerate(root.findall("object"), start=1):
        name_el = obj.find("name")
        box_el = obj.find("bndbox")
        if name_el is None or box_el is None or not name_el.text:
            continue
        cid, cname = map_label("m2cai16", name_el.text)
        xmin = float(box_el.findtext("xmin", "0"))
        ymin = float(box_el.findtext("ymin", "0"))
        xmax = float(box_el.findtext("xmax", "0"))
        ymax = float(box_el.findtext("ymax", "0"))
        items.append(
            AnnotatedToolBox(
                frame_idx=frame_idx,
                track_id=idx,  # m2cai16 provides per-frame boxes without persistent IDs
                class_id=cid,
                class_name=cname,
                bbox=(xmin, ymin, xmax, ymax),
                occluded=False,
            )
        )
    return items


class MultiCenterSampler:
    """Domain-balanced sequence sampler across multiple hospital centers & datasets.

    Prevents large datasets (e.g., CholecTrack20) from overwhelming smaller
    robotic datasets (EndoVis 2017/2018) during multi-center training.
    """

    def __init__(self, sequences: list[SurgicalSequence], seed: int = 42) -> None:
        self.sequences = sequences
        self._rng = random.Random(seed)
        self._by_center: dict[str, list[SurgicalSequence]] = {}
        for seq in sequences:
            self._by_center.setdefault(seq.center_id, []).append(seq)

    @property
    def centers(self) -> list[str]:
        return sorted(self._by_center.keys())

    def sample_balanced_batch(self, batch_size: int) -> list[SurgicalSequence]:
        """Sample sequences uniformly across clinical centers first, then sequences."""
        if not self.sequences:
            return []
        centers = self.centers
        sampled: list[SurgicalSequence] = []
        for _ in range(batch_size):
            center = self._rng.choice(centers)
            sampled.append(self._rng.choice(self._by_center[center]))
        return sampled
