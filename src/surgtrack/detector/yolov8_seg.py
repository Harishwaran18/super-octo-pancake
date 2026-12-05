"""YOLOv8-seg surgical tool segmentation wrapper (PyTorch, ONNX, TensorRT)."""

from __future__ import annotations

from typing import Any

from surgtrack.config import DetectorConfig
from surgtrack.datasets.taxonomy import HARMONIZED_INSTRUMENT_CLASSES
from surgtrack.types import ToolDetection


class YOLOv8SegDetector:
    """Per-frame surgical instrument segmentation detector backed by YOLOv8-seg.

    Supports Ultralytics ``.pt``, ONNX ``.onnx``, and TensorRT ``.engine``
    artifacts seamlessly through the Ultralytics runtime, or custom class maps
    for multi-center fine-tuned checkpoints.
    """

    def __init__(
        self,
        cfg: DetectorConfig | None = None,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self.cfg = cfg or DetectorConfig()
        self.class_names = class_names or dict(enumerate(HARMONIZED_INSTRUMENT_CLASSES))
        self._model: Any = None

        if self.cfg.backend != "synthetic":
            self._load_model()

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLOv8SegDetector. "
                "Install with `pip install ultralytics` or use backend='synthetic'."
            ) from exc

        task = "segment"
        self._model = YOLO(self.cfg.weights_path, task=task)
        if hasattr(self._model, "names") and isinstance(self._model.names, dict):
            self.class_names = {int(k): str(v) for k, v in self._model.names.items()}

    def predict(self, frame: Any) -> list[ToolDetection]:
        """Run YOLOv8-seg inference on a single BGR/RGB image."""
        if self.cfg.backend == "synthetic":
            return []

        if self._model is None:
            self._load_model()

        results = self._model.predict(
            source=frame,
            imgsz=self.cfg.imgsz,
            conf=self.cfg.conf_threshold,
            iou=self.cfg.iou_threshold,
            half=self.cfg.half,
            device=self.cfg.device,
            max_det=self.cfg.max_det,
            verbose=False,
        )
        if not results:
            return []

        res = results[0]
        boxes = getattr(res, "boxes", None)
        masks = getattr(res, "masks", None)
        if boxes is None or len(boxes) == 0:
            return []

        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        mask_data = (
            masks.data.cpu().numpy() if masks is not None and masks.data is not None else None
        )

        detections: list[ToolDetection] = []
        for idx, (box, conf, cls_val) in enumerate(
            zip(xyxy_list, conf_list, cls_list, strict=False)
        ):
            cid = int(cls_val)
            cname = self.class_names.get(cid, f"instrument_{cid}")
            seg_mask = mask_data[idx] if mask_data is not None and idx < len(mask_data) else None
            detections.append(
                ToolDetection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(conf),
                    class_id=cid,
                    class_name=cname,
                    mask=seg_mask,
                )
            )
        return detections
