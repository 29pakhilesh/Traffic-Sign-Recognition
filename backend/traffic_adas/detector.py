"""Deep-learning traffic-sign detection (for ADAS-style full-frame input).

We use Ultralytics YOLO (if weights are available) to detect sign-like boxes,
then crop the best box and pass it to the GTSRB classifier.
"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

try:
    from ultralytics import YOLO
except Exception:  # noqa: BLE001
    YOLO = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DetectedBox:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    cls: int | None = None
    label: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "confidence": self.confidence,
            "cls": self.cls,
            "label": self.label,
        }


class TrafficSignDetector:
    """YOLO-based detector. Works best with a sign-trained weights file."""

    def __init__(self, weights: Path | None = None) -> None:
        if YOLO is None:
            raise RuntimeError("ultralytics is not installed. Run: pip install -r backend/requirements.txt")

        default = os.environ.get("DETECTOR_WEIGHTS", "")
        w = weights or (Path(default) if default else Path("backend/outputs/yolo_signs.pt"))

        # If custom weights don't exist, fall back to a generic YOLO model.
        # Note: COCO models won't detect most signs (except e.g. stop sign), but keeps pipeline runnable.
        self.weights = w
        if w.is_file():
            self.model = YOLO(str(w))
            self.is_generic = False
        else:
            self.model = YOLO("yolov8n.pt")
            self.is_generic = True

    def detect(self, image: Image.Image, *, conf: float = 0.25, max_det: int = 25) -> list[DetectedBox]:
        im = image.convert("RGB")
        arr = np.array(im)
        res = self.model.predict(arr, conf=conf, max_det=max_det, verbose=False)
        if not res:
            return []
        r0 = res[0]
        boxes = getattr(r0, "boxes", None)
        if boxes is None or boxes.xyxy is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones((xyxy.shape[0],), dtype=float)
        clses = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else None
        names = getattr(r0, "names", None) or {}

        out: list[DetectedBox] = []
        for i in range(xyxy.shape[0]):
            x1, y1, x2, y2 = [float(v) for v in xyxy[i].tolist()]
            c = float(scores[i])
            cls_i = int(clses[i]) if clses is not None else None
            label = str(names.get(cls_i, cls_i)) if cls_i is not None else None
            out.append(DetectedBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=c, cls=cls_i, label=label))
        return out

    def crop_best(self, image: Image.Image, boxes: list[DetectedBox]) -> tuple[Image.Image | None, DetectedBox | None]:
        if not boxes:
            return None, None
        w, h = image.size

        def score(b: DetectedBox) -> float:
            area = max(0.0, (b.x2 - b.x1)) * max(0.0, (b.y2 - b.y1))
            return b.confidence * (area / max(w * h, 1.0))

        best = max(boxes, key=score)
        x1 = int(max(0, min(w - 1, best.x1)))
        y1 = int(max(0, min(h - 1, best.y1)))
        x2 = int(max(1, min(w, best.x2)))
        y2 = int(max(1, min(h, best.y2)))
        if x2 <= x1 or y2 <= y1:
            return None, None
        crop = image.crop((x1, y1, x2, y2))
        return crop, best

    def crop(self, image: Image.Image, box: DetectedBox, *, pad: float = 0.06) -> Image.Image:
        """Crop with a small padding to include borders."""
        w, h = image.size
        bw = max(1.0, box.x2 - box.x1)
        bh = max(1.0, box.y2 - box.y1)
        px = bw * pad
        py = bh * pad
        x1 = int(max(0, min(w - 1, box.x1 - px)))
        y1 = int(max(0, min(h - 1, box.y1 - py)))
        x2 = int(max(1, min(w, box.x2 + px)))
        y2 = int(max(1, min(h, box.y2 + py)))
        return image.crop((x1, y1, x2, y2))

    def detect_from_bytes(self, data: bytes) -> tuple[Image.Image, list[DetectedBox]]:
        im = Image.open(io.BytesIO(data)).convert("RGB")
        return im, self.detect(im)

