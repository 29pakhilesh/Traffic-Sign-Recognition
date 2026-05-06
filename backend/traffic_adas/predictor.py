"""Load checkpoints and run inference (upload + live / ADAS-style framing)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision import transforms

from traffic_adas.gtsrb_labels import GTSRB_CLASS_NAMES, NUM_CLASSES
from traffic_adas.model import GTSRB_MEAN, GTSRB_STD, IMAGENET_MEAN, IMAGENET_STD, build_model


def _center_crop_pil(image: Image.Image, frac: float) -> Image.Image:
    w, h = image.size
    cw = max(1, int(w * frac))
    ch = max(1, int(h * frac))
    left = (w - cw) // 2
    top = (h - ch) // 2
    return image.crop((left, top, left + cw, top + ch))


def _build_transform(img_size: int, normalize: str) -> transforms.Compose:
    norm = normalize.lower().strip()
    if norm == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif norm == "gtsrb":
        mean, std = GTSRB_MEAN, GTSRB_STD
    else:
        raise ValueError(f"Unknown normalize mode {normalize!r}")
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class TrafficSignPredictor:
    def __init__(self, checkpoint: Path, device: str | None = None) -> None:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.img_size = int(ckpt.get("img_size", 32))
        self.num_classes = int(ckpt.get("num_classes", NUM_CLASSES))
        self.architecture = str(ckpt.get("architecture", "cnn"))
        self.normalize = str(ckpt.get("normalize", "imagenet" if self.architecture == "resnet18" else "gtsrb"))
        self._transform = _build_transform(self.img_size, self.normalize)
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(self.architecture, self.num_classes, pretrained=False)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self._device)
        self.model.eval()

    @property
    def device(self) -> torch.device:
        return self._device

    @torch.no_grad()
    def predict_pil(
        self,
        image: Image.Image,
        top_k: int = 5,
        *,
        center_crop: bool = False,
        crop_frac: float = 0.72,
    ) -> dict[str, Any]:
        im = image.convert("RGB")
        if center_crop:
            im = _center_crop_pil(im, crop_frac)
        x = self._transform(im).unsqueeze(0).to(self._device)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        k = min(top_k, self.num_classes)
        values, indices = torch.topk(probs, k=k)
        rows: list[dict[str, Any]] = []
        for rank, (prob, idx) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
            name = GTSRB_CLASS_NAMES[idx] if idx < len(GTSRB_CLASS_NAMES) else f"Class {idx}"
            rows.append(
                {
                    "rank": rank,
                    "class_id": idx,
                    "name": name,
                    "probability": float(prob),
                }
            )
        top = rows[0] if rows else None
        return {
            "img_size": self.img_size,
            "num_classes": self.num_classes,
            "architecture": self.architecture,
            "normalize": self.normalize,
            "center_crop": center_crop,
            "top": top,
            "predictions": rows,
        }

    def predict_bytes(
        self,
        data: bytes,
        top_k: int = 5,
        *,
        center_crop: bool = False,
        crop_frac: float = 0.72,
    ) -> dict[str, Any]:
        image = Image.open(io.BytesIO(data))
        return self.predict_pil(image, top_k=top_k, center_crop=center_crop, crop_frac=crop_frac)
