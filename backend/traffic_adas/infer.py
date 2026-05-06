"""CLI inference using a saved checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from traffic_adas.config import DEFAULT_CHECKPOINT
from traffic_adas.predictor import TrafficSignPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--center-crop", action="store_true")
    parser.add_argument("--crop-frac", type=float, default=0.72)
    args = parser.parse_args()

    pred = TrafficSignPredictor(args.checkpoint)
    image = Image.open(args.image).convert("RGB")
    out = pred.predict_pil(image, top_k=args.top_k, center_crop=args.center_crop, crop_frac=args.crop_frac)
    print(f"Checkpoint: {args.checkpoint} ({out['architecture']}, {out['img_size']}px, {out['normalize']})")
    for row in out["predictions"]:
        print(f"  {row['rank']}. class {row['class_id']:2d}  p={row['probability']:.4f}  {row['name']}")


if __name__ == "__main__":
    main()
