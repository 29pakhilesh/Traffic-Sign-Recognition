#!/usr/bin/env python3
"""Train a YOLO detector for traffic signs using the TT100K dataset.

This enables ADAS-style "sign anywhere in frame" detection.

Notes:
- TT100K is large (~18GB) and will auto-download on first run via Ultralytics.
- This trains a detector (bounding boxes), not the GTSRB classifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="yolov8n.pt", help="Starting weights (pretrained recommended).")
    parser.add_argument("--data", default="TT100K.yaml", help="Ultralytics dataset YAML name/path.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--project", type=Path, default=Path("outputs/detector_runs"))
    parser.add_argument("--name", default="tt100k_yolo")
    parser.add_argument("--out-weights", type=Path, default=Path("outputs/yolo_signs.pt"))
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project),
        name=args.name,
    )

    # Ultralytics saves best.pt under runs/detect/.../weights/best.pt
    save_dir = Path(getattr(results, "save_dir", ""))  # type: ignore[arg-type]
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"Could not find best weights at {best}")

    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    args.out_weights.write_bytes(best.read_bytes())
    print(f"Wrote detector weights to {args.out_weights}")


if __name__ == "__main__":
    main()

