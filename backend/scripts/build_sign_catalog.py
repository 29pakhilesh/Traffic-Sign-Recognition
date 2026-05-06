#!/usr/bin/env python3
"""Export one reference PNG per GTSRB class from the local training set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from traffic_adas.config import REPO_ROOT, SIGN_CATALOG_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data",
        help="Root that contains gtsrb/GTSRB/Training (same as torchvision GTSRB root)",
    )
    args = parser.parse_args()

    training = args.data_dir / "gtsrb" / "GTSRB" / "Training"
    if not training.is_dir():
        raise SystemExit(f"Missing training folder: {training}\nDownload GTSRB or run train with download.")

    SIGN_CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    saved = 0
    for cid in range(43):
        folder = training / f"{cid:05d}"
        if not folder.is_dir():
            continue
        ppm = next(folder.glob("*.ppm"), None)
        if ppm is None:
            continue
        im = Image.open(ppm).convert("RGB")
        im.thumbnail((256, 256))
        out = SIGN_CATALOG_DIR / f"{cid:02d}.png"
        im.save(out, format="PNG", optimize=True)
        saved += 1
        print(out)

    print(f"Wrote {saved} catalog images to {SIGN_CATALOG_DIR}")


if __name__ == "__main__":
    main()
