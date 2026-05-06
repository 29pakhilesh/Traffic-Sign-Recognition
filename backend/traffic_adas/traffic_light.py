"""Traffic light state classification from a cropped traffic-light image.

Heuristic-based (no training): works well enough for a demo when the detector
crop tightly contains the light.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def classify_traffic_light_state(image: Image.Image) -> dict:
    """Return {'state': 'red'|'yellow'|'green'|'unknown', 'score': float}."""
    # Normalize crop: lights are vertical; focus on the central column strip.
    im = image.convert("RGB").resize((96, 192))
    arr = np.asarray(im).astype(np.float32) / 255.0  # H x W x 3
    if arr.size == 0:
        return {"state": "unknown", "score": 0.0}

    h, w = arr.shape[0], arr.shape[1]
    x1, x2 = int(w * 0.28), int(w * 0.72)
    roi = arr[:, x1:x2, :]

    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    v = np.max(roi, axis=2)  # brightness proxy

    # Weight brighter pixels more, to focus on lit lens.
    bright = np.clip((v - 0.35) / 0.65, 0, 1) ** 2

    def _energy(mask: np.ndarray) -> float:
        m = bright * mask
        return float(np.sum(m) / (np.sum(bright) + 1e-6))

    red_mask = np.clip(r - 0.55 * (g + b), 0, 1)
    green_mask = np.clip(g - 0.55 * (r + b), 0, 1)
    yellow_mask = np.clip(((r + g) / 2) - 0.9 * b, 0, 1)

    # Lights are stacked: red=top, yellow=mid, green=bottom.
    third = h // 3
    top = slice(0, third)
    mid = slice(third, 2 * third)
    bot = slice(2 * third, h)

    red_energy = _energy(red_mask[top, :])
    yellow_energy = _energy(yellow_mask[mid, :])
    green_energy = _energy(green_mask[bot, :])

    energies = {
        "red": float(red_energy),
        "yellow": float(yellow_energy),
        "green": float(green_energy),
    }
    state = max(energies, key=energies.get)
    score = float(energies[state])

    # If everything is weak, call it unknown.
    if score < 0.12:
        return {"state": "unknown", "score": score, "energies": energies}
    return {"state": state, "score": score, "energies": energies}

