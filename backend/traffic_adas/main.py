"""FastAPI server: REST API + static frontend (upload + live inference)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from traffic_adas.config import DEFAULT_CHECKPOINT, FRONTEND_DIR, SIGN_CATALOG_DIR
from traffic_adas.detector import TrafficSignDetector
from traffic_adas.gtsrb_labels import NUM_CLASSES
from traffic_adas.predictor import TrafficSignPredictor
from traffic_adas.traffic_light import classify_traffic_light_state

CHECKPOINT = Path(os.environ.get("CHECKPOINT", str(DEFAULT_CHECKPOINT)))

_predictor: TrafficSignPredictor | None = None
_detector: TrafficSignDetector | None = None


def _catalog_count() -> int:
    return sum(1 for i in range(NUM_CLASSES) if (SIGN_CATALOG_DIR / f"{i:02d}.png").is_file())


def _load_model() -> None:
    global _predictor, _detector
    if CHECKPOINT.is_file():
        _predictor = TrafficSignPredictor(CHECKPOINT)
    else:
        _predictor = None
    try:
        _detector = TrafficSignDetector()
    except Exception:
        _detector = None


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _load_model()
    yield


app = FastAPI(title="Traffic Sign ADAS Demo", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
def status() -> dict:
    cat = _catalog_count()
    return {
        "model_loaded": _predictor is not None,
        "checkpoint": str(CHECKPOINT),
        "device": str(_predictor.device) if _predictor else None,
        "architecture": _predictor.architecture if _predictor else None,
        "img_size": _predictor.img_size if _predictor else None,
        "normalize": _predictor.normalize if _predictor else None,
        "catalog_images": cat,
        "catalog_complete": cat >= NUM_CLASSES,
        "detector_loaded": _detector is not None,
        "detector_generic": getattr(_detector, "is_generic", None) if _detector else None,
    }


@app.get("/api/catalog/{class_id}.png")
def catalog_png(class_id: int) -> FileResponse:
    if class_id < 0 or class_id >= NUM_CLASSES:
        raise HTTPException(status_code=404, detail="Unknown class id")
    path = SIGN_CATALOG_DIR / f"{class_id:02d}.png"
    if not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Catalog image not built yet. Run: python scripts/build_sign_catalog.py",
        )
    return FileResponse(path, media_type="image/png")


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=43),
    center_crop: bool = Query(
        False,
        description="Crop central region before classify (useful for webcam / full-frame ADAS-style demos).",
    ),
    crop_frac: float = Query(0.72, ge=0.35, le=1.0),
) -> JSONResponse:
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"No checkpoint at {CHECKPOINT}. Train with: python -m traffic_adas.train",
        )
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file (PNG or JPEG).")
    raw = await file.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 8MB).")
    try:
        out = _predictor.predict_bytes(
            raw,
            top_k=top_k,
            center_crop=center_crop,
            crop_frac=crop_frac,
        )
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Could not read image.") from exc
    return JSONResponse(out)


@app.post("/api/predict_detect")
async def predict_detect(
    file: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=43),
    det_conf: float = Query(0.25, ge=0.05, le=0.9),
    max_det: int = Query(25, ge=1, le=100),
) -> JSONResponse:
    """ADAS-style: detect sign in full frame, crop, then classify the crop."""
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"No checkpoint at {CHECKPOINT}. Train with: python -m traffic_adas.train",
        )
    if _detector is None:
        raise HTTPException(
            status_code=503,
            detail="Detector not available. Run: make install (ultralytics) and restart server.",
        )
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file (PNG or JPEG).")
    raw = await file.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 8MB).")
    try:
        im, boxes = _detector.detect_from_bytes(raw)
        crop, best = _detector.crop_best(im, boxes)
        if crop is None or best is None:
            raise HTTPException(status_code=404, detail="No sign detected in frame.")
        out = _predictor.predict_pil(crop, top_k=top_k, center_crop=False)
        out["detection"] = {
            "best_box": best.as_dict(),
            "num_boxes": len(boxes),
            "generic_detector": bool(getattr(_detector, "is_generic", False)),
        }
    except HTTPException:
        raise
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Could not read image.") from exc
    return JSONResponse(out)


@app.post("/api/adas_frame")
async def adas_frame(
    file: UploadFile = File(...),
    top_k: int = Query(3, ge=1, le=5),
    det_conf: float = Query(0.25, ge=0.05, le=0.9),
    max_det: int = Query(25, ge=1, le=100),
) -> JSONResponse:
    """Detect traffic lights + signs and return boxes + labels (demo ADAS overlay)."""
    if _predictor is None:
        raise HTTPException(
            status_code=503,
            detail=f"No checkpoint at {CHECKPOINT}. Train with: python -m traffic_adas.train",
        )
    if _detector is None:
        raise HTTPException(
            status_code=503,
            detail="Detector not available. Run: make install (ultralytics) and restart server.",
        )
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload an image file (PNG or JPEG).")
    raw = await file.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image too large (max 8MB).")
    try:
        im, boxes = _detector.detect_from_bytes(raw)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Could not read image.") from exc

    w, h = im.size
    dets: list[dict] = []
    for b in boxes:
        label = (b.label or "").lower()
        crop = _detector.crop(im, b)

        kind = "object"
        extra: dict = {}

        # Custom sign weights: classify every box. Generic COCO: classify every box except traffic lights
        # (demo “ADAS” mode — may suggest nonsense classes on non-sign objects).
        if "traffic light" in label:
            kind = "traffic_light"
            extra = classify_traffic_light_state(crop)
        else:
            kind = "traffic_sign"
            cls_out = _predictor.predict_pil(crop, top_k=top_k, center_crop=False)
            extra = {"top": cls_out.get("top"), "predictions": cls_out.get("predictions", [])}
            if getattr(_detector, "is_generic", False):
                extra["coco_label"] = b.label
                extra["note"] = "Generic COCO detector: every detection is treated as a sign candidate (demo)."

        dets.append(
            {
                "kind": kind,
                "box": {
                    "x1": b.x1 / max(w, 1),
                    "y1": b.y1 / max(h, 1),
                    "x2": b.x2 / max(w, 1),
                    "y2": b.y2 / max(h, 1),
                    "confidence": b.confidence,
                    "label": b.label,
                },
                "extra": extra,
            }
        )

    return JSONResponse(
        {
            "frame": {"width": w, "height": h},
            "detections": dets,
            "generic_detector": bool(getattr(_detector, "is_generic", False)),
        }
    )


app.mount("/static", StaticFiles(directory=FRONTEND_DIR / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("traffic_adas.main:app", host="127.0.0.1", port=port, reload=True)
