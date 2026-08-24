"""Per-frame accident / road-hazard detection for the live webcam feed.

Shares the same weight file (models/best.pt) as the image-upload flow in
utils/detect.py, but operates on individual frames pulled from OpenCV
instead of a saved file.
"""
import cv2

from utils.detect import ACCIDENT_MODEL_PATH, CONFIDENCE_THRESHOLD

_model = None
_attempted_load = False


def _get_model():
    global _model, _attempted_load

    if _attempted_load:
        return _model

    _attempted_load = True

    if not ACCIDENT_MODEL_PATH.exists():
        return None

    try:
        from ultralytics import YOLO
        _model = YOLO(str(ACCIDENT_MODEL_PATH))
    except Exception:
        _model = None

    return _model


def detect_accident(frame):
    """Run accident detection on a single BGR frame and return it annotated."""
    model = _get_model()

    if model is None:
        return _demo_overlay(frame)

    results = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    return results[0].plot()


def _demo_overlay(frame):
    """Overlay a clear "no model loaded" banner instead of crashing the feed."""
    height, width = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 34), (26, 22, 20), -1)
    frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
    cv2.putText(
        frame,
        "DEMO MODE - add models/best.pt for live accident detection",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (32, 176, 255),
        2,
    )
    return frame
