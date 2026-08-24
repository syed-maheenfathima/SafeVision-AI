"""Image inference for SafeVision AI.

Loads the trained YOLOv8 weights from models/best.pt (accidents / road
hazards) and models/best_helmet.pt (helmet compliance) when they are
present, runs detection on an uploaded image, draws the results, and saves
an annotated copy to static/results/.

If the weight files are missing -- e.g. when running this project for the
first time before dropping in trained weights -- predict_image_with_summary
falls back to a clearly labeled "demo mode" annotation instead of crashing,
so the rest of the app (upload -> result -> dashboard) can be exercised
end-to-end.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT_DIR / "static" / "uploads"
RESULTS_DIR = ROOT_DIR / "static" / "results"
MODELS_DIR = ROOT_DIR / "models"

ACCIDENT_MODEL_PATH = MODELS_DIR / "best.pt"
HELMET_MODEL_PATH = MODELS_DIR / "best_helmet.pt"

CONFIDENCE_THRESHOLD = 0.35

_accident_model = None
_helmet_model = None
_models_loaded = False


def load_model():
    """Lazily load whichever trained weight files are present.

    Safe to call multiple times; only loads once. Returns True if at least
    one model loaded successfully, False if the app should run in demo mode.
    """
    global _accident_model, _helmet_model, _models_loaded

    if _models_loaded:
        return _accident_model is not None or _helmet_model is not None

    _models_loaded = True

    try:
        from ultralytics import YOLO
    except ImportError:
        return False

    if ACCIDENT_MODEL_PATH.exists():
        try:
            _accident_model = YOLO(str(ACCIDENT_MODEL_PATH))
        except Exception:
            _accident_model = None

    if HELMET_MODEL_PATH.exists():
        try:
            _helmet_model = YOLO(str(HELMET_MODEL_PATH))
        except Exception:
            _helmet_model = None

    return _accident_model is not None or _helmet_model is not None


def predict_image_with_summary(upload_path, result_name):
    """Run inference on an uploaded image and save an annotated copy.

    Returns a tuple of (result_path, labels):
      - result_path is relative to the static/ folder, ready for
        url_for('static', filename=result_path) in a template.
      - labels is a flat list of human-readable detection strings, e.g.
        ["No Helmet (0.82)", "Accident (0.91)"], used by app.py to decide
        whether to flag a violation / accident / drowsiness event.
    """
    upload_path = Path(upload_path)
    if not upload_path.exists():
        raise FileNotFoundError(f"Uploaded image not found: {upload_path.name}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / result_name

    has_model = load_model()

    if not has_model:
        labels = _run_demo_inference(upload_path, result_path)
    else:
        labels = _run_real_inference(upload_path, result_path)

    return f"results/{result_name}", labels


def _run_real_inference(upload_path, result_path):
    import cv2

    frame = cv2.imread(str(upload_path))
    if frame is None:
        raise RuntimeError("Could not read the uploaded image. Try a different file.")

    labels = []
    annotated = frame

    if _accident_model is not None:
        results = _accident_model.predict(
            source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False
        )
        result = results[0]
        annotated = result.plot()
        labels.extend(_labels_from_result(result))

    if _helmet_model is not None:
        results = _helmet_model.predict(
            source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False
        )
        result = results[0]
        annotated = _draw_boxes_on(annotated, result)
        labels.extend(_labels_from_result(result))

    cv2.imwrite(str(result_path), annotated)

    if not labels:
        labels = ["No detections above confidence threshold"]

    return labels


def _labels_from_result(result):
    labels = []
    names = result.names
    boxes = result.boxes
    if boxes is None:
        return labels
    for box in boxes:
        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        labels.append(f"{class_name} ({confidence:.2f})")
    return labels


def _draw_boxes_on(frame, result):
    import cv2

    boxes = result.boxes
    names = result.names
    if boxes is None:
        return frame

    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
        cls_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 176, 255), 2)
        label = f"{class_name} {confidence:.2f}"
        cv2.putText(
            frame, label, (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 176, 255), 2
        )

    return frame


def _run_demo_inference(upload_path, result_path):
    """Draw a clearly-labeled placeholder annotation.

    Used when models/best.pt / models/best_helmet.pt aren't present, so the
    full upload -> result -> dashboard flow can still be tried out.
    """
    image = Image.open(upload_path).convert("RGB")
    width, height = image.size

    draw = ImageDraw.Draw(image, "RGBA")

    # Sample bounding box roughly centered in the frame.
    box_w, box_h = width * 0.5, height * 0.5
    x1 = (width - box_w) / 2
    y1 = (height - box_h) / 2
    x2, y2 = x1 + box_w, y1 + box_h

    draw.rectangle([x1, y1, x2, y2], outline=(255, 176, 32, 255), width=4)

    banner_height = max(32, int(height * 0.08))
    draw.rectangle([0, 0, width, banner_height], fill=(20, 22, 26, 220))

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=int(banner_height * 0.45))
    except IOError:
        font = ImageFont.load_default()

    draw.text(
        (12, banner_height * 0.2),
        "DEMO MODE — add models/best.pt to run real inference",
        fill=(255, 176, 32, 255),
        font=font,
    )

    image.save(result_path)

    return ["Demo placeholder detection (no trained weights loaded)"]
