# Model weights

Place your trained YOLOv8 weight files here:

- `best.pt` — accident / road-hazard detection (required for real inference)
- `best_helmet.pt` — helmet-compliance detection (optional)

Neither file is included in this repo (see `.gitignore`). Until `best.pt`
is present, the app runs in **demo mode**: uploads still flow through
`/predict` and results still render and get logged to the dashboard, but
the annotated image is a clearly-labeled placeholder instead of a real
detection.

Once `best.pt` (and optionally `best_helmet.pt`) is dropped in this
folder, `utils/detect.py` and `backend/accident_detector.py` will pick it
up automatically on the next request — no code changes needed.
