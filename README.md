# SafeVision AI

SafeVision AI is a Flask-based road-safety monitoring project. It runs a trained
YOLO model on uploaded images and provides live webcam feeds for accident and
driver-drowsiness monitoring.

## Features

- Upload road images for YOLO-based accident detection.
- Show annotated results in the browser.
- Stream a webcam through accident or drowsiness detection.
- Provide a dashboard and model-report pages.

## Run locally

1. Install Python 3.11 or 3.12. MediaPipe support can be limited on newer Python releases.
2. From this `SafeVision-AI` folder, create and activate a virtual environment:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install the required packages and start the app:

   ```powershell
   pip install -r requirements.txt
   flask --app app run --debug
   ```

4. Open `http://127.0.0.1:5000` and use **Analyze a road image** to upload a JPG, PNG, or WEBP image.

The accident model must be present at `models/best.pt`. Helmet detection additionally
requires `models/best_helmet.pt`; it is loaded only when that feature is used.

### Demo mode

If `models/best.pt` isn't present yet, the app still runs end-to-end: uploads are
accepted, an annotated "DEMO MODE" placeholder image is generated, and the result is
logged to the dashboard, so you can exercise the full upload → result → dashboard flow
before wiring up trained weights. Drop your trained `.pt` files into `models/` (see
`models/README.md`) and real inference picks up automatically — no code changes needed.

## Project structure

```
app.py                     Flask routes (upload, dashboard, live feeds)
backend/
  database.py               SQLite-backed detection history + dashboard stats
  accident_detector.py       Per-frame accident detection for the live feed
  drowsiness_detector.py     Per-frame drowsiness detection (MediaPipe EAR)
utils/
  detect.py                  Image upload inference (+ demo-mode fallback)
templates/                  Jinja pages: index, detect, dashboard, reports, result
static/css, static/js       Front-end styling and interactivity
models/                     Drop best.pt / best_helmet.pt here (not tracked in git)
tests/test_app.py           Smoke tests that run against demo mode
```

## Tests

Run the web-flow tests with:

```powershell
python -m unittest discover -s tests -v
```
