"""Per-frame driver-drowsiness detection using MediaPipe face landmarks.

Uses the eye-aspect-ratio (EAR) technique: MediaPipe's Face Mesh gives us
eye-contour landmarks each frame; a sustained low EAR (eyes mostly closed)
is flagged as drowsy. This needs no trained weights of its own, so it
always runs for real (no demo fallback) as long as mediapipe + a webcam
are available.

In addition to annotating each frame, this module keeps a small shared
"status" object (_status) that:
  - the /api/live-status endpoint polls, so the browser can show a banner
    alert the moment closing eyes are detected, and
  - triggers a logged dashboard entry the moment drowsiness starts (an
    "edge" trigger, not every frame), so the dashboard's alert count and
    recent-activity table reflect live-feed events too.
"""
from datetime import datetime, timezone

import cv2

try:
    import mediapipe as mp
    _face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    _MEDIAPIPE_AVAILABLE = True
except Exception as _mp_init_error:  # noqa: BLE001
    # Broad on purpose: some mediapipe installs raise ImportError (package
    # missing), others raise AttributeError (mismatched/partial install --
    # e.g. mp.solutions not present on this build), and a bad protobuf
    # pairing can raise other errors entirely. Any of these should fall
    # back to demo mode rather than crash every route that touches this
    # module.
    _face_mesh = None
    _MEDIAPIPE_AVAILABLE = False
    print(f"[drowsiness_detector] mediapipe unavailable, running in demo mode: {_mp_init_error}")

# Landmark indices for the left/right eye contour (MediaPipe Face Mesh topology).
_LEFT_EYE = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]

EAR_THRESHOLD = 0.21
_CONSECUTIVE_FRAMES_REQUIRED = 15
_closed_frame_count = 0

# How long a drowsy streak must stay "cleared" before the next drowsy streak
# is allowed to log a fresh dashboard alert. Prevents one long eye-closure
# from writing dozens of rows to the database.
_ALERT_COOLDOWN_SECONDS = 10
_last_logged_at = None

# Shared with the /api/live-status route so the front end can poll it.
_status = {
    "drowsy": False,
    "ear": None,
    "updated_at": None,
}


def get_drowsiness_status():
    """Snapshot of the most recent frame's drowsiness state, for polling."""
    return dict(_status)


def _eye_aspect_ratio(landmarks, indices, width, height):
    points = [(landmarks[i].x * width, landmarks[i].y * height) for i in indices]
    p1, p2, p3, p4, p5, p6 = points

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    vertical = dist(p2, p6) + dist(p3, p5)
    horizontal = 2.0 * dist(p1, p4)
    if horizontal == 0:
        return 1.0
    return vertical / horizontal


def detect_drowsiness(frame):
    """Run face-landmark drowsiness detection on a single BGR frame."""
    global _closed_frame_count

    if not _MEDIAPIPE_AVAILABLE:
        return _demo_overlay(frame)

    height, width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = _face_mesh.process(rgb_frame)

    is_drowsy = False
    avg_ear = None

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        left_ear = _eye_aspect_ratio(landmarks, _LEFT_EYE, width, height)
        right_ear = _eye_aspect_ratio(landmarks, _RIGHT_EYE, width, height)
        avg_ear = (left_ear + right_ear) / 2.0

        if avg_ear < EAR_THRESHOLD:
            _closed_frame_count += 1
        else:
            _closed_frame_count = 0

        was_drowsy = _status["drowsy"]
        is_drowsy = _closed_frame_count >= _CONSECUTIVE_FRAMES_REQUIRED

        # Edge trigger: only log the moment a drowsy streak *starts*.
        if is_drowsy and not was_drowsy:
            _log_alert()

        for eye in (_LEFT_EYE, _RIGHT_EYE):
            for idx in eye:
                x, y = int(landmarks[idx].x * width), int(landmarks[idx].y * height)
                cv2.circle(frame, (x, y), 2, (32, 176, 255), -1)
    else:
        _closed_frame_count = 0

    _status["drowsy"] = is_drowsy
    _status["ear"] = round(avg_ear, 3) if avg_ear is not None else None
    _status["updated_at"] = datetime.now(timezone.utc).isoformat()

    status_text = "DROWSY" if is_drowsy else "ALERT"
    color = (0, 0, 255) if is_drowsy else (0, 200, 0)
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    return frame


def _log_alert():
    """Write one 'Alert' row to the dashboard's detection history.

    Guarded by a cooldown so a long eye closure doesn't spam the database,
    and wrapped in try/except since this runs inside a streaming response --
    if there's no active Flask app context for any reason, skip logging
    rather than breaking the video stream.
    """
    global _last_logged_at

    now = datetime.now(timezone.utc)
    if _last_logged_at and (now - _last_logged_at).total_seconds() < _ALERT_COOLDOWN_SECONDS:
        return
    _last_logged_at = now

    try:
        from backend.database import insert_detection
        insert_detection(helmet="Compliant", accident="No incident", drowsiness="Alert")
    except Exception as exc:  # noqa: BLE001 - never let logging break the live feed
        print(f"[drowsiness_detector] could not log alert to dashboard: {exc}")


def _demo_overlay(frame):
    cv2.putText(
        frame,
        "DEMO MODE - install mediapipe for live drowsiness detection",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (32, 176, 255),
        2,
    )
    return frame
