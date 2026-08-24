# import os
# from pathlib import Path

# import cv2
# from flask import Flask, Response, render_template, request, redirect, url_for, flash
# from werkzeug.utils import secure_filename

# from backend.accident_detector import detect_accident
# from backend.drowsiness_detector import detect_drowsiness
# from utils.detect import UPLOAD_DIR, load_model, predict_image


# app = Flask(__name__, template_folder="templates", static_folder="static")
# app.config["SECRET_KEY"] = "change-me-in-production"
# app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

# # Load the trained YOLO model once when the Flask app starts.
# load_model()


# @app.route("/")
# def index():
#     return render_template("index.html")


# @app.route("/dashboard")
# def dashboard():
#     return render_template("dashboard.html")


# @app.route("/reports")
# def reports():
#     return render_template("reports.html")


# @app.route("/predict", methods=["GET", "POST"])
# def predict():
#     if request.method == "POST":
#         file = request.files.get("image")
#         if not file or not file.filename:
#             flash("Please upload an image first.")
#             return redirect(url_for("index"))

#         filename = secure_filename(file.filename)
#         upload_path = UPLOAD_DIR / filename
#         file.save(upload_path)

#         try:
#             result_name = f"result_{Path(filename).stem}.png"
#             result_path = predict_image(upload_path, result_name)
#             return render_template("result.html", image_path=result_path)
#         except FileNotFoundError as exc:
#             flash(str(exc))
#             return redirect(url_for("index"))
#         except RuntimeError as exc:
#             flash(str(exc))
#             return redirect(url_for("index"))

#     return redirect(url_for("index"))


# @app.route("/accident_feed")
# def accident_feed():
#     def generate_frames():
#         camera = cv2.VideoCapture(0)
#         if not camera.isOpened():
#             raise RuntimeError("Unable to access the webcam.")

#         try:
#             while True:
#                 success, frame = camera.read()
#                 if not success:
#                     break

#                 processed_frame = detect_accident(frame)
#                 ret, buffer = cv2.imencode(".jpg", processed_frame)
#                 if not ret:
#                     continue

#                 frame_bytes = buffer.tobytes()
#                 yield (
#                     b"--frame\r\n"
#                     b"Content-Type: image/jpeg\r\n"
#                     b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n"
#                     + frame_bytes
#                     + b"\r\n"
#                 )
#         finally:
#             camera.release()

#     return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# @app.route("/drowsiness_feed")
# def drowsiness_feed():
#     def generate_frames():
#         camera = cv2.VideoCapture(0)
#         if not camera.isOpened():
#             raise RuntimeError("Unable to access the webcam.")

#         try:
#             while True:
#                 success, frame = camera.read()
#                 if not success:
#                     break

#                 processed_frame = detect_drowsiness(frame)
#                 ret, buffer = cv2.imencode(".jpg", processed_frame)
#                 if not ret:
#                     continue

#                 frame_bytes = buffer.tobytes()
#                 yield (
#                     b"--frame\r\n"
#                     b"Content-Type: image/jpeg\r\n"
#                     b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n\r\n"
#                     + frame_bytes
#                     + b"\r\n"
#                 )
#         finally:
#             camera.release()

#     return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5000, debug=True)
from pathlib import Path
from uuid import uuid4

from flask import Flask, Response, jsonify, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

from backend.database import get_dashboard_statistics, init_db, insert_detection
from utils.detect import UPLOAD_DIR, predict_image_with_summary


app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

app.config["SECRET_KEY"] = "change-me-in-production"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
init_db(app)


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# =========================
# HOME
# =========================

@app.route("/")
def index():
    return render_template("index.html")


# =========================
# DASHBOARD
# =========================

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/api/dashboard-stats")
def dashboard_stats():
    return jsonify(get_dashboard_statistics())


@app.route("/api/live-status")
def live_status():
    """Polled by the Live Feed page to show a top-of-page alert banner
    the moment the drowsiness stream detects closing eyes."""
    try:
        from backend.drowsiness_detector import get_drowsiness_status
    except Exception:
        return jsonify({"drowsy": False, "ear": None, "updated_at": None, "available": False})

    status = get_drowsiness_status()
    status["available"] = True
    return jsonify(status)


# =========================
# REPORTS
# =========================

@app.route("/reports")
def reports():
    return render_template("reports.html")


# =========================
# IMAGE PREDICTION
# =========================

@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        file = request.files.get("image")

        if not file or not file.filename:
            flash("Please upload an image first.")
            return redirect(url_for("index"))

        filename = secure_filename(file.filename)
        extension = Path(filename).suffix.lower()
        if not filename or extension not in ALLOWED_IMAGE_EXTENSIONS:
            flash("Please upload a JPG, JPEG, PNG, or WEBP image.")
            return redirect(url_for("index"))

        # A generated filename prevents two uploads with the same name from
        # overwriting each other or exposing a previous user's result.
        unique_name = f"{uuid4().hex}{extension}"
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        upload_path = UPLOAD_DIR / unique_name

        file.save(upload_path)

        try:

            result_name = f"result_{Path(unique_name).stem}.jpg"

            result_path, labels = predict_image_with_summary(
                upload_path,
                result_name
            )
            record_completed_detection(labels)

            return render_template(
                "result.html",
                image_path=result_path
            )

        except FileNotFoundError as exc:

            flash(str(exc))
            return redirect(url_for("index"))

        except RuntimeError as exc:

            flash(str(exc))
            return redirect(url_for("index"))

    return redirect(url_for("index"))


@app.errorhandler(413)
def file_too_large(_error):
    flash("Image is too large. The maximum upload size is 16 MB.")
    return redirect(url_for("index"))


def record_completed_detection(labels):
    """Save statistics only after a model run has completed successfully."""
    normalized_labels = {label.lower() for label in labels}
    helmet = "Violation" if any("no helmet" in label or "without helmet" in label for label in normalized_labels) else "Compliant"
    accident = ", ".join(labels[:3]) if labels else "No incident"
    drowsiness = "Alert" if any("drows" in label for label in normalized_labels) else "Normal"
    insert_detection(helmet=helmet, accident=accident, drowsiness=drowsiness)


def get_camera_index():
    """Accept a simple camera number, e.g. 0 for the built-in webcam."""
    try:
        index = int(request.args.get("camera", "0"))
    except ValueError:
        return 0
    return index if 0 <= index <= 10 else 0


# =========================
# ACCIDENT LIVE CAMERA
# =========================

@app.route("/accident_feed")
def accident_feed():
    camera_index = get_camera_index()

    def generate_frames():
        try:
            import cv2
            from backend.accident_detector import detect_accident
        except Exception as exc:
            raise RuntimeError("Live accident detection requires OpenCV and Ultralytics.") from exc

        camera = cv2.VideoCapture(camera_index)

        if not camera.isOpened():
            raise RuntimeError("Unable to access the webcam.")

        try:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                # Run accident detection
                processed_frame = detect_accident(frame)

                # Convert frame to JPEG
                ret, buffer = cv2.imencode(
                    ".jpg",
                    processed_frame
                )

                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(frame_bytes)).encode()
                    + b"\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )

        finally:

            camera.release()

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# =========================
# DROWSINESS LIVE CAMERA
# =========================

@app.route("/drowsiness_feed")
def drowsiness_feed():
    camera_index = get_camera_index()

    def generate_frames():
        try:
            import cv2
            from backend.drowsiness_detector import detect_drowsiness
        except Exception as exc:
            raise RuntimeError("Live drowsiness detection requires OpenCV and MediaPipe.") from exc

        camera = cv2.VideoCapture(camera_index)

        if not camera.isOpened():
            raise RuntimeError("Unable to access the webcam.")

        try:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                # IMPORTANT:
                # Run MediaPipe drowsiness detection
                # on every camera frame.
                processed_frame = detect_drowsiness(frame)

                # Convert processed frame to JPEG
                ret, buffer = cv2.imencode(
                    ".jpg",
                    processed_frame
                )

                if not ret:
                    continue

                frame_bytes = buffer.tobytes()

                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(frame_bytes)).encode()
                    + b"\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )

        finally:

            camera.release()

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# =========================
# RUN FLASK
# =========================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )
