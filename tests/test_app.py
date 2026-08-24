"""Basic web-flow tests for SafeVision AI.

These run against the app in demo mode -- they don't require models/best.pt
or models/best_helmet.pt to be present -- so they can act as a smoke test
right after cloning the project.

Run with:
    python -m unittest discover -s tests -v
"""
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from app import app


def _sample_image_bytes():
    image = Image.new("RGB", (200, 150), color=(80, 120, 200))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


class SafeVisionWebFlowTests(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()

    def test_index_loads(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"SafeVision", response.data)

    def test_dashboard_loads(self):
        response = self.client.get("/dashboard")
        self.assertEqual(response.status_code, 200)

    def test_detect_page_loads(self):
        response = self.client.get("/detect")
        self.assertEqual(response.status_code, 200)

    def test_reports_page_loads(self):
        response = self.client.get("/reports")
        self.assertEqual(response.status_code, 200)

    def test_dashboard_stats_api(self):
        response = self.client.get("/api/dashboard-stats")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("total_detections", data)
        self.assertIn("recent", data)

    def test_predict_without_file_redirects_with_flash(self):
        response = self.client.post("/predict", data={}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"upload an image first", response.data)

    def test_predict_rejects_bad_extension(self):
        data = {"image": (io.BytesIO(b"not a real image"), "notes.txt")}
        response = self.client.post(
            "/predict", data=data, content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"JPG, JPEG, PNG, or WEBP", response.data)

    def test_predict_runs_end_to_end_in_demo_mode(self):
        data = {"image": (_sample_image_bytes(), "sample.jpg")}
        response = self.client.post(
            "/predict", data=data, content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(response.status_code, 200)
        # The result page renders the annotated (demo) image.
        self.assertIn(b"result", response.data.lower())


if __name__ == "__main__":
    unittest.main()
