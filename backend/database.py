"""Persistence layer for SafeVision AI.

Stores one row per completed image analysis so the dashboard and reports
pages can summarize activity over time. Uses SQLite through Flask-SQLAlchemy
so the project runs with zero external setup.
"""
from datetime import datetime, timezone
from pathlib import Path

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

DB_DIR = Path(__file__).resolve().parent.parent / "instance"


class Detection(db.Model):
    """One row per analyzed image."""

    __tablename__ = "detections"

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    # "Compliant" or "Violation"
    helmet = db.Column(db.String(32), nullable=False, default="Compliant")

    # Comma-separated accident-related labels, or "No incident"
    accident = db.Column(db.String(256), nullable=False, default="No incident")

    # "Normal" or "Alert"
    drowsiness = db.Column(db.String(32), nullable=False, default="Normal")

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "helmet": self.helmet,
            "accident": self.accident,
            "drowsiness": self.drowsiness,
        }


def init_db(app):
    """Wire SQLAlchemy to the Flask app and create tables if needed."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    app.config.setdefault(
        "SQLALCHEMY_DATABASE_URI", f"sqlite:///{DB_DIR / 'safevision.db'}"
    )
    app.config.setdefault("SQLALCHEMY_TRACK_MODIFICATIONS", False)

    db.init_app(app)

    with app.app_context():
        db.create_all()


def insert_detection(helmet="Compliant", accident="No incident", drowsiness="Normal"):
    """Record one completed detection run."""
    record = Detection(helmet=helmet, accident=accident, drowsiness=drowsiness)
    db.session.add(record)
    db.session.commit()
    return record


def get_dashboard_statistics():
    """Aggregate detection history into numbers the dashboard can render."""
    total = Detection.query.count()
    violations = Detection.query.filter(Detection.helmet == "Violation").count()
    accidents = Detection.query.filter(Detection.accident != "No incident").count()
    drowsy_alerts = Detection.query.filter(Detection.drowsiness == "Alert").count()

    recent = (
        Detection.query.order_by(Detection.timestamp.desc()).limit(10).all()
    )

    return {
        "total_detections": total,
        "helmet_violations": violations,
        "helmet_compliant": total - violations,
        "accidents_detected": accidents,
        "drowsiness_alerts": drowsy_alerts,
        "recent": [row.to_dict() for row in recent],
    }
