"""Event logging and snapshot alerting."""

import csv
import os
import time

import cv2


class AlertManager:
    """Writes detection events to a CSV log and optionally saves snapshots."""

    def __init__(self, log_csv: str, snapshot_dir: str, save_snapshots: bool = True,
                 cooldown_seconds: int = 5):
        self.log_csv = log_csv
        self.snapshot_dir = snapshot_dir
        self.save_snapshots = save_snapshots
        self.cooldown_seconds = cooldown_seconds
        self._last_alert_time = 0.0

        os.makedirs(os.path.dirname(log_csv), exist_ok=True)
        if self.save_snapshots:
            os.makedirs(snapshot_dir, exist_ok=True)

        if not os.path.exists(self.log_csv):
            with open(self.log_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "event_type", "confidence", "bbox", "snapshot_path"])

    def raise_alert(self, frame, event_type: str, confidence: float, bbox) -> bool:
        """Log an event if outside the cooldown window. Returns True if logged."""
        now = time.time()
        if now - self._last_alert_time < self.cooldown_seconds:
            return False
        self._last_alert_time = now

        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        snapshot_path = ""

        if self.save_snapshots:
            filename = f"{event_type}_{int(now)}.jpg"
            snapshot_path = os.path.join(self.snapshot_dir, filename)
            cv2.imwrite(snapshot_path, frame)

        with open(self.log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, event_type, round(confidence, 3), bbox, snapshot_path])

        return True
