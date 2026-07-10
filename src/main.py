"""
Surveillance Detection using CCTV Cameras
------------------------------------------
Entry point: runs person/object detection + motion anomaly detection
on a webcam, video file, or RTSP CCTV stream.

Usage:
    python src/main.py --source 0
    python src/main.py --source data/sample_videos/sample.mp4
    python src/main.py --source "rtsp://user:pass@ip:554/stream1" --model yolo
"""

import argparse
import os
import sys

import cv2

sys.path.append(os.path.dirname(__file__))

from detector import build_detector          # noqa: E402
from motion_detector import MotionDetector    # noqa: E402
from alert import AlertManager                # noqa: E402
from utils import load_config, FPSCounter     # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Surveillance Detection using CCTV Cameras")
    parser.add_argument("--source", type=str, default="0",
                         help="Video source: webcam index (0), file path, or RTSP URL")
    parser.add_argument("--config", type=str, default="config.yaml",
                         help="Path to config.yaml")
    parser.add_argument("--model", type=str, choices=["hog", "yolo"], default=None,
                         help="Override the detection model set in config.yaml")
    parser.add_argument("--no-display", action="store_true",
                         help="Run headless (no GUI window) — useful on servers")
    return parser.parse_args()


def resolve_source(source: str):
    """Allow numeric strings to be treated as webcam indices."""
    if source.isdigit():
        return int(source)
    return source


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.model:
        config["model"] = args.model

    detector = build_detector(config)

    motion_cfg = config.get("motion", {})
    motion_detector = MotionDetector(
        min_area=motion_cfg.get("min_area", 800),
        history=motion_cfg.get("history", 500),
        var_threshold=motion_cfg.get("var_threshold", 16),
    ) if motion_cfg.get("enabled", True) else None

    alert_cfg = config.get("alerting", {})
    alert_manager = AlertManager(
        log_csv=alert_cfg.get("log_csv", "data/logs/events.csv"),
        snapshot_dir=alert_cfg.get("snapshot_dir", "data/logs/snapshots"),
        save_snapshots=alert_cfg.get("save_snapshots", True),
        cooldown_seconds=alert_cfg.get("cooldown_seconds", 5),
    )

    source = resolve_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        sys.exit(1)

    fps_counter = FPSCounter()
    window_name = config.get("display", {}).get("window_name", "Surveillance Detection")
    show_fps = config.get("display", {}).get("show_fps", True)

    print("[INFO] Starting surveillance pipeline. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended or frame could not be read.")
            break

        # --- Person / object detection ---
        detections = detector.detect(frame)
        for (x, y, w, h, conf, label) in detections:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x, max(y - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            alert_manager.raise_alert(frame, event_type=label, confidence=conf,
                                       bbox=(x, y, w, h))

        # --- Motion / anomaly detection ---
        if motion_detector is not None:
            motion_found, boxes = motion_detector.detect(frame)
            for (x, y, w, h) in boxes:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 165, 255), 1)
            if motion_found:
                alert_manager.raise_alert(frame, event_type="motion", confidence=1.0,
                                           bbox=boxes[0] if boxes else None)

        # --- FPS overlay ---
        if show_fps:
            fps = fps_counter.tick()
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if not args.no_display:
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Pipeline stopped.")


if __name__ == "__main__":
    main()
