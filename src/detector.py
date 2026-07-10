"""Detection backends for the surveillance system.

Two interchangeable backends are provided:

1. HOGDetector   - uses OpenCV's built-in HOG + Linear SVM person detector.
                   Works out of the box, no model download required.
2. YOLODetector  - uses Ultralytics YOLOv8 for higher-accuracy multi-class
                   object detection. Requires `pip install ultralytics`.
"""

import cv2
import numpy as np


class HOGDetector:
    """Lightweight person detector using OpenCV's HOG descriptor."""

    def __init__(self, confidence_threshold: float = 0.5):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.confidence_threshold = confidence_threshold

    def detect(self, frame: np.ndarray):
        """Return a list of (x, y, w, h, confidence, label) detections."""
        # Resize down for speed, HOG is fairly slow on large frames
        resized = cv2.resize(frame, (min(640, frame.shape[1]), min(480, frame.shape[0])))
        scale_x = frame.shape[1] / resized.shape[1]
        scale_y = frame.shape[0] / resized.shape[0]

        rects, weights = self.hog.detectMultiScale(
            resized, winStride=(8, 8), padding=(8, 8), scale=1.05
        )

        detections = []
        for (x, y, w, h), weight in zip(rects, weights):
            confidence = float(weight[0]) if hasattr(weight, "__len__") else float(weight)
            # HOG weight isn't a true 0-1 probability; normalize roughly
            confidence = min(max(confidence / 2.0, 0.0), 1.0)
            if confidence < self.confidence_threshold:
                continue
            detections.append((
                int(x * scale_x), int(y * scale_y),
                int(w * scale_x), int(h * scale_y),
                confidence, "person",
            ))
        return detections


class YOLODetector:
    """YOLOv8-based detector (optional, requires ultralytics)."""

    def __init__(self, weights: str = "yolov8n.pt", confidence_threshold: float = 0.5,
                 person_only: bool = True):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                "ultralytics is not installed. Run `pip install ultralytics` "
                "to use the YOLO detection backend."
            ) from e

        self.model = YOLO(weights)
        self.confidence_threshold = confidence_threshold
        self.person_only = person_only

    def detect(self, frame: np.ndarray):
        results = self.model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < self.confidence_threshold:
                continue
            cls_id = int(box.cls[0])
            label = self.model.names.get(cls_id, str(cls_id))
            if self.person_only and label != "person":
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1), conf, label))
        return detections


def build_detector(config: dict):
    """Factory that returns the configured detector backend."""
    model_type = config.get("model", "hog")
    conf_threshold = config.get("detection", {}).get("confidence_threshold", 0.5)

    if model_type == "yolo":
        return YOLODetector(
            weights=config.get("yolo_weights", "yolov8n.pt"),
            confidence_threshold=conf_threshold,
            person_only=config.get("detection", {}).get("person_only", True),
        )
    return HOGDetector(confidence_threshold=conf_threshold)
