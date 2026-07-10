"""Motion-based anomaly detection using background subtraction (MOG2)."""

import cv2
import numpy as np


class MotionDetector:
    """Flags frames with significant motion relative to a learned background."""

    def __init__(self, min_area: int = 800, history: int = 500, var_threshold: int = 16):
        self.min_area = min_area
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True
        )

    def detect(self, frame: np.ndarray):
        """Return (motion_detected: bool, boxes: list[(x, y, w, h)])."""
        fg_mask = self.bg_subtractor.apply(frame)
        # Remove shadow pixels (value 127) and noise
        _, thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=2)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for c in contours:
            if cv2.contourArea(c) < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h))

        return (len(boxes) > 0), boxes
