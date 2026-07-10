"""Basic sanity tests for the surveillance detection modules.

Run with: pytest tests/
"""

import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from motion_detector import MotionDetector  # noqa: E402
from detector import HOGDetector            # noqa: E402


def test_motion_detector_no_motion_on_identical_frames():
    md = MotionDetector(min_area=500)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    # Feed the same blank frame multiple times to build up the background model
    for _ in range(5):
        motion_found, boxes = md.detect(frame)

    assert motion_found is False
    assert boxes == []


def test_hog_detector_returns_list():
    detector = HOGDetector(confidence_threshold=0.5)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert isinstance(detections, list)


def test_motion_detector_flags_large_change():
    md = MotionDetector(min_area=500)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)

    # Warm up background model
    for _ in range(10):
        md.detect(blank)

    # Introduce a large bright block simulating movement
    changed = blank.copy()
    changed[50:200, 50:200] = 255
    motion_found, boxes = md.detect(changed)

    assert motion_found is True
    assert len(boxes) > 0
