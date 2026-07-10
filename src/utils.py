"""Helper utilities: config loading, drawing, and misc functions."""

import os
import time
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def ensure_dirs(*paths: str) -> None:
    """Create directories if they don't already exist."""
    for p in paths:
        os.makedirs(p, exist_ok=True)


class FPSCounter:
    """Simple rolling FPS counter."""

    def __init__(self, smoothing: float = 0.9):
        self._last = time.time()
        self._fps = 0.0
        self._smoothing = smoothing

    def tick(self) -> float:
        now = time.time()
        instant_fps = 1.0 / max(now - self._last, 1e-6)
        self._fps = (self._smoothing * self._fps) + ((1 - self._smoothing) * instant_fps)
        self._last = now
        return self._fps
