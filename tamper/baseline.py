"""Classic non-AI baselines: Error Level Analysis (ELA) and local noise.

Each returns a score map, higher = more suspicious. Thresholds are tuned on the
validation split exactly like the model's threshold.
"""
import io

import cv2
import numpy as np
from PIL import Image


def _relative(score):
    """Compare each spot with the page's own typical value."""
    med = np.median(score)
    return np.abs(score - med) / (np.median(np.abs(score - med)) + 1e-3)


def ela(rgb, quality=90):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, "JPEG", quality=quality)
    again = np.array(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    diff = np.abs(rgb.astype(np.float32) - again).mean(2)
    return _squash(_relative(cv2.blur(diff, (25, 25))))


def noise(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    res = np.abs(g - cv2.medianBlur(g, 3))
    return _squash(_relative(cv2.blur(res, (25, 25))))


def _squash(z):
    return (z / (z + 5)).astype(np.float32)


BASELINES = {"ELA": ela, "Noise": noise}
