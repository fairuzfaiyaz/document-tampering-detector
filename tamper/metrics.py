"""Scores shared by the model and the baselines."""
import cv2
import numpy as np

GRID = np.array([*np.round(np.arange(0.05, 1.0, 0.05), 2), 0.97, 0.98, 0.99, 0.995])
MIN_AREA = 60  # smaller blobs are ignored when deciding whether a page is suspicious


def regions(prob, thr, min_area=MIN_AREA):
    """Suspicious boxes as (x0, y0, x1, y1, mean score), strongest first."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((prob >= thr).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= min_area:
            m = lab[y:y + h, x:x + w] == i
            out.append((int(x), int(y), int(x + w), int(y + h), float(prob[y:y + h, x:x + w][m].mean())))
    return sorted(out, key=lambda r: -r[4])


class Counter:
    """Accumulates pixel counts at every threshold, so tuning needs one pass."""

    def __init__(self, thresholds=GRID):
        self.thr = np.atleast_1d(thresholds)
        self.tp = np.zeros(len(self.thr)); self.fp = self.tp.copy(); self.fn = self.tp.copy()

    def add(self, prob, mask):
        gt = mask > 0
        for i, t in enumerate(self.thr):
            pr = prob >= t
            tp = np.count_nonzero(pr & gt)
            self.tp[i] += tp
            self.fp[i] += np.count_nonzero(pr) - tp
            self.fn[i] += np.count_nonzero(gt) - tp

    def dice(self):
        return 2 * self.tp / np.maximum(2 * self.tp + self.fp + self.fn, 1)

    def iou(self):
        return self.tp / np.maximum(self.tp + self.fp + self.fn, 1)
