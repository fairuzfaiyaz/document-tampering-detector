"""Find text that was copied from elsewhere on the same page.

A pasted copy brings its paper grain along. Two places on a real scan can show the
same word, but never the same random grain, so matching grain gives the copy away.
Ink and lines are ignored; otherwise every repeated word would look like a copy.

It cannot tell the copy from its source, so it marks both. It also needs grain: a
clean digital export has none to compare.
"""
import cv2
import numpy as np

MIN_CORR = 0.35   # lowest grain correlation that counts as a copy
MIN_SCORE = 9.0   # correlation x sqrt(pixels compared): guards against small lucky matches
MIN_GRAIN = 0.5   # below this the page is too clean to compare
MIN_PIXELS = 150  # paper pixels needed inside a text box


def _grain(rgb):
    """Return (normalised paper texture, paper mask, ink mask, grain strength)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = gray.astype(np.float32)
    diff = np.abs(g - cv2.medianBlur(gray, 31))
    ink = (diff > 28).astype(np.uint8)
    near = cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0

    def flatten(keep):
        k = keep.astype(np.float32)
        return np.where(keep, g - cv2.blur(g * k, (9, 9)) / np.maximum(cv2.blur(k, (9, 9)), 1e-3), 0)

    r = flatten(~near)
    sigma = 1.4826 * float(np.median(np.abs(r[~near]))) if (~near).any() else 0.0
    # Faint lines and page edges are structure, not grain. Drop them and flatten again.
    odd = (np.abs(cv2.blur(r, (3, 3))) > max(3 * sigma, 2)).astype(np.uint8)
    keep = ~near & (cv2.dilate(odd, np.ones((5, 5), np.uint8)) == 0)
    r = flatten(keep)
    return np.clip(r / max(sigma, 1e-3), -3, 3).astype(np.float32), keep.astype(np.float32), ink, sigma


def _text_boxes(ink):
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 15), np.uint8))
    _, _, st, _ = cv2.connectedComponentsWithStats(joined)
    return [(x, y, x + w, y + h) for x, y, w, h, _ in st[1:] if 14 <= w <= 330 and 8 <= h <= 80]


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def find_duplicates(rgb, min_corr=MIN_CORR, min_score=MIN_SCORE):
    """List of (box, matching box, correlation, score), strongest first."""
    grain, keep, ink, sigma = _grain(rgb)
    if sigma < MIN_GRAIN:
        return []
    H, W = ink.shape
    power, out = grain * grain, []
    match = lambda a, b: cv2.matchTemplate(a, b, cv2.TM_CCORR)
    for x0, y0, x1, y1 in _text_boxes(ink):
        x0, y0, x1, y1 = max(0, x0 - 1), max(0, y0 - 1), min(W, x1 + 1), min(H, y1 + 1)
        t, m = grain[y0:y1, x0:x1], keep[y0:y1, x0:x1]
        n_paper = m.sum()
        if n_paper < MIN_PIXELS:
            continue
        # Correlation over the pixels that are paper in both places.
        n = match(keep, m)
        r = match(grain, t) / np.sqrt(np.maximum(match(power, m) * match(keep, t * t), 1))
        score = r * np.sqrt(np.maximum(n, 0))
        h, w = t.shape
        score[(n < 0.5 * n_paper) | (r < min_corr)] = 0
        score[max(0, y0 - h):y0 + h, max(0, x0 - w):x0 + w] = 0  # skip the match with itself
        _, best, _, (bx, by) = cv2.minMaxLoc(score)
        if best >= min_score:
            out.append(((x0, y0, x1, y1), (bx, by, bx + w, by + h), float(r[by, bx]), float(best)))
    # Copy and source find each other; report each pair once.
    pairs = []
    for d in sorted(out, key=lambda d: -d[3]):
        if not any(_overlap(d[0], p[1]) and _overlap(d[1], p[0]) for p in pairs):
            pairs.append(d)
    return pairs


def duplicate_mask(rgb, **kw):
    m = np.zeros(rgb.shape[:2], np.float32)
    for a, b, _, _ in find_duplicates(rgb, **kw):
        for x0, y0, x1, y1 in (a, b):
            m[y0:y1, x0:x1] = 1
    return m
