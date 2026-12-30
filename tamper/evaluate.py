"""Compare the model with the non-AI baselines and save example pictures.

    python -m tamper.evaluate --model runs/default/best.pt --data data

To score your own labelled documents, make a folder with images/ and masks/
(white = tampered, same file name, .png) and pass it with --extra.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .baseline import BASELINES
from .data import list_pairs, load_pair
from .duplicates import duplicate_mask
from .generate import EDITS
from .metrics import Counter, regions
from .predict import load_model, predict


FULL = "TamperNet + copy check"


def tune(fn, root):
    c = Counter()
    for p in list_pairs(root):
        img, mask = load_pair(*p)
        c.add(fn(img), mask)
    return float(c.thr[int(c.dice().argmax())])


def overlay(img, prob, mask, thr):
    """Page with heat map, true edits outlined in green and detections in red."""
    heat = cv2.cvtColor(cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    a = np.clip(prob, 0, 1)[..., None] * 0.55
    out = (img * (1 - a) + heat * a).astype(np.uint8)
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, (0, 160, 70), 2)
    for x0, y0, x1, y1, _ in regions(prob, thr):
        cv2.rectangle(out, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (220, 30, 30), 2)
    return out


def score(fn, root, thr, by_edit=False):
    c, flagged_bad, flagged_ok, n_bad, n_ok = Counter(thr), 0, 0, 0, 0
    hit, seen, per_page = np.zeros(5), np.zeros(5), []
    for pair in list_pairs(root):
        img, mask = load_pair(*pair)
        prob = fn(img)
        c.add(prob, mask)
        flag = bool(regions(prob, thr))
        if mask.any():
            n_bad += 1; flagged_bad += flag
            one = Counter(thr); one.add(prob, mask)
            per_page.append((float(one.dice()[0]), pair))
            if by_edit:
                for k in range(1, 5):
                    m = mask == k
                    seen[k] += m.sum(); hit[k] += (prob[m] >= thr).sum()
        else:
            n_ok += 1; flagged_ok += flag
    r = dict(dice=float(c.dice()[0]), iou=float(c.iou()[0]), threshold=thr,
             tampered_pages_flagged=[flagged_bad, n_bad], clean_pages_flagged=[flagged_ok, n_ok])
    if by_edit:
        r["pixel_recall_by_edit"] = {EDITS[k - 1]: float(hit[k] / seen[k]) for k in range(1, 5) if seen[k]}
    return r, sorted(per_page, key=lambda t: t[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("runs/default/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more folders with images/ and masks/")
    ap.add_argument("--out", type=Path, default=None, help="default: a report folder next to the model")
    a = ap.parse_args()
    a.out = a.out or a.model.parent / "report"
    a.out.mkdir(parents=True, exist_ok=True)
    model, _ = load_model(a.model)
    methods = {**BASELINES, "TamperNet": lambda img: predict(model, img),
               FULL: lambda img: np.maximum(predict(model, img), duplicate_mask(img))}
    # Every method gets its threshold from the validation split, never from a test split.
    thr = {k: tune(fn, a.data / "val") for k, fn in methods.items()}
    results = {}
    lines = ["| Test set | Method | Dice | IoU | Tampered pages flagged | Clean pages wrongly flagged |",
             "|---|---|---|---|---|---|"]
    for root in [a.data / "test", a.data / "test_shift", *a.extra]:
        for name, fn in methods.items():
            synthetic = root.parent == a.data
            r, pages = score(fn, root, thr[name], by_edit=synthetic and name in ("TamperNet", FULL))
            results[f"{root.name}/{name}"] = r
            b, o = r["tampered_pages_flagged"], r["clean_pages_flagged"]
            lines.append(f"| {root.name} | {name} | {r['dice']:.3f} | {r['iou']:.3f} | {b[0]}/{b[1]} | {o[0]}/{o[1]} |")
            print(lines[-1], flush=True)
            if name == FULL and pages:
                # Worst, median and best page, so the failures are shown too.
                for tag, (d, pair) in [("worst", pages[0]), ("median", pages[len(pages) // 2]), ("best", pages[-1])]:
                    img, mask = load_pair(*pair)
                    pic = overlay(img, fn(img), mask, thr[name])
                    cv2.imwrite(str(a.out / f"{root.name}_{tag}.jpg"), cv2.cvtColor(pic, cv2.COLOR_RGB2BGR))
    (a.out / "results.json").write_text(json.dumps(results, indent=2))
    (a.out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
