"""Dataset: random 512px crops for training. Masks: 0 = untouched, above 0 = tampered."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def list_pairs(root):
    root = Path(root)
    images = sorted(p for p in (root / "images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pairs = [(p, root / "masks" / f"{p.stem}.png") for p in images]
    missing = [m.name for _, m in pairs if not m.exists()]
    if not pairs or missing:
        raise FileNotFoundError(f"{root}: found {len(pairs)} images, {len(missing)} without a mask {missing[:3]}")
    return pairs


def load_pair(img_path, mask_path):
    return np.array(Image.open(img_path).convert("RGB")), np.array(Image.open(mask_path).convert("L"))


def to_tensor(rgb):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255


class Crops(Dataset):
    def __init__(self, root, size=512, focus=0.7):
        self.pairs, self.size, self.focus = list_pairs(root), size, focus

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        img, mask = load_pair(*self.pairs[i])
        s = self.size
        h, w = mask.shape
        if h < s or w < s:
            ph, pw = max(0, s - h), max(0, s - w)
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)), "edge")
            mask = np.pad(mask, ((0, ph), (0, pw)))
            h, w = mask.shape
        r = lambda n: int(torch.randint(0, n + 1, ()))  # torch RNG is seeded per worker
        y, x = r(h - s), r(w - s)
        ys, xs = np.nonzero(mask)
        if len(ys) and float(torch.rand(())) < self.focus:  # centre roughly on an edit
            k = r(len(ys) - 1)
            y = int(np.clip(ys[k] - r(s), 0, h - s))
            x = int(np.clip(xs[k] - r(s), 0, w - s))
        crop = to_tensor(img[y:y + s, x:x + s])
        crop = (crop * (0.85 + 0.3 * torch.rand(())) + 0.1 * (torch.rand(()) - 0.5)).clamp(0, 1)
        return crop, torch.from_numpy(mask[y:y + s, x:x + s] > 0).float()[None]
