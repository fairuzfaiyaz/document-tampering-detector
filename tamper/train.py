"""Train the detector. Defaults are chosen for a 4 GB GTX 1650.

    python -m tamper.train --data data --epochs 25

Full precision is the default because GTX 16-series cards are known to produce NaNs
in half precision. If you hit "CUDA out of memory", lower --batch to 2 with --accum 4.
"""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from .data import Crops, list_pairs, load_pair
from .metrics import Counter
from .model import TamperNet, loss_fn
from .predict import predict


def validate(model, root, limit=None):
    model.eval()
    c = Counter()
    for pair in list_pairs(root)[:limit]:
        img, mask = load_pair(*pair)
        c.add(predict(model, img), mask)
    d = c.dice()
    i = int(d.argmax())
    return float(d[i]), float(c.iou()[i]), float(c.thr[i])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/default"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation steps")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--focus", type=float, default=0.5, help="share of crops from edited pages that aim at an edit")
    ap.add_argument("--ema", type=float, default=0.995, help="weight averaging; 0 turns it off")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val-pages", type=int, default=None, help="use only the first N validation pages")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name() if device == "cuda" else "cpu (slow; no CUDA GPU found)")
    a.out.mkdir(parents=True, exist_ok=True)
    dl = DataLoader(Crops(a.data / "train", a.crop, a.focus), a.batch, shuffle=True, num_workers=a.workers,
                    pin_memory=device == "cuda", drop_last=True, persistent_workers=a.workers > 0)
    steps = len(dl) // a.accum
    if steps == 0:
        raise SystemExit("Too few training pages for this --batch and --accum.")
    model = TamperNet().to(device)
    # Averaging the weights over recent steps smooths the jumps in score between epochs.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema else None
    opt = torch.optim.AdamW(model.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.1)
    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for i, (x, y) in enumerate(dl):
            if i >= steps * a.accum:
                break
            loss = loss_fn(model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise SystemExit(f"Loss became {loss.item()} at epoch {ep}, step {i}. Try a lower --lr.")
            (loss / a.accum).backward()
            total += loss.item()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); sched.step()
                if ema:
                    ema.update_parameters(model)
        final = ema.module if ema else model
        dice, iou, thr = validate(final, a.data / "val", a.val_pages)
        log.append(dict(epoch=ep, loss=round(total / (steps * a.accum), 4), val_dice=round(dice, 4),
                        val_iou=round(iou, 4), threshold=round(thr, 3), seconds=round(time.time() - t0)))
        print(log[-1], flush=True)
        if dice > best:
            best = dice
            torch.save(dict(model=final.state_dict(), threshold=thr, epoch=ep, val_dice=dice), a.out / "best.pt")
        with open(a.out / "log.csv", "w", newline="") as f:
            w = csv.DictWriter(f, log[0].keys()); w.writeheader(); w.writerows(log)
    print(f"best validation Dice {best:.3f}, saved to {a.out / 'best.pt'}")


if __name__ == "__main__":
    main()
