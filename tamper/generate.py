"""Generate synthetic invoices, tamper with them, and save pixel masks.

Pipeline per page:  render -> first capture (scan noise + JPEG) -> edit -> re-save.
Untouched pages go through exactly the same re-save, so the model cannot win by
spotting the final compression step. All names and numbers are made up.

    python -m tamper.generate --out data --train 1500 --val 200 --test 200
"""
import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import fonts

W, H = 960, 1280
EDITS = ["retype", "copy_move", "splice", "erase"]
COMPANIES = ["Northwind Supply", "Acme Technologies", "Blue Harbor Ltd", "Orchid Traders", "Kestrel Print Co",
             "Delta Office Mart", "Maple & Finch", "Sunrise Electricals", "Granite Works", "Lotus Stationers"]
STREETS = ["Lake Road", "Mill Street", "Station Avenue", "Garden Lane", "Harbour View", "College Road"]
CITIES = ["Dhaka", "Leeds", "Pune", "Toronto", "Austin", "Lagos", "Penang", "Cork"]
ITEMS = ["Laptop i7", "Wireless mouse", "Office chair", "A4 paper box", "Toner cartridge", "USB-C hub", "Desk lamp",
         "Network switch", "Whiteboard", "Monitor 24in", "Label printer", "Webcam", "Filing cabinet", "HDMI cable"]
PEOPLE = ["R. Karim", "J. Ellis", "S. Mehta", "A. Osei", "L. Tan", "M. Novak", "P. Duarte", "T. Rahman"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def rand_date(rng, style):
    d, m, y = int(rng.integers(1, 29)), int(rng.integers(12)), int(rng.integers(2021, 2027))
    return [f"{d:02d} {MONTHS[m]} {y}", f"{d:02d}/{m + 1:02d}/{y}", f"{y}-{m + 1:02d}-{d:02d}"][style]


def money(v, cur):
    return f"{cur}{v:,.2f}"


class Page:
    """A drawn page plus the position and style of every field that can be edited."""

    def __init__(self, bg):
        self.img = Image.new("RGB", (W, H), bg)
        self.draw = ImageDraw.Draw(self.img)
        self.fields = []

    def text(self, xy, s, path, size, color, kind=None, right=False):
        f = fonts.load(path, size)
        x, y = xy
        if right:
            x -= int(self.draw.textlength(s, font=f))
        self.draw.text((x, y), s, font=f, fill=color)
        if kind:
            box = [int(v) for v in self.draw.textbbox((x, y), s, font=f)]
            self.fields.append(dict(kind=kind, text=s, box=box, xy=(x, y), font=path, size=size, color=color))


def draw_signature(draw, rng, x, y, w, h, color):
    n = int(rng.integers(12, 20))
    px = np.linspace(x, x + w, n) + rng.normal(0, w * 0.05, n)
    py = y + h / 2 + rng.uniform(-h / 2, h / 2, n)
    t = np.linspace(0, n - 1, n * 16)
    k = np.hanning(17)[1:-1] / np.hanning(17).sum()
    xs = np.convolve(np.pad(np.interp(t, range(n), px), 7, "edge"), k, "valid")
    ys = np.convolve(np.pad(np.interp(t, range(n), py), 7, "edge"), k, "valid")
    draw.line(list(zip(xs, ys)), fill=color, width=int(rng.integers(2, 4)), joint="curve")


def render_invoice(rng, held_out=False):
    bg = tuple(int(v) for v in rng.integers(247, 256, 3))
    p = Page(bg)
    _, reg, bold = pick(rng, fonts.families(held_out))
    ink = tuple(int(v) for v in rng.integers(0, 60, 3))
    accent = tuple(int(v) for v in rng.integers(20, 150, 3))
    cur = pick(rng, ["$", "£", "€", "Tk ", "Rs "])
    size = int(rng.integers(17, 23))
    lh = int(size * rng.uniform(1.5, 1.9))
    m = int(rng.integers(50, 90))
    date_style = int(rng.integers(3))
    y = int(rng.integers(45, 90))
    flip = rng.random() < 0.4  # company block left or right

    if rng.random() < 0.35:
        p.draw.rectangle([0, 0, W, y - 15], fill=accent)
    p.text((m, y), pick(rng, ["INVOICE", "Tax Invoice", "Invoice"]), bold, size * 2, accent)
    co_x, meta_x = (m, W - m) if not flip else (W // 2, m + 330)
    y0 = y + size * 3
    p.text((co_x, y0), pick(rng, COMPANIES), bold, size + 2, ink, "company")
    p.text((co_x, y0 + lh), f"{rng.integers(1, 200)} {pick(rng, STREETS)}, {pick(rng, CITIES)}", reg, size, ink)
    p.text((co_x, y0 + 2 * lh), f"Tel: {rng.integers(100, 999)} {rng.integers(1000, 9999)}", reg, size, ink)
    for i, (label, val, kind) in enumerate([
        ("Invoice No:", f"INV-{rng.integers(1000, 99999)}", "number"),
        ("Date:", rand_date(rng, date_style), "date"),
        ("Due:", rand_date(rng, date_style), "date"),
    ]):
        p.text((meta_x, y0 + i * lh), val, reg, size, ink, kind, right=True)
        p.text((meta_x - 170, y0 + i * lh), label, bold, size, ink, right=True)
    y = y0 + 4 * lh
    p.text((m, y), "Bill to:", bold, size, ink)
    p.text((m + 100, y), f"{pick(rng, PEOPLE)}, {pick(rng, CITIES)}", reg, size, ink, "name")
    y += 2 * lh

    cols = [m + 8, int(W * 0.52), int(W * 0.72), W - m - 8]
    row_h = lh + int(rng.integers(4, 14))
    p.draw.rectangle([m, y, W - m, y + row_h], fill=accent if rng.random() < 0.5 else (228, 230, 234))
    head_ink = (255, 255, 255) if p.img.getpixel((m + 2, y + 2)) == accent else ink
    for c, s in zip(cols, ["Description", "Qty", "Unit price", "Amount"]):
        p.text((c, y + 6), s, bold, size, head_ink, right=c != cols[0])
    y += row_h
    total = 0.0
    rows, lines = int(rng.integers(2, 9)), rng.random() < 0.6
    for _ in range(rows):
        q, u = int(rng.integers(1, 20)), round(float(rng.uniform(5, 900)), 2)
        total += q * u
        p.text((cols[0], y + 6), pick(rng, ITEMS), reg, size, ink, "item")
        p.text((cols[1], y + 6), str(q), reg, size, ink, "qty", right=True)
        p.text((cols[2], y + 6), money(u, cur), reg, size, ink, "amount", right=True)
        p.text((cols[3], y + 6), money(q * u, cur), reg, size, ink, "amount", right=True)
        y += row_h
        if lines:
            p.draw.line([m, y, W - m, y], fill=(190, 190, 195))
    y += lh // 2
    tax = total * pick(rng, [0.05, 0.1, 0.15])
    for label, v, f in [("Subtotal", total, reg), ("Tax", tax, reg), ("Total", total + tax, bold)]:
        p.text((cols[2], y), label, bold, size, ink, right=True)
        p.text((cols[3], y), money(v, cur), f, size, ink, "total" if label == "Total" else "amount", right=True)
        y += lh
    y = min(y + 2 * lh, H - 150)
    sx = pick(rng, [m, W - m - 230])
    sig_ink = tuple(int(v) for v in (rng.integers(0, 50), rng.integers(0, 60), rng.integers(80, 170)))
    draw_signature(p.draw, rng, sx + 10, y, 200, 55, sig_ink)
    p.fields.append(dict(kind="signature", text="", box=[sx, y - 5, sx + 225, y + 62]))
    p.draw.line([sx, y + 68, sx + 230, y + 68], fill=ink)
    p.text((sx, y + 74), "Authorised signature", reg, size - 3, ink)
    return p


def jpeg(arr, q):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=int(q))
    return np.array(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


def capture(arr, rng, scan):
    """Simulate how the page was first captured: a clean export or a noisy scan."""
    if scan:
        x = arr.astype(np.float32)
        x = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(0.35, 0.9)))
        gx, gy = np.meshgrid(np.linspace(-1, 1, W), np.linspace(-1, 1, H))
        a, b = rng.uniform(-8, 8, 2)
        x += (a * gx + b * gy)[..., None] - rng.uniform(0, 10)
        sigma = rng.uniform(1.5, 6)
        grain = rng.normal(0, sigma, (H, W, 1)) + rng.normal(0, sigma * 0.4, (H, W, 3))
        arr = np.clip(x + grain, 0, 255).astype(np.uint8)
    return jpeg(arr, rng.integers(65, 96))


def pad(box, n):
    return [max(0, box[0] - n), max(0, box[1] - n), min(W, box[2] + n), min(H, box[3] + n)]


def paper_fill(arr, box, rng, match_noise):
    """Cover a box with the local paper colour, the way an editor would."""
    x0, y0, x1, y1 = box
    ring = arr[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4].reshape(-1, 3).astype(np.float32)
    lum = ring.sum(1)
    bg = ring[lum >= np.percentile(lum, 60)]
    out = np.tile(np.median(bg, 0), (y1 - y0, x1 - x0, 1))
    if match_noise:
        out += rng.normal(0, max(bg.std(), 0.1), out.shape)
    arr[y0:y1, x0:x1] = np.clip(out, 0, 255)


def new_value(f, rng):
    """Change some digits while keeping the format; replace names outright."""
    if f["kind"] in ("name", "company", "item"):
        return pick(rng, {"name": PEOPLE, "company": COMPANIES, "item": ITEMS}[f["kind"]])
    if f["kind"] == "date":
        for style, sep in enumerate([" ", "/", "-"]):
            if sep in f["text"]:
                return rand_date(rng, style)
    s = list(f["text"])
    digits = [i for i, c in enumerate(s) if c.isdigit()]
    for i in rng.choice(digits, size=int(rng.integers(1, len(digits) + 1)), replace=False):
        s[i] = pick(rng, [d for d in "123456789" if d != s[i]])
    return "".join(s)


def edit_retype(arr, f, rng, donor, held_out):
    if f["kind"] == "signature":
        box = f["box"]
        paper_fill(arr, box, rng, rng.random() < 0.5)
        img = Image.fromarray(arr)
        ink = tuple(int(v) for v in (rng.integers(0, 50), rng.integers(0, 60), rng.integers(80, 170)))
        draw_signature(ImageDraw.Draw(img), rng, box[0] + 10, box[1] + 5, 200, 55, ink)
        arr[:] = np.array(img)
        return box
    path = f["font"]
    if rng.random() < 0.4:  # the forger does not have the right font
        path = pick(rng, fonts.families(held_out))[1]
    font = fonts.load(path, f["size"] + int(rng.integers(-1, 2)))
    text = new_value(f, rng)
    x, y = f["xy"][0] + int(rng.integers(-2, 3)), f["xy"][1] + int(rng.integers(-2, 3))
    tb = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((x, y), text, font=font)
    b = f["box"]
    box = [int(v) for v in pad([min(b[0], tb[0]), min(b[1], tb[1]), max(b[2], tb[2]), max(b[3], tb[3])], 3)]
    paper_fill(arr, box, rng, rng.random() < 0.5)
    img = Image.fromarray(arr)
    color = tuple(int(np.clip(c + rng.integers(-15, 40), 0, 255)) for c in f["color"])
    ImageDraw.Draw(img).text((x, y), text, font=font, fill=color)
    new = np.array(img)
    if rng.random() < 0.5:  # soften the edit so it blends in
        x0, y0, x1, y1 = box
        new[y0:y1, x0:x1] = cv2.GaussianBlur(new[y0:y1, x0:x1], (0, 0), float(rng.uniform(0.3, 0.8)))
    arr[:] = new
    return box


def _paste(arr, patch, dst):
    """Paste a patch over a field, covering whatever the patch does not reach."""
    x0, y0 = dst[0], dst[1]
    patch = patch[:H - y0, :W - x0]
    h, w = patch.shape[:2]
    arr[y0:y0 + h, x0:x0 + w] = patch
    return [x0, y0, x0 + w, y0 + h]


def edit_copy_move(arr, f, rng, fields, held_out):
    """Paste another field from the same page over this one."""
    # Only swap like for like, so an item name never lands in the total.
    group = lambda g: "amount" if g["kind"] == "total" else g["kind"]
    same = [g for g in fields if g is not f and g["text"] and g["text"] != f["text"] and group(g) == group(f)]
    if not same:
        return None
    b = pad(f["box"], 2)
    # A source of similar width looks the most natural.
    same.sort(key=lambda g: abs((g["box"][2] - g["box"][0]) - (b[2] - b[0])))
    s = pad(pick(rng, same[:4])["box"], 2)
    patch = arr[s[1]:s[3], s[0]:s[2]].copy()
    paper_fill(arr, b, rng, True)
    d = _paste(arr, patch, b)
    return [b[0], b[1], max(b[2], d[2]), max(b[3], d[3])]


def edit_splice(arr, f, rng, donor, held_out):
    """Paste a field of the same kind from a different document."""
    page, darr = donor
    same = [g for g in page.fields if g["kind"] == f["kind"]]
    if not same:
        return None
    b, s = pad(f["box"], 2), pad(pick(rng, same)["box"], 2)
    patch = darr[s[1]:s[3], s[0]:s[2]].copy()
    paper_fill(arr, b, rng, True)
    d = _paste(arr, patch, b)
    return [b[0], b[1], max(b[2], d[2]), max(b[3], d[3])]


def edit_erase(arr, f, rng, donor, held_out):
    box = pad(f["box"], 3)
    paper_fill(arr, box, rng, rng.random() < 0.6)
    return box


def make_sample(rng, tamper, held_out=False):
    """Return (rgb array, mask array, list of edits)."""
    scan = rng.random() < 0.7
    page = render_invoice(rng, held_out)
    arr = capture(np.array(page.img), rng, scan)
    mask, log = np.zeros((H, W), np.uint8), []
    if tamper:
        donor_page = render_invoice(rng, held_out)
        donor = (donor_page, capture(np.array(donor_page.img), rng, rng.random() < 0.7))
        want, order = int(rng.integers(1, 4)), rng.permutation(len(page.fields))
        for i in order:
            if len(log) == want:
                break
            f = page.fields[i]
            b = pad(f["box"], 12)
            if mask[b[1]:b[3], b[0]:b[2]].any():
                continue
            kind = EDITS[int(rng.choice(4, p=[0.45, 0.2, 0.25, 0.1]))]
            fn = {"retype": edit_retype, "copy_move": edit_copy_move, "splice": edit_splice, "erase": edit_erase}[kind]
            box = fn(arr, f, rng, page.fields if kind == "copy_move" else donor, held_out)
            if box is None:
                continue
            mask[box[1]:box[3], box[0]:box[2]] = EDITS.index(kind) + 1
            log.append(dict(edit=kind, field=f["kind"], box=box))
    # Shared re-save step: the same distribution for tampered and untouched pages.
    if rng.random() < 0.5:
        angle, scale = float(rng.uniform(-1, 1)), float(rng.uniform(0.9, 1.05))
        M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
        border = tuple(int(v) for v in np.median(arr.reshape(-1, 3), 0))
        arr = cv2.warpAffine(arr, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=border)
        mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_NEAREST)
    return arr, mask, log


def _write(i, out, split, seed):
    # A separate stream per split and index, so no page is shared between splits.
    rng = np.random.default_rng([seed, ["train", "val", "test", "test_shift"].index(split), i])
    shift = split == "test_shift"
    tamper = i % 4 != 0  # a quarter of the pages are untouched
    arr, mask, log = make_sample(rng, tamper, held_out=shift)
    q = int(rng.integers(50, 75) if shift else rng.integers(70, 96))
    name = f"{i:05d}"
    Image.fromarray(arr).save(out / split / "images" / f"{name}.jpg", quality=q)
    Image.fromarray(mask).save(out / split / "masks" / f"{name}.png")
    return dict(name=name, edits=log, quality=q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--train", type=int, default=1500)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--test", type=int, default=200, help="pages in each of test and test_shift")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for split, n in [("train", a.train), ("val", a.val), ("test", a.test), ("test_shift", a.test)]:
        for d in ("images", "masks"):
            (a.out / split / d).mkdir(parents=True, exist_ok=True)
            for old in (a.out / split / d).glob("[0-9]*.*"):
                old.unlink()
        with ProcessPoolExecutor(a.workers) as ex:
            meta = list(ex.map(partial(_write, out=a.out, split=split, seed=a.seed), range(n), chunksize=8))
        (a.out / split / "meta.json").write_text(json.dumps(meta))
        print(f"{split}: {n} pages")


if __name__ == "__main__":
    main()
