"""Find usable fonts on Windows or Linux and split them into seen/held-out families.

Held-out families are never used for training, so the `test_shift` split measures
how the detector copes with typefaces it has not seen.
"""
import os
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

# (family, regular file names, bold file names); the first file found is used.
SEEN = [
    ("arial", ["arial.ttf", "LiberationSans-Regular.ttf"], ["arialbd.ttf", "LiberationSans-Bold.ttf"]),
    ("times", ["times.ttf", "LiberationSerif-Regular.ttf"], ["timesbd.ttf", "LiberationSerif-Bold.ttf"]),
    ("calibri", ["calibri.ttf", "Carlito-Regular.ttf"], ["calibrib.ttf", "Carlito-Bold.ttf"]),
    ("tahoma", ["tahoma.ttf", "DejaVuSans.ttf"], ["tahomabd.ttf", "DejaVuSans-Bold.ttf"]),
    ("courier", ["cour.ttf", "LiberationMono-Regular.ttf"], ["courbd.ttf", "LiberationMono-Bold.ttf"]),
]
HELD_OUT = [
    ("cambria", ["georgia.ttf", "Caladea-Regular.ttf"], ["georgiab.ttf", "Caladea-Bold.ttf"]),
    ("segoe", ["segoeui.ttf", "Inter-Regular.otf"], ["segoeuib.ttf", "Inter-Bold.otf"]),
]


def _font_dirs():
    dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
            Path("/usr/share/fonts"), Path("/usr/local/share/fonts"),
            Path("/Library/Fonts"), Path("/System/Library/Fonts"), Path.home() / ".fonts"]
    return [d for d in dirs if d.is_dir()]


@lru_cache(maxsize=1)
def _index():
    found = {}
    for d in _font_dirs():
        for root, _, files in os.walk(d):
            for f in files:
                found.setdefault(f.lower(), os.path.join(root, f))
    return found


def _resolve(names):
    return next((_index()[n.lower()] for n in names if n.lower() in _index()), None)


@lru_cache(maxsize=2)
def families(held_out=False):
    """List of (family, regular_path, bold_path) available on this machine."""
    out = []
    for name, regular, bold in (HELD_OUT if held_out else SEEN):
        r, b = _resolve(regular), _resolve(bold)
        if r and b:
            out.append((name, r, b))
    if not out:
        raise RuntimeError("No usable fonts found. Install the Liberation or DejaVu fonts.")
    return out


@lru_cache(maxsize=512)
def load(path, size):
    return ImageFont.truetype(path, size)
