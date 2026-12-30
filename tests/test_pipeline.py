import numpy as np
import torch

from tamper.generate import make_sample
from tamper.metrics import Counter, regions
from tamper.model import TamperNet, loss_fn
from tamper.predict import predict


def test_clean_page_has_empty_mask():
    _, mask, log = make_sample(np.random.default_rng(1), tamper=False)
    assert not mask.any() and log == []


def test_tampered_pages_always_have_a_mask():
    for s in range(25):
        img, mask, log = make_sample(np.random.default_rng(s), tamper=True, held_out=s % 2 == 0)
        assert img.shape[:2] == mask.shape and log and mask.any()


def test_edits_change_only_masked_pixels(monkeypatch):
    """Compare a page before and after editing: nothing outside the mask may move."""
    from tamper import generate as g
    snap = {}
    real = g.capture

    def spy(arr, rng, scan):
        out = real(arr, rng, scan)
        snap.setdefault("before", out.copy())
        return out

    monkeypatch.setattr(g, "capture", spy)
    monkeypatch.setattr(g.cv2, "warpAffine", lambda a, *_, **__: a)
    for s in range(25):
        snap.clear()
        img, mask, _ = make_sample(np.random.default_rng(s), tamper=True)
        changed = (img != snap["before"]).any(2)
        assert not (changed & (mask == 0)).any(), s


def test_same_seed_same_page():
    a, b = (make_sample(np.random.default_rng(5), True)[0] for _ in range(2))
    assert np.array_equal(a, b)


def test_model_shapes_and_tiling():
    net = TamperNet(pretrained=False).eval()
    x = torch.rand(1, 3, 128, 160)
    y = net(x)
    assert y.shape == (1, 1, 128, 160)
    assert torch.isfinite(loss_fn(y, torch.zeros_like(y)))
    p = predict(net, np.random.default_rng(0).integers(0, 255, (1501, 777, 3), dtype=np.uint8))
    assert p.shape == (1501, 777) and np.isfinite(p).all() and 0 <= p.min() <= p.max() <= 1


def test_metrics():
    m = np.zeros((50, 50), np.uint8); m[10:20, 10:30] = 1
    c = Counter(0.5); c.add(m.astype(float), m)
    assert c.dice()[0] == c.iou()[0] == 1
    assert [r[:4] for r in regions(m.astype(np.float32), 0.5)] == [(10, 10, 30, 20)]
