"""Run a trained model on a page of any size, using overlapping tiles to limit GPU memory."""
import numpy as np
import torch

from .data import to_tensor
from .model import TamperNet

TILE, OVERLAP = 1280, 128


def load_model(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device, weights_only=True)
    model = TamperNet(pretrained=False).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, ck


def _starts(n):
    if n <= TILE:
        return [0]
    return list(range(0, n - TILE, TILE - OVERLAP)) + [n - TILE]


@torch.inference_mode()
def predict(model, rgb):
    """uint8 HxWx3 -> float32 HxW probability of tampering."""
    device = next(model.parameters()).device
    h, w = rgb.shape[:2]
    H, W = -(-h // 32) * 32, -(-w // 32) * 32
    x = to_tensor(np.pad(rgb, ((0, H - h), (0, W - w), (0, 0)), "edge"))
    ramp = lambda n: torch.minimum(torch.arange(1, n + 1), torch.arange(n, 0, -1)).clamp(max=OVERLAP).float()
    acc, wt = torch.zeros(H, W), torch.zeros(H, W)
    for y in _starts(H):
        for xx in _starts(W):
            t = x[:, y:y + TILE, xx:xx + TILE]
            p = torch.sigmoid(model(t[None].to(device)))[0, 0].float().cpu()
            k = ramp(p.shape[0])[:, None] * ramp(p.shape[1])[None]
            acc[y:y + TILE, xx:xx + TILE] += p * k
            wt[y:y + TILE, xx:xx + TILE] += k
    return (acc / wt)[:h, :w].numpy()
