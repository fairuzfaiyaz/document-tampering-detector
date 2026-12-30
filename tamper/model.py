"""A small U-Net on a ResNet-18 encoder, about 14M parameters.

The first layer sees the RGB image plus a fixed high-pass residual. The residual
hides the page content and brings out noise and compression differences, which is
where a careful edit tends to leave traces.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class TamperNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        conv = nn.Conv2d(6, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            conv.weight[:, :3] = r.conv1.weight
            conv.weight[:, 3:] = r.conv1.weight
        self.stem = nn.Sequential(conv, r.bn1, r.relu)
        self.pool = r.maxpool
        self.enc = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.dec = nn.ModuleList([block(512 + 256, 256), block(256 + 128, 128), block(128 + 64, 64), block(64 + 64, 48)])
        self.head = nn.Sequential(block(48 + 6, 24), nn.Conv2d(24, 1, 1))
        k = torch.tensor([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=torch.float32) / 4
        self.register_buffer("hp", k.expand(3, 1, 3, 3).clone())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """x: RGB in 0..1, sides divisible by 32. Returns logits at full size."""
        res = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), self.hp, groups=3)
        inp = torch.cat([(x - self.mean) / self.std, (res * 10).clamp(-3, 3)], 1)
        s0 = self.stem(inp)
        feats, y = [s0], self.pool(s0)
        for layer in self.enc:
            y = layer(y)
            feats.append(y)
        y = feats.pop()
        for d in self.dec:
            skip = feats.pop()
            y = d(torch.cat([F.interpolate(y, size=skip.shape[-2:], mode="nearest"), skip], 1))
        return self.head(torch.cat([F.interpolate(y, scale_factor=2, mode="nearest"), inp], 1))


def loss_fn(logits, target):
    """BCE plus Dice. Dice is computed over the batch so empty crops stay stable."""
    logits = logits.float()
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, target) + dice
