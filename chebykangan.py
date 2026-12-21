"""ChebyKANGAN for post-fire Sentinel-2 burned area mapping (PyTorch).

Input: float tensor [N, 12, H, W], percentile-scaled to [0, 1]; H and W
must be divisible by 16. For inference use the generator in eval mode and
apply sigmoid to the first output. The critic is used only during training.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm


class ChebyStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mix = nn.Conv2d(4 * channels, channels, 1, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, x):
        u = 2 * x.clamp(0, 1) - 1
        terms = [torch.ones_like(u), u]
        for _ in range(2, 5):
            terms.append(2 * u * terms[-1] - terms[-2])
        return x + self.mix(torch.cat(terms[1:], dim=1))


def double_conv(inputs, outputs, final_relu=True):
    layers = [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
              nn.BatchNorm2d(outputs), nn.ReLU(inplace=True),
              nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
              nn.BatchNorm2d(outputs)]
    if final_relu:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ChebyKANGAN(nn.Module):
    def __init__(self, cin=12, base=32):
        super().__init__()
        self.stem = ChebyStem(cin)
        widths = [base, 2 * base, 4 * base, 8 * base]
        self.enc = nn.ModuleList()
        channels = cin
        for width in widths:
            self.enc.append(double_conv(channels, width))
            channels = width
        self.bott = double_conv(channels, 16 * base)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        self.head = nn.ModuleList()
        channels = 16 * base
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(channels, width, 2, stride=2))
            self.dec.append(double_conv(2 * width, width, final_relu=False))
            self.head.append(nn.Conv2d(width, 1, 3, padding=1))
            channels = width
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        h = self.stem(x)
        skips, boundaries = [], []
        for block in self.enc:
            h = block(h)
            skips.append(h)
            h = F.max_pool2d(h, 2)
        h = self.bott(h)
        for up, block, head, skip in zip(self.up, self.dec, self.head, reversed(skips)):
            h = block(torch.cat([up(h), skip], dim=1))
            boundaries.append(head(h))
            h = F.relu(h)
        return self.out(h), boundaries


class PatchD(nn.Module):
    def __init__(self, cin=13, w=64):
        super().__init__()
        layers = []
        channels = cin
        for width, stride in [(w, 2), (2*w, 2), (4*w, 2), (8*w, 1)]:
            layers.extend([spectral_norm(nn.Conv2d(channels, width, 4, stride, 1)),
                           nn.LeakyReLU(0.2, inplace=True)])
            channels = width
        layers.append(spectral_norm(nn.Conv2d(channels, 1, 4, 1, 1)))
        self.net = nn.Sequential(*layers)

    def forward(self, image, mask):
        return self.net(torch.cat([image, mask], dim=1))


def segmentation_loss(logits, boundaries, mask):
    mask = mask.float()
    p = logits.sigmoid()
    dims = (1, 2, 3)
    dice = (2 * (p * mask).sum(dims) + 1) / (p.sum(dims) + mask.sum(dims) + 1)
    loss = F.binary_cross_entropy_with_logits(logits, mask) + (1 - dice).mean()
    band = (F.max_pool2d(mask, 3, 1, 1) + F.max_pool2d(-mask, 3, 1, 1)).clamp(0, 1)
    auxiliary = []
    for boundary in boundaries:
        target = F.adaptive_max_pool2d(band, boundary.shape[-2:])
        auxiliary.append(F.binary_cross_entropy_with_logits(
            boundary, target, pos_weight=mask.new_tensor(4.0)))
    return loss + 0.5 * torch.stack(auxiliary).mean()


def critic_loss(critic, image, mask, logits):
    real = critic(image, mask.float())
    fake = critic(image, logits.detach().sigmoid())
    return F.relu(1 - real).mean() + F.relu(1 + fake).mean()


def generator_loss(critic, image, mask, logits, boundaries, adversarial_weight=0.05):
    return (segmentation_loss(logits, boundaries, mask)
            - adversarial_weight * critic(image, logits.sigmoid()).mean())
