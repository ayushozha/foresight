"""Transfer local motion and wider ImageNet visual features to a ball heatmap."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from ballhd_train import ROOT as HD
from ballhd_train import net
from ballnext_data import ROOT


class MobileContext(nn.Module):
    def __init__(self):
        super().__init__()
        appearance = mobilenet_v3_small(weights=None)
        weights = torch.hub.load_state_dict_from_url(
            MobileNet_V3_Small_Weights.DEFAULT.url,
            model_dir=str(ROOT),
            check_hash=True,
            weights_only=True,
            progress=False,
        )
        appearance.load_state_dict(weights)
        self.stem = appearance.features[:7]
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        )
        base = net()
        base.load_state_dict(
            torch.load(HD / "diverse.pt", map_location="cpu", weights_only=True)
        )
        self.fine = base[:12]
        self.coarse = nn.Sequential(
            nn.Conv2d(72, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.SiLU(),
            nn.Conv2d(40, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, image):
        rgb = image[:, :3].flip(1)
        semantic = self.stem(((rgb + 1) * 0.5 - self.mean) / self.std)
        detail = self.fine(image)
        context = nn.functional.interpolate(
            semantic, size=detail.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.coarse(torch.cat((detail, context), dim=1))
