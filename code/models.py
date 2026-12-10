"""Backbones and classifier heads.

Heads
  linear       : Linear-BN-ReLU-Dropout projection + linear classifier (Euclidean baseline)
  linear_clip  : projection of the prototype heads (Linear + feature clipping) + linear classifier
  euclid_proto : Linear projection, feature clipping, logits -2||z - u_i|| / tau
                 (zero-curvature limit of the hyperbolic head: d_c(x, y) -> 2||x - y|| as c -> 0)
  hyperbolic   : Linear projection, feature clipping, exp map to the Poincare ball with learnable
                 curvature, logits -d_c(z, p_i) / tau (geoopt formulation of release v0.1.0, with
                 curvature and temperature initialised exactly at c0 and tau0)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def inverse_softplus(y: float) -> float:
    return math.log(math.expm1(y))


def make_backbone(name: str) -> tuple[nn.Module, int]:
    if name == "resnet18":
        m = models.resnet18(weights=None)  # random initialisation, as in the original study
        dim = m.fc.in_features
        m.fc = nn.Identity()
        return m, dim
    if name == "convnext_t":
        # ImageNet-1k weights; downloaded by torchvision on first use (file convnext_tiny-983f1562.pth)
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        dim = m.classifier[2].in_features
        m.classifier[2] = nn.Identity()  # keep LayerNorm2d + Flatten
        return m, dim
    raise ValueError(name)


def clip_norm(z: torch.Tensor, r: float) -> torch.Tensor:
    norms = z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return z * torch.clamp(r / norms, max=1.0)


class LinearHead(nn.Module):
    """Linear classifier; clip=None: Linear-BN-ReLU-Dropout projection, else the prototype heads' projection."""

    def __init__(self, in_dim, num_classes, feature_dim=256, dropout=0.2, clip=None):
        super().__init__()
        if clip is None:
            self.proj = nn.Sequential(nn.Linear(in_dim, feature_dim), nn.BatchNorm1d(feature_dim),
                                      nn.ReLU(inplace=True), nn.Dropout(dropout))
        else:
            self.proj = nn.Linear(in_dim, feature_dim)
        self.clip = clip
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, h):
        z = self.proj(h)
        if self.clip is not None:
            z = clip_norm(z, self.clip)
        return self.classifier(z), z


class PrototypeHead(nn.Module):
    """Distance-based prototype head; geometry='euclid' or 'hyperbolic'."""

    def __init__(self, in_dim, num_classes, geometry, feature_dim=256, clip=2.0, c0=1.0, tau0=1.0,
                 proto_std=1e-3, c_range=(1e-4, 1e4), tau_range=(1e-4, 1e4)):
        super().__init__()
        self.geometry = geometry
        self.proj = nn.Linear(in_dim, feature_dim)
        self.clip = clip
        self.proto_tan = nn.Parameter(torch.randn(num_classes, feature_dim) * proto_std)
        self.raw_tau = nn.Parameter(torch.tensor(inverse_softplus(tau0 - 1e-6)))
        self.tau_range = tau_range
        if geometry == "hyperbolic":
            from geoopt.manifolds.stereographic import math as hypmath
            self.hypmath = hypmath
            self.raw_c = nn.Parameter(torch.tensor(inverse_softplus(c0 - 1e-6)))
            self.c_range = c_range
        elif geometry != "euclid":
            raise ValueError(geometry)

    def tau(self):
        return torch.clamp(F.softplus(self.raw_tau) + 1e-6, *self.tau_range)

    def c(self):
        return torch.clamp(F.softplus(self.raw_c) + 1e-6, *self.c_range)

    def forward(self, h):
        z = clip_norm(self.proj(h), self.clip)
        if self.geometry == "euclid":
            d = 2.0 * ((z.unsqueeze(1) - self.proto_tan.unsqueeze(0)) ** 2).sum(-1).clamp_min(1e-12).sqrt()
        else:
            k = -self.c()
            zh = self.hypmath.expmap0(z, k=k, dim=-1)
            p = self.hypmath.expmap0(self.proto_tan, k=k, dim=-1)
            d = self.hypmath.dist(zh.unsqueeze(1), p.unsqueeze(0), k=k, dim=-1)
        return -d / self.tau(), z  # z = clipped tangent vector (log0 of the ball point)


class Net(nn.Module):
    def __init__(self, backbone: str, head: str, num_classes: int, **head_kw):
        super().__init__()
        self.backbone, in_dim = make_backbone(backbone)
        if head == "linear":
            self.head = LinearHead(in_dim, num_classes)
        elif head == "linear_clip":
            self.head = LinearHead(in_dim, num_classes, clip=2.0)
        elif head == "euclid_proto":
            self.head = PrototypeHead(in_dim, num_classes, "euclid", **head_kw)
        elif head == "hyperbolic":
            self.head = PrototypeHead(in_dim, num_classes, "hyperbolic", **head_kw)
        else:
            raise ValueError(head)

    def forward(self, x):
        h = self.backbone(x)  # may run under fp16 autocast
        with torch.autocast("cuda", enabled=False):  # classifier heads (incl. hyperbolic maths) in fp32
            return self.head(h.float())

    def param_groups(self, lr, lr_backbone, lr_head, lr_curv, lr_temp, weight_decay):
        """AdamW parameter groups.

        Weight decay applies to all parameters of the backbone, projection and linear classifier, not to the
        prototypes, curvature or temperature. Linear head: one group with learning rate lr. Prototype heads:
        backbone + projection (lr_backbone), prototypes (lr_head), temperature (lr_temp), curvature (lr_curv).
        """
        if isinstance(self.head, LinearHead):
            return [{"params": list(self.parameters()), "lr": lr, "weight_decay": weight_decay}]
        h = self.head
        groups = [
            {"params": list(self.backbone.parameters()) + list(h.proj.parameters()),
             "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": [h.proto_tan], "lr": lr_head, "weight_decay": 0.0},
            {"params": [h.raw_tau], "lr": lr_temp, "weight_decay": 0.0},
        ]
        if h.geometry == "hyperbolic":
            groups.append({"params": [h.raw_c], "lr": lr_curv, "weight_decay": 0.0})
        return groups
