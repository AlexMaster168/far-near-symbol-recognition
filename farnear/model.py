"""Нейромережа FarNearNet: дві гілки — близькодія та далекодія.

* NearBranch — згортки 3x3: кожен нейрон бачить тільки сусідні пікселі.
* FarBranch  — згортка з фізичним ядром 1/r^alpha на все зображення
  (потенціал + сила). Показники alpha — параметри, що навчаються, тобто мережа
  сама підбирає, як швидко має згасати дальня взаємодія.

Обидві гілки зводяться до сітки зон 7x7, конкатенуються та класифікуються.
У режимах far/both символ спершу переноситься в систему центру мас.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def center_by_mass(x):
    """Зсуває кожен символ (N,1,H,W) так, щоб центр мас став центром (білінійно)."""
    n, _, h, w = x.shape
    c = torch.arange(h, dtype=x.dtype, device=x.device)
    m = x.sum(dim=(2, 3)) + 1e-6  # (N, 1)
    cy = (x.sum(3) * c).sum(2) / m
    cx = (x.sum(2) * c).sum(2) / m
    mid = (h - 1) / 2
    theta = torch.zeros(n, 2, 3, dtype=x.dtype, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = ((cx - mid) * 2 / (w - 1)).squeeze(1)
    theta[:, 1, 2] = ((cy - mid) * 2 / (h - 1)).squeeze(1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=True)
    return F.grid_sample(x, grid, align_corners=True, padding_mode="zeros")


class FarAction(nn.Module):
    def __init__(self, alphas=(0.5, 1.0, 2.0), r_near=2.0, radius=27):
        super().__init__()
        self.radius = radius
        self.r_near = r_near
        self.log_alpha = nn.Parameter(torch.log(torch.tensor(alphas, dtype=torch.float32)))
        d = torch.arange(-radius, radius + 1, dtype=torch.float32)
        ey, ex = torch.meshgrid(d, d, indexing="ij")  # e = q - p (крос-кореляція у conv2d)
        r = torch.hypot(ex, ey)
        self.register_buffer("ex", ex)
        self.register_buffer("ey", ey)
        self.register_buffer("r", r.clamp(min=1.0))
        self.register_buffer("mask", (r > r_near).float())

    @property
    def alphas(self):
        return self.log_alpha.exp()

    def kernels(self):
        a = self.alphas[:, None, None]
        pot = self.mask / self.r ** a
        fx = self.mask * self.ex / self.r ** (a + 1)
        fy = self.mask * self.ey / self.r ** (a + 1)
        k = torch.stack([pot, fx, fy], dim=1)  # (A, 3, H, W)
        return k.reshape(-1, 1, *k.shape[-2:])  # (3A, 1, H, W)

    def forward(self, x):
        mass = x.sum(dim=(2, 3), keepdim=True) + 1e-6
        return F.conv2d(x / mass, self.kernels(), padding=self.radius) * 28.0

    @property
    def out_channels(self):
        return 3 * len(self.log_alpha)


class FarNearNet(nn.Module):
    def __init__(self, mode="both", width=32, n_classes=10, center=True):
        super().__init__()
        assert mode in ("near", "far", "both")
        self.mode = mode
        self.center = center
        ch = 0
        if mode in ("near", "both"):
            self.near = nn.Sequential(
                nn.Conv2d(1, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
                nn.AvgPool2d(4),  # 28x28 -> зони 7x7
            )
            ch += width
        if mode in ("far", "both"):
            self.far_field = FarAction()
            c = self.far_field.out_channels
            self.far = nn.Sequential(
                nn.BatchNorm2d(c),
                nn.Conv2d(c, width, 1), nn.BatchNorm2d(width), nn.ReLU(),  # 1x1 — без локального змішування
                nn.AvgPool2d(4),
            )
            ch += width
        self.head = nn.Sequential(
            nn.Conv2d(ch, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7 -> 3x3
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 9, 128), nn.ReLU(), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        if self.center and self.mode in ("far", "both"):
            x = center_by_mass(x)  # система координат, задана далекодією
        parts = []
        if self.mode in ("near", "both"):
            parts.append(self.near(x))
        if self.mode in ("far", "both"):
            parts.append(self.far(self.far_field(x)))
        return self.head(torch.cat(parts, dim=1))
