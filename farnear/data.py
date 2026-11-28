"""Завантаження MNIST та спотворення тестових символів."""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_mnist():
    """Повертає (x_train, y_train, x_test, y_test); x — float32 [0, 1], форма (N, 28, 28)."""
    from torchvision.datasets import MNIST

    tr = MNIST(DATA_DIR, train=True, download=True)
    te = MNIST(DATA_DIR, train=False, download=True)
    to_np = lambda ds: (ds.data.numpy().astype(np.float32) / 255.0, ds.targets.numpy())
    return (*to_np(tr), *to_np(te))


CORRUPTIONS = ("clean", "noise", "gaps", "shift")


def corrupt(imgs, kind, seed=0):
    """Спотворення: шум, розриви штрихів, зсув. Перевірка стійкості ознак."""
    rng = np.random.default_rng(seed)
    x = imgs.copy()
    n = len(x)
    if kind == "clean":
        return x
    if kind == "noise":  # 10% пікселів замінено на випадкові значення
        mask = rng.random(x.shape) < 0.10
        x[mask] = rng.random(mask.sum()).astype(np.float32)
        return x
    if kind == "gaps":  # 3 стерті квадрати 5x5 у центральній області -> розірвані штрихи
        for i in range(n):
            for _ in range(3):
                r, c = rng.integers(4, 20, size=2)
                x[i, r:r + 5, c:c + 5] = 0.0
        return x
    if kind == "shift":  # зсув на ±3 пікселі
        for i in range(n):
            dy, dx = rng.integers(-3, 4, size=2)
            x[i] = np.roll(x[i], (dy, dx), axis=(0, 1))
        return x
    raise ValueError(kind)


def augment(imgs, seed=123):
    """Навчальна аугментація: половина символів чисті, решта — випадкове спотворення."""
    rng = np.random.default_rng(seed)
    kinds = rng.choice(["clean", "clean", "clean", "noise", "gaps", "shift"], size=len(imgs))
    x = imgs.copy()
    for j, k in enumerate(CORRUPTIONS[1:]):
        idx = np.where(kinds == k)[0]
        if len(idx):
            x[idx] = corrupt(imgs[idx], k, seed=seed + j + 1)
    return x
