"""GTSRB: знаки обмеження швидкості (класи 0-8) -> символи 28x28 у форматі MNIST.

Класи: 20, 30, 50, 60, 70, 80, кінець 80, 100, 120 км/год.
Передобробка, щоб «масою» були темні цифри, а не фон:
  сірий -> центральний кроп (прибрати поле навколо знака) -> 28x28 ->
  min-max контраст по кожному зображенню -> інверсія (темне = 1).
"""
import numpy as np
from PIL import Image

from farnear.data import DATA_DIR

SPEED_CLASSES = list(range(9))
CLASS_NAMES = ["20", "30", "50", "60", "70", "80", "кін.80", "100", "120"]
CACHE = DATA_DIR / "gtsrb_speed28.npz"


_yy, _xx = np.mgrid[0:28, 0:28]
_R = np.hypot(_yy - 13.5, _xx - 13.5)
# м'яка кругла маска всередині червоного кільця: «маса» = цифри, а не кільце/фон
MASK = np.clip((R_IN := 10.5) + 1.5 - _R, 0, 1.5).astype(np.float32) / 1.5


def _prep(img: Image.Image, crop=0.1):
    g = img.convert("L")
    w, h = g.size
    g = g.crop((int(w * crop), int(h * crop), int(w * (1 - crop)), int(h * (1 - crop))))
    a = np.asarray(g.resize((28, 28), Image.BILINEAR), dtype=np.float32)
    inner = a[_R < R_IN]  # контраст рахуємо лише по внутрішній області знака
    lo, hi = np.percentile(inner, 2), np.percentile(inner, 98)
    a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)
    return (1.0 - a) * MASK


def _load_split(split):
    from torchvision.datasets import GTSRB

    ds = GTSRB(DATA_DIR, split=split, download=True)
    xs, ys = [], []
    for path, label in ds._samples:
        if label in SPEED_CLASSES:
            xs.append(_prep(Image.open(path)))
            ys.append(label)
    return np.stack(xs).astype(np.float32), np.array(ys)


def load_speed_signs():
    """(x_train, y_train, x_test, y_test), x: (N, 28, 28) float32 [0, 1]."""
    if CACHE.exists():
        d = np.load(CACHE)
        return d["xtr"], d["ytr"], d["xte"], d["yte"]
    xtr, ytr = _load_split("train")
    xte, yte = _load_split("test")
    np.savez_compressed(CACHE, xtr=xtr, ytr=ytr, xte=xte, yte=yte)
    return xtr, ytr, xte, yte
