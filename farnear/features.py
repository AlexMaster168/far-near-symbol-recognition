"""Ознаки символу за принципом далекодії-близькодії.

Символ — це «маса», розподілена по пікселях з інтенсивністю I(q).
Кожна точка поля p взаємодіє з усіма точками символу q:

* Близькодія (r = |p - q| <= R): сильні локальні взаємодії із сусідами —
  локальна щільність штриха та його орієнтація (градієнт). Дає дрібні деталі
  форми, але чутлива до шуму та розривів.

* Далекодія (r > R): слабка дальня взаємодія з ядром 1/r^alpha, як у
  гравітації чи електростатиці:
      потенціал  phi(p) = sum_q I(q) / r^alpha
      сила       F(p)   = sum_q I(q) (q - p) / r^(alpha + 1)
  Поле «розмазує» символ по всьому зображенню і кодує глобальну будову
  (де і скільки маси), тому стійке до локальних дефектів.

Далекодія також задає систему координат символу: центр мас — точка рівноваги
поля. У режимах far/both символ переноситься в цю систему (центр мас -> центр
зображення), і далі близькодія описує деталі вже в ній. Так глобальна будова
дає рамку, а локальні ознаки — зміст.

Всі карти усереднюються по зонах 4x4 пікселі (сітка 7x7) і склеюються у вектор.
"""
import numpy as np
from scipy.ndimage import convolve, shift
from scipy.signal import fftconvolve

SIZE = 28
ZONE = 4
R_NEAR = 2.0
ALPHA = 1.0


def zone_pool(maps, zone=ZONE):
    """(N, 28, 28) -> (N, 49): середнє по зонах zone x zone."""
    n, h, w = maps.shape
    return maps.reshape(n, h // zone, zone, w // zone, zone).mean(axis=(2, 4)).reshape(n, -1)


def _conv_each(imgs, kernel2d):
    """Згортка кожного зображення окремо (без змішування по осі батчу)."""
    return convolve(imgs, kernel2d[None], mode="constant")


# ---------------------------------------------------------------- близькодія
def near_kernel(r_near=R_NEAR):
    c = int(np.ceil(r_near))
    y, x = np.mgrid[-c:c + 1, -c:c + 1]
    r = np.hypot(x, y)
    k = np.where(r <= r_near, np.exp(-r ** 2 / 2.0), 0.0)
    return (k / k.sum()).astype(np.float32)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)


def near_action_maps(imgs, r_near=R_NEAR):
    """5 карт: локальна щільність + енергія штриха в 4 орієнтаціях (0/45/90/135°)."""
    density = _conv_each(imgs, near_kernel(r_near))
    gx = _conv_each(imgs, SOBEL_X)
    gy = _conv_each(imgs, SOBEL_X.T)
    mag = np.hypot(gx, gy)
    # орієнтація штриха перпендикулярна градієнту; беремо кут mod pi
    theta = np.mod(np.arctan2(gy, gx), np.pi)
    bins = np.round(theta / (np.pi / 4)).astype(int) % 4
    orient = [np.where(bins == b, mag, 0.0) for b in range(4)]
    return np.stack([density, *orient], axis=1)  # (N, 5, 28, 28)


# ----------------------------------------------------------------- далекодія
def center_of_mass(imgs):
    """(N, 28, 28) -> (cy, cx) кожного символу."""
    c = np.arange(imgs.shape[1], dtype=np.float32)
    m = imgs.sum(axis=(1, 2)) + 1e-6
    return (imgs.sum(2) * c).sum(1) / m, (imgs.sum(1) * c).sum(1) / m


def center_by_mass(imgs):
    """Переносить кожен символ так, щоб центр мас став центром зображення."""
    cy, cx = center_of_mass(imgs)
    mid = (imgs.shape[1] - 1) / 2
    return np.stack([shift(im, (mid - y, mid - x), order=1, mode="constant")
                     for im, y, x in zip(imgs, cy, cx)]).astype(np.float32)


def far_kernels(alpha=ALPHA, r_near=R_NEAR, radius=SIZE - 1):
    """Ядра потенціалу та сили; індекс ядра d = p - q (семантика згортки)."""
    d = np.arange(-radius, radius + 1, dtype=np.float32)
    dy, dx = np.meshgrid(d, d, indexing="ij")
    r = np.hypot(dx, dy)
    far = r > r_near  # близькі взаємодії вимкнено — це справа близькодії
    rr = np.where(far, r, 1.0)
    pot = np.where(far, 1.0 / rr ** alpha, 0.0)
    # сила тягне p до маси в q: напрямок (q - p) = -d
    fx = np.where(far, -dx / rr ** (alpha + 1), 0.0)
    fy = np.where(far, -dy / rr ** (alpha + 1), 0.0)
    return pot.astype(np.float32), fx.astype(np.float32), fy.astype(np.float32)


def far_action_maps(imgs, alphas=(ALPHA,), r_near=R_NEAR):
    """На кожне alpha 3 карти: потенціал phi та сила Fx, Fy. Маса символу нормована до 1."""
    mass = imgs.sum(axis=(1, 2), keepdims=True) + 1e-6
    m = imgs / mass
    maps = [fftconvolve(m, k[None], mode="same", axes=(1, 2))
            for a in np.atleast_1d(alphas) for k in far_kernels(a, r_near)]
    return np.stack(maps, axis=1).astype(np.float32)  # (N, 3 * len(alphas), 28, 28)


# -------------------------------------------------------------------- вектор
def _pool_all(maps):
    n, c = maps.shape[:2]
    return zone_pool(maps.reshape(n * c, SIZE, SIZE)).reshape(n, -1)


def extract(imgs, mode="both", alphas=(ALPHA,), batch=5000):
    """mode: raw | near | far | both. Блоки: спершу близькодія (245), потім далекодія."""
    if mode == "raw":
        return imgs.reshape(len(imgs), -1)
    out = []
    for i in range(0, len(imgs), batch):
        x = imgs[i:i + batch]
        if mode in ("far", "both"):
            x = center_by_mass(x)  # система координат, задана далекодією
        parts = []
        if mode in ("near", "both"):
            parts.append(_pool_all(near_action_maps(x)))
        if mode in ("far", "both"):
            parts.append(_pool_all(far_action_maps(x, alphas)))
        if not parts:
            raise ValueError(mode)
        out.append(np.hstack(parts))
    return np.vstack(out)
