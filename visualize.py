"""Візуалізація полів близькодії та далекодії для кількох символів -> results/fields.png"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from farnear.data import load_mnist
from farnear.features import far_action_maps, near_action_maps


def main(n=4):
    _, _, xte, yte = load_mnist()
    idx = [int(np.where(yte == d)[0][0]) for d in (0, 3, 4, 7)][:n]
    x = xte[idx]
    near = near_action_maps(x)
    far = far_action_maps(x)

    cols = ["Символ", "Близькодія:\nщільність", "Близькодія:\nорієнтація", "Далекодія:\nпотенціал φ", "Далекодія:\nсила F"]
    fig, axes = plt.subplots(n, len(cols), figsize=(3 * len(cols), 3 * n))
    yy, xx = np.mgrid[0:28:2, 0:28:2]
    for i in range(n):
        orient_rgb = np.stack([near[i, 1], near[i, 2] + near[i, 4] * 0.5, near[i, 3]], -1)
        orient_rgb /= orient_rgb.max() + 1e-6
        panels = [(x[i], "gray_r"), (near[i, 0], "magma"), (orient_rgb, None), (far[i, 0], "viridis")]
        for j, (img, cmap) in enumerate(panels):
            axes[i, j].imshow(img, cmap=cmap)
        ax = axes[i, 4]
        ax.imshow(x[i], cmap="gray_r", alpha=0.4)
        fx, fy = far[i, 1, ::2, ::2], far[i, 2, ::2, ::2]
        ax.quiver(xx, yy, fx, fy, np.hypot(fx, fy), cmap="plasma", angles="xy")
        for j in range(len(cols)):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(cols[j])
    fig.tight_layout()
    out = Path("results")
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fields.png", dpi=110)
    print("Збережено results/fields.png")


if __name__ == "__main__":
    main()
