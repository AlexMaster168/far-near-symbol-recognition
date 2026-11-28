"""Графіки для README з таблиць у results/*.md -> results/fig_*.png

    python make_figures.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RES = Path("results")
SCEN = ["clean", "noise", "gaps", "shift"]
SCEN_UA = ["Чисті", "Шум 10%", "Розриви", "Зсув ±3px"]

# категоріальна палітра (перевірена на CVD); колір закріплений за методом
COLOR = {
    "Близькодія": "#257de0",
    "Далекодія": "#f47230",
    "Далекодія + близькодія": "#00b894",
    "Пікселі (базова)": "#f2a600",
}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def read_table(name):
    """Перша markdown-таблиця файлу -> {рядок: [clean, noise, gaps, shift]} у %."""
    rows = {}
    for line in (RES / name).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        nums = [float(c.rstrip("%")) for c in cells if re.fullmatch(r"[\d.]+%", c)]
        if len(nums) == 4:
            rows[cells[0]] = nums
        elif rows and not line.strip():
            break
    return rows


def read_confusion(name):
    lines = (RES / name).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("Матриця"))
    head = [c.strip() for c in lines[i + 2].strip().strip("|").split("|")][1:]
    cm = [[int(v) for v in l.strip().strip("|").split("|")[1:]] for l in lines[i + 4:] if l.startswith("| **")]
    return head, np.array(cm)


def grouped(ax, table, order, styles=None, title=None):
    styles = styles or {}
    n = len(order)
    width = 0.8 / n
    x = np.arange(len(SCEN))
    for k, name in enumerate(order):
        label, color, hatch = styles[name] if name in styles else (name, COLOR[name], None)
        ax.bar(x + (k - (n - 1) / 2) * width, table[name], width * 0.9, color=color,
               hatch=hatch, edgecolor="white" if not hatch else "#ffffff", linewidth=0, label=label)
    ax.set_xticks(x, SCEN_UA)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=10.5, color=TEXT)


def pair_figure(fname, plain, aug, order, suptitle, styles=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    grouped(axes[0], plain, order, styles, "Без аугментації")
    grouped(axes[1], aug, order, styles, "З аугментацією")
    axes[0].set_ylabel("Точність, %")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(order), frameon=False, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(suptitle, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(RES / fname, dpi=130)
    plt.close(fig)
    print("->", RES / fname)


def main():
    order3 = ["Близькодія", "Далекодія", "Далекодія + близькодія"]
    order4 = ["Пікселі (базова)", *order3]

    pair_figure("fig_mnist_svm.png", read_table("classic_results.md"), read_table("classic_results_aug.md"),
                order4, "MNIST · SVM на ознаках")
    pair_figure("fig_mnist_cnn.png", read_table("nn_results.md"), read_table("nn_results_aug.md"),
                order3, "MNIST · FarNearNet (CNN)")
    pair_figure("fig_signs_cnn.png", read_table("signs_results.md"), read_table("signs_results_aug.md"),
                order3, "Знаки обмеження швидкості (GTSRB) · FarNearNet")

    # абляція центрування: та сама комбінація — той самий колір, варіант — текстурою
    def merge(main, nocenter):
        t = read_table(main)
        return {"Близькодія": t["Близькодія"], "Далекодія + близькодія": t["Далекодія + близькодія"],
                "nocenter": read_table(nocenter)["Далекодія + близькодія"]}
    both = COLOR["Далекодія + близькодія"]
    styles = {"Далекодія + близькодія": ("Обидві, з центруванням", both, None),
              "nocenter": ("Обидві, без центрування", both, "////"),
              "Близькодія": ("Близькодія", COLOR["Близькодія"], None)}
    plt.rcParams["hatch.color"] = "#ffffff"
    plt.rcParams["hatch.linewidth"] = 1.6
    pair_figure("fig_signs_centering.png", merge("signs_results.md", "signs_results_nocenter.md"),
                merge("signs_results_aug.md", "signs_results_aug_nocenter.md"),
                ["Далекодія + близькодія", "nocenter", "Близькодія"],
                "Знаки · вплив центрування по масі (система координат далекодії)", styles)

    # матриця плутанини, нормована по рядках
    names, cm = read_confusion("signs_results.md")
    p = cm / cm.sum(1, keepdims=True) * 100
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(np.sqrt(p), cmap=cmap, vmin=0, vmax=10)  # корінь: видно і дрібні помилки
    for i in range(len(p)):
        for j in range(len(p)):
            if cm[i, j]:
                ax.text(j, i, f"{p[i, j]:.0f}" if p[i, j] >= 1 else "·", ha="center", va="center",
                        fontsize=8.5, color="white" if p[i, j] > 40 else TEXT)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Прогноз")
    ax.set_ylabel("Істина")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Знаки · матриця плутанини, % рядка (близькодія, clean)", loc="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(RES / "fig_signs_confusion.png", dpi=130)
    plt.close(fig)
    print("->", RES / "fig_signs_confusion.png")


if __name__ == "__main__":
    main()
