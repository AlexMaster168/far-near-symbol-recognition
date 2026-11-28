"""FarNearNet на знаках обмеження швидкості (GTSRB, 9 класів).

    python run_signs.py --epochs 10
    python run_signs.py --epochs 10 --augment
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from farnear.data import CORRUPTIONS, augment, corrupt
from farnear.signs import CLASS_NAMES, load_speed_signs
from run_nn import LABELS, evaluate, to_t, train


@torch.no_grad()
def confusion(model, x, y, n=9, bs=1000):
    model.eval()
    pred = torch.cat([model(to_t(x[i:i + bs])).argmax(1) for i in range(0, len(x), bs)]).numpy()
    cm = np.zeros((n, n), int)
    np.add.at(cm, (y, pred), 1)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["near", "far", "both"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-center", action="store_true", help="не переносити символ у систему центру мас")
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_speed_signs()
    if args.augment:
        xtr = augment(xtr)
    tests = {c: corrupt(xte, c, seed=1) for c in CORRUPTIONS}
    out = Path("results")
    out.mkdir(exist_ok=True)
    suffix = ("_aug" if args.augment else "") + ("_nocenter" if args.no_center else "")

    rows, cms = [], {}
    for mode in args.modes:
        t0 = time.time()
        model = train(mode, xtr, ytr, args.epochs, n_classes=len(CLASS_NAMES), center=not args.no_center)
        accs = [evaluate(model, tests[c], yte) for c in CORRUPTIONS]
        rows.append((mode, accs))
        cms[mode] = confusion(model, xte, yte)
        torch.save(model.state_dict(), out / f"signs_{mode}{suffix}.pt")
        print(f"{LABELS[mode]:<24} " + "  ".join(f"{c}={a:.4f}" for c, a in zip(CORRUPTIONS, accs))
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    lines = [f"FarNearNet, GTSRB обмеження швидкості (9 класів), train={len(xtr)}, "
             f"test={len(xte)}, epochs={args.epochs}, augment={args.augment}, "
             f"center={not args.no_center}\n",
             "| Гілки | " + " | ".join(CORRUPTIONS) + " |",
             "|---|" + "---|" * len(CORRUPTIONS)]
    lines += [f"| {LABELS[m]} | " + " | ".join(f"{a:.2%}" for a in accs) + " |" for m, accs in rows]
    best = max(rows, key=lambda r: r[1][0])[0]
    cm = cms[best]
    lines += ["", f"Матриця плутанини (clean, {LABELS[best]}; рядки — істина, стовпці — прогноз):", "",
              "| | " + " | ".join(CLASS_NAMES) + " |", "|---|" + "---|" * len(CLASS_NAMES)]
    lines += [f"| **{CLASS_NAMES[i]}** | " + " | ".join(map(str, cm[i])) + " |" for i in range(len(cm))]
    path = out / f"signs_results{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nЗбережено {path}")


if __name__ == "__main__":
    main()
