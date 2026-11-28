"""Класичний ML: SVM на ознаках близькодії / далекодії та їх поєднанні.

    python run_classic.py --n-train 10000 --n-test 5000
"""
import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from farnear.data import CORRUPTIONS, augment, corrupt, load_mnist
from farnear.features import extract

MODES = ("raw", "near", "far", "both")
LABELS = {"raw": "Пікселі (базова)", "near": "Близькодія", "far": "Далекодія", "both": "Далекодія + близькодія"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-test", type=int, default=5000)
    ap.add_argument("--augment", action="store_true", help="навчати на суміші чистих і спотворених")
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist()
    rng = np.random.default_rng(42)
    itr = rng.choice(len(xtr), args.n_train, replace=False)
    ite = rng.choice(len(xte), args.n_test, replace=False)
    xtr, ytr, xte, yte = xtr[itr], ytr[itr], xte[ite], yte[ite]
    if args.augment:
        xtr = augment(xtr)
    tests = {c: corrupt(xte, c, seed=1) for c in CORRUPTIONS}

    rows = []
    for mode in MODES:
        t0 = time.time()
        clf = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
        ftr = extract(xtr, mode)
        clf.fit(ftr, ytr)
        accs = [(clf.predict(extract(tests[c], mode)) == yte).mean() for c in CORRUPTIONS]
        rows.append((mode, ftr.shape[1], accs))
        print(f"{LABELS[mode]:<24} dim={ftr.shape[1]:<4} "
              + "  ".join(f"{c}={a:.4f}" for c, a in zip(CORRUPTIONS, accs))
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    out = Path("results")
    out.mkdir(exist_ok=True)
    suffix = "_aug" if args.augment else ""
    lines = [f"SVM (RBF), train={args.n_train}, test={args.n_test}, augment={args.augment}\n",
             "| Ознаки | Розмірність | " + " | ".join(CORRUPTIONS) + " |",
             "|---|---|" + "---|" * len(CORRUPTIONS)]
    for mode, dim, accs in rows:
        lines.append(f"| {LABELS[mode]} | {dim} | " + " | ".join(f"{a:.2%}" for a in accs) + " |")
    path = out / f"classic_results{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nЗбережено {path}")


if __name__ == "__main__":
    main()
