"""Нейромережа FarNearNet: абляція гілок близькодії / далекодії.

    python run_nn.py --epochs 3              # усі три режими
    python run_nn.py --modes both --epochs 5
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from farnear.data import CORRUPTIONS, augment, corrupt, load_mnist
from farnear.model import FarNearNet

LABELS = {"near": "Близькодія", "far": "Далекодія", "both": "Далекодія + близькодія"}


def to_t(x):
    return torch.from_numpy(x).unsqueeze(1)


@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    pred = torch.cat([model(to_t(x[i:i + bs])).argmax(1) for i in range(0, len(x), bs)])
    return (pred.numpy() == y).mean()


def train(mode, xtr, ytr, epochs, bs=128, lr=2e-3, seed=0, n_classes=10, center=True):
    torch.manual_seed(seed)
    model = FarNearNet(mode, n_classes=n_classes, center=center)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(xtr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    xt, yt = to_t(xtr), torch.from_numpy(ytr).long()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(len(xt) // bs):
            idx = perm[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"  [{mode}] epoch {ep + 1}/{epochs} loss={tot / (len(xt) // bs):.4f}"
        if mode != "near":
            msg += f" alpha={np.round(model.far_field.alphas.detach().numpy(), 3).tolist()}"
        print(msg, flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["near", "far", "both"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--augment", action="store_true", help="навчати на суміші чистих і спотворених")
    args = ap.parse_args()

    xtr, ytr, xte, yte = load_mnist()
    if args.augment:
        xtr = augment(xtr)
    tests = {c: corrupt(xte, c, seed=1) for c in CORRUPTIONS}
    out = Path("results")
    out.mkdir(exist_ok=True)

    rows = []
    for mode in args.modes:
        t0 = time.time()
        model = train(mode, xtr, ytr, args.epochs)
        accs = [evaluate(model, tests[c], yte) for c in CORRUPTIONS]
        rows.append((mode, accs))
        suffix = "_aug" if args.augment else ""
        torch.save(model.state_dict(), out / f"farnear_{mode}{suffix}.pt")
        print(f"{LABELS[mode]:<24} " + "  ".join(f"{c}={a:.4f}" for c, a in zip(CORRUPTIONS, accs))
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    suffix = "_aug" if args.augment else ""
    lines = [f"FarNearNet, повний MNIST, epochs={args.epochs}, augment={args.augment}\n",
             "| Гілки | " + " | ".join(CORRUPTIONS) + " |",
             "|---|" + "---|" * len(CORRUPTIONS)]
    lines += [f"| {LABELS[m]} | " + " | ".join(f"{a:.2%}" for a in accs) + " |" for m, accs in rows]
    path = out / f"nn_results{suffix}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nЗбережено {path}")


if __name__ == "__main__":
    main()
