#!/usr/bin/env python3
"""KNN-MMD (ResNet18 + 3-layer MLP) for binary WiFall fall detection.

Usage:
  python train_knn_mmd.py --data processed_fixed --seeds 0 1 2 3 4
  python train_knn_mmd.py --data processed_fixed --seeds 0 1 2 3 4 --source-only

Follows the paper: UMAP + 1-NN pseudo-labels, top 50% Help Set, local + global
MK-MMD, and early stopping on the support set (Algorithm 2). The support set is
never part of the loss. Help Set labels are pseudo-labels, never true labels.
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import umap
from sklearn.neighbors import KNeighborsClassifier
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("processed_fixed"))
    p.add_argument("--out", type=Path, default=Path("runs/knn_mmd"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--min-epochs", type=int, default=200)
    p.add_argument("--max-epochs", type=int, default=350)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--umap-dim", type=int, default=32)
    p.add_argument("--help-ratio", type=float, default=0.5)
    p.add_argument("--local-weight", type=float, default=2.0)
    p.add_argument("--global-weight", type=float, default=2.0)
    p.add_argument("--source-only", action="store_true", help="baseline without MMD")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load(folder, name):
    with np.load(folder / f"{name}.npz") as z:
        out = {"x": torch.from_numpy(z["x"]), "mask": torch.from_numpy(z["mask"])}
        if "y" in z.files:
            out["y"] = torch.from_numpy(z["y"]).long()
    return out


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.input_bn = nn.BatchNorm2d(1)
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 64)
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(),
                                  nn.Linear(64, 64), nn.ReLU(),
                                  nn.Linear(64, 2))

    def forward(self, x, mask):
        # per-window, per-subcarrier normalization over time (valid positions only)
        m = mask.unsqueeze(-1)
        n = m.sum(1, keepdim=True).clamp_min(1)
        mean = (x * m).sum(1, keepdim=True) / n
        var = (((x - mean) * m) ** 2).sum(1, keepdim=True) / n
        x = (x - mean) / (var.sqrt() + 1e-5) * m
        emb = self.backbone(self.input_bn(x.unsqueeze(1)))
        return self.head(emb), emb


def mk_mmd(a, b, sigmas=(0.5, 1.0)):
    def sqdist(u, v):
        d = u.pow(2).sum(1)[:, None] + v.pow(2).sum(1)[None, :] - 2 * u @ v.T
        return d.clamp_min(0)

    aa, bb, ab = sqdist(a, a), sqdist(b, b), sqdist(a, b)
    total = 0
    for s in sigmas:
        k = lambda d: torch.exp(-d / (2 * s * s)).mean()
        total = total + (k(aa) + k(bb) - 2 * k(ab)).clamp_min(1e-12).sqrt()
    return total / len(sigmas)


def build_help_set(support, adapt, args, seed):
    """Returns indices into the adaptation set and their pseudo-labels."""
    data = torch.cat([support["x"], adapt["x"]]).flatten(1).numpy()
    dim = min(args.umap_dim, len(data) - 2)
    low = umap.UMAP(n_components=dim, n_neighbors=min(15, len(data) - 1),
                    init="random", random_state=seed).fit_transform(data)
    n = len(support["x"])
    knn = KNeighborsClassifier(n_neighbors=1).fit(low[:n], support["y"].numpy())
    dist, _ = knn.kneighbors(low[n:])
    pseudo = knn.predict(low[n:])
    count = max(1, int(len(pseudo) * args.help_ratio))
    chosen = np.argsort(dist[:, 0], kind="stable")[:count]
    return chosen, pseudo


@torch.no_grad()
def predict(model, data, device, batch=256):
    model.eval()
    out = [model(data["x"][i:i + batch].to(device), data["mask"][i:i + batch].to(device))[0]
           for i in range(0, len(data["x"]), batch)]
    return torch.cat(out).cpu()


def train_one(seed, args, source, support, adapt, device):
    set_seed(seed)
    chosen, pseudo = build_help_set(support, adapt, args, seed)
    help_x = adapt["x"][chosen]
    help_m = adapt["mask"][chosen]
    help_y = torch.from_numpy(pseudo[chosen]).long()
    set_seed(seed)  # same initial weights whatever UMAP consumed

    model = Net(not args.no_pretrained).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    align = not args.source_only

    best_acc, best_loss = 0.0, float("inf")
    acc_wait = loss_wait = 0
    best_state, best_epoch = None, 0

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = torch.randperm(len(source["x"]))
        for start in range(0, len(order), args.batch_size):
            i = order[start:start + args.batch_size]
            if len(i) < 2:
                continue
            x, m, y = source["x"][i], source["mask"][i], source["y"][i].to(device)
            if align:
                j = torch.randperm(len(help_x))[:args.batch_size]
                x = torch.cat([x, help_x[j]])
                m = torch.cat([m, help_m[j]])
            logits, emb = model(x.to(device), m.to(device))
            ns = len(i)
            loss = F.cross_entropy(logits[:ns], y)
            if align:
                es, et, ty = emb[:ns], emb[ns:], help_y[j].to(device)
                local = sum((mk_mmd(es[y == c], et[ty == c]) for c in (0, 1)
                             if (y == c).any() and (ty == c).any()), es.new_zeros(()))
                loss = loss + args.local_weight * local / 2
                loss = loss + args.global_weight * mk_mmd(es, et)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

        # Algorithm 2: early stopping on the support set
        logits = predict(model, support, device)
        s_loss = F.cross_entropy(logits, support["y"]).item()
        s_acc = (logits.argmax(1) == support["y"]).float().mean().item()
        better_acc, better_loss = s_acc > best_acc, s_loss <= best_loss
        if better_acc:
            best_acc = s_acc
        if better_loss:
            best_loss = s_loss
        acc_wait = 0 if better_acc else acc_wait + 1
        loss_wait = 0 if better_loss else loss_wait + 1
        if better_acc or better_loss:
            best_state, best_epoch = copy.deepcopy(model.state_dict()), epoch
        if epoch == args.min_epochs:  # relax the early, over-optimistic records
            best_acc, best_loss = best_acc * 0.8, best_loss * 1.2
            acc_wait = loss_wait = 0
        if epoch % 10 == 0 or epoch == 1:
            print(f"seed {seed} epoch {epoch}: support loss {s_loss:.4f} acc {s_acc:.2f}")
        if epoch > args.min_epochs and min(acc_wait, loss_wait) > args.patience:
            break

    model.load_state_dict(best_state)
    return model, best_epoch, chosen, pseudo


def metrics(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    recall = tp / max(tp + fn, 1)
    precision = tp / max(tp + fp, 1)
    return {"accuracy": (tp + tn) / len(y), "precision": precision, "recall": recall,
            "specificity": tn / max(tn + fp, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source, support, adapt, test = (load(args.data, n) for n in
                                    ("source", "support", "adaptation", "test"))
    args.out.mkdir(parents=True, exist_ok=True)

    finished = []
    for seed in args.seeds:
        model, epoch, chosen, pseudo = train_one(seed, args, source, support, adapt, device)
        torch.save(model.state_dict(), args.out / f"model_seed{seed}.pt")
        pred = predict(model, test, device).argmax(1).numpy()
        finished.append((seed, epoch, chosen, pseudo, pred))

    # Labels are opened only here, after every seed has finished training.
    y_test = np.load(args.data / "test_labels.npz")["y"]
    y_adapt = np.load(args.data / "adaptation_labels.npz")["y"]
    results = []
    for seed, epoch, chosen, pseudo, pred in finished:
        r = {"seed": seed, "best_epoch": epoch, **metrics(y_test, pred),
             "help_set_correct": int((pseudo[chosen] == y_adapt[chosen]).sum()),
             "help_set_size": len(chosen)}
        results.append(r)
        print(r)

    keys = ["accuracy", "precision", "recall", "specificity", "f1"]
    summary = {k: {"mean": float(np.mean([r[k] for r in results])),
                   "std": float(np.std([r[k] for r in results]))} for k in keys}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out / "results.json").write_text(json.dumps(
        {"config": config, "runs": results, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
