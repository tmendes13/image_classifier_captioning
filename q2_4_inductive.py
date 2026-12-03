"""Q2.4: inductive biases of MLPs.

Trains the Q2.1 linear baseline and the Q2.2 MLP (results/q2_2/best_config.json) once per seed:
  (0) first-layer weights shown as images (linear class templates, MLP hidden units);
  (i) test accuracy on test images shifted by 1, 2, ... pixels;
  (ii) the MLP retrained from scratch on images whose pixel positions follow one fixed random
       permutation (the same for the three channels and for train / validation / test).
Writes results.json, table_shift.tex, table_permutation.tex, shift.* and weights.* to
results/q2_4/. The test set is used only for these final numbers.

Usage: python q2_4_inductive.py [--quick]      (--quick: 2 epochs, to check the code)
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import (classification_loaders, evaluate, fmt_mean_std, fmt_mean_std_tex, load_json,
                    mean_std, save_figure, save_json, train_classifier, write_table)
from data import ImageDataset, channel_stats
from load_data import CLASSES, load_coco_dominant10
from train import get_device

H = W = 64
SHIFTS = [0, 1, 2, 3, 4, 6, 8]
PERM_SEED = 1234
# Linear baseline: same training as Q2.1 (mini-batch SGD, lr 0.01, 20 epochs, batch 64).
LINEAR = {"hidden_sizes": [], "activation": "relu", "dropout": 0.0, "optimizer": "sgd",
          "lr": 0.01, "momentum": 0.0, "weight_decay": 0.0, "schedule": "constant",
          "batch_size": 64, "epochs": 20, "patience": None}
# Shift experiments: key -> (model, image dimension, fill mode, figure label).
SHIFT_RUNS = {
    "linear_h": ("linear", -1, "zero", "linear, horizontal (zero-fill)"),
    "mlp_h": ("mlp", -1, "zero", "MLP, horizontal (zero-fill)"),
    "mlp_h_circ": ("mlp", -1, "circular", "MLP, horizontal (circular)"),
    "mlp_v": ("mlp", -2, "zero", "MLP, vertical (zero-fill)"),
}


def train_seeds(name, cfg, loaders, seeds, device):
    """Train `cfg` once per seed; return the models and the numbers reported for each run."""
    models, runs = [], []
    for seed in seeds:
        model, h = train_classifier(cfg, seed, loaders, device=device)
        _, test_acc = evaluate(model, loaders[2])
        print(f"[{name}, seed {seed}] best epoch {h['best_epoch']}/{h['epochs_run']}, "
              f"val {100 * h['val_acc_best']:.2f}%, test {100 * test_acc:.2f}%", flush=True)
        models.append(model)
        runs.append({"seed": seed, "val_acc": h["val_acc_best"], "test_acc": test_acc,
                     "best_epoch": h["best_epoch"], "num_parameters": h["num_parameters"]})
    return models, runs


def shift_images(x, s, dim, mode):
    """Shift images (N, C, H, W) by s >= 0 pixels along `dim` (-1 horizontal, -2 vertical).
    'zero' fills the gap with 0 (the mean colour after normalization); 'circular' wraps around."""
    if s == 0:
        return x
    if mode == "circular":
        return torch.roll(x, shifts=s, dims=dim)
    n = x.shape[dim]
    out = torch.zeros_like(x)
    out.narrow(dim, s, n - s).copy_(x.narrow(dim, 0, n - s))
    return out


@torch.no_grad()
def shift_curve(model, x, y, dim, mode, batch_size=500):
    """Accuracy of `model` (eval mode) on the images x shifted by each value in SHIFTS."""
    model.eval()
    device = next(model.parameters()).device
    curve = []
    for s in SHIFTS:
        xs = shift_images(x, s, dim, mode)
        correct = sum((model(xs[i:i + batch_size].to(device)).argmax(-1).cpu()
                       == y[i:i + batch_size]).sum().item() for i in range(0, len(y), batch_size))
        curve.append(correct / len(y))
    return curve


def permute_data(data, perm):
    """Apply one permutation of the pixel positions to every image of every split."""
    out = {}
    for split in ("train", "validation", "test"):
        images = data[split]["images"]
        n, c = images.shape[:2]
        permuted = images.reshape(n, c, -1)[:, :, perm].reshape(n, c, H, W)
        out[split] = {"images": permuted, "labels": data[split]["labels"]}
    return out


def undo_permutation(weights, perm):
    """First-layer weights learned on permuted images, back on the original pixel layout:
    the input at permuted position j is the original pixel perm[j]."""
    inv = torch.argsort(perm)
    return weights.reshape(-1, 3, H * W)[:, :, inv].reshape(-1, 3 * H * W)


def neighbor_correlation(weights):
    """Mean Pearson correlation between each weight and its right neighbour (same channel):
    about 0 for spatially unstructured weights, high for smooth patterns."""
    w = weights.reshape(-1, 3, H, W)
    dims = (1, 2, 3)
    a, b = (v - v.mean(dim=dims, keepdim=True) for v in (w[..., :-1], w[..., 1:]))
    den = (a.pow(2).sum(dim=dims) * b.pow(2).sum(dim=dims)).sqrt()
    return ((a * b).sum(dim=dims) / den).mean().item()


def to_image(w):
    """A weight vector of size 3*64*64 as an (H, W, 3) image, min-max scaled to [0, 1]."""
    w = w.reshape(3, H, W)
    w = (w - w.min()) / (w.max() - w.min() + 1e-12)
    return w.permute(1, 2, 0).tolist()


def weights_figure(path, rows):
    """One row of images per (label, weight vectors, titles or None)."""
    ncols = max(len(ws) for _, ws, _ in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(1.15 * ncols + 0.5, 1.3 * len(rows) + 0.2),
                             squeeze=False)
    for r, (label, ws, titles) in enumerate(rows):
        for c, ax in enumerate(axes[r]):
            ax.axis("off")
            if c < len(ws):
                ax.imshow(to_image(ws[c]))
                if titles:
                    ax.set_title(titles[c], fontsize=6)
        axes[r, 0].text(-0.1, 0.5, label, transform=axes[r, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=6)
    save_figure(fig, path, dpi=200)


def shift_figure(path, curves):
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    for key, (_, _, _, label) in SHIFT_RUNS.items():
        y = 100 * curves[key]
        ax.errorbar(SHIFTS, y.mean(0).tolist(), yerr=y.std(0).tolist(), marker="o", ms=4,
                    capsize=3, label=label)
    ax.axhline(10, color="gray", ls=":", lw=0.8)  # chance level (10 balanced classes)
    ax.set(xlabel="shift of the test images (pixels)", ylabel="test accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true", help="2 epochs, to test the code")
    args = parser.parse_args()
    best = load_json(os.path.join("results", "q2_2", "best_config.json"))
    linear = dict(LINEAR)
    out = os.path.join("results", "q2_4")
    if args.quick:
        for cfg in (best, linear):
            cfg.update(epochs=2, patience=None)
        out = os.path.join("results", "q2_4_quick")
    os.makedirs(out, exist_ok=True)
    device = get_device()

    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    x_test = ImageDataset(data["test"]["images"], data["test"]["labels"], mean, std).images
    y_test = data["test"]["labels"]

    # (i) Train on the original images; evaluate on shifted test images.
    models, finals = {}, {}
    for name, cfg in (("linear", linear), ("mlp", best)):
        loaders = classification_loaders(data, cfg["batch_size"])
        models[name], finals[name] = train_seeds(name, cfg, loaders, args.seeds, device)
    curves = {key: torch.tensor([shift_curve(m, x_test, y_test, dim, mode)
                                 for m in models[model]], dtype=torch.float64)
              for key, (model, dim, mode, _) in SHIFT_RUNS.items()}

    # (ii) Retrain the MLP from scratch on permuted pixels. A permutation only moves pixels, so
    # the normalization statistics are unchanged.
    perm = torch.randperm(H * W, generator=torch.Generator().manual_seed(PERM_SEED))
    pdata = permute_data(data, perm)
    pmodels, pfinals = train_seeds("mlp, permuted pixels", best,
                                   classification_loaders(pdata, best["batch_size"]),
                                   args.seeds, device)

    # (0) First-layer weights of the first seed's models; 10 random MLP units.
    lin_w = models["linear"][0].first_layer.weight.detach().cpu()  # (10, 12288): one per class
    mlp_w = models["mlp"][0].first_layer.weight.detach().cpu()     # (hidden, 12288)
    perm_w = pmodels[0].first_layer.weight.detach().cpu()
    units = torch.randperm(mlp_w.shape[0], generator=torch.Generator().manual_seed(0))[:10]
    weights_figure(os.path.join(out, "weights"), [
        ("linear: class templates", list(lin_w), list(CLASSES)),
        ("MLP, original images", list(mlp_w[units]), None),
        ("MLP, permuted pixels (as is)", list(perm_w[units]), None),
        ("MLP, permuted: permutation undone", list(undo_permutation(perm_w[units], perm)), None),
    ])
    smooth = {"linear_templates": neighbor_correlation(lin_w),
              "mlp_original": neighbor_correlation(mlp_w),
              "mlp_permuted_as_is": neighbor_correlation(perm_w),
              "mlp_permuted_undone": neighbor_correlation(undo_permutation(perm_w, perm))}
    print("neighbour correlation of the first-layer weights:", smooth)

    # Outputs.
    runs = {"original pixels": finals["mlp"], "permuted pixels": pfinals}
    test_acc = {k: [r["test_acc"] for r in v] for k, v in runs.items()}
    paired = [p - o for p, o in zip(test_acc["permuted pixels"], test_acc["original pixels"])]
    shift_figure(os.path.join(out, "shift"), curves)
    write_table(os.path.join(out, "table_shift.tex"), "r c c c c",
                ["Shift (px)", "Linear", "MLP", "MLP circ.", "MLP vert."],
                [[str(s)] + [fmt_mean_std_tex(curves[key][:, j].tolist()) for key in SHIFT_RUNS]
                 for j, s in enumerate(SHIFTS)])
    write_table(os.path.join(out, "table_permutation.tex"), "l c c",
                ["MLP trained on", r"Val. acc. (\%)", r"Test acc. (\%)"],
                [[k, fmt_mean_std_tex([r["val_acc"] for r in v]), fmt_mean_std_tex(test_acc[k])]
                 for k, v in runs.items()])
    save_json({"mlp_config": best, "linear_config": linear, "seeds": args.seeds,
               "perm_seed": PERM_SEED, "shifts": SHIFTS,
               "shift_test_acc": {key: curve.tolist() for key, curve in curves.items()},
               "original": finals, "permuted": pfinals,
               "permuted_minus_original_test_acc": {"values": paired, "mean_std": mean_std(paired)},
               "first_layer_neighbor_correlation": smooth}, os.path.join(out, "results.json"))

    print("\nshift | " + " | ".join(SHIFT_RUNS))
    for j, s in enumerate(SHIFTS):
        print(f"{s:5d} | " + " | ".join(fmt_mean_std(curves[key][:, j].tolist())
                                        for key in SHIFT_RUNS))
    for k, accs in test_acc.items():
        print(f"MLP test acc, {k}: {fmt_mean_std(accs)}%")
    print(f"paired difference (permuted - original): {100 * mean_std(paired)[0]:+.2f} points")
    print(f"saved everything to {out}/")


if __name__ == "__main__":
    main()
