"""Q2.1: data statistics and a linear baseline.

Reports the number of examples per split, the class distribution and the per-channel
normalization statistics (computed on the training set only). Then trains a linear classifier
(an MLP with no hidden layer, i.e. multinomial logistic regression) with mini-batch SGD and the
provided training loop, for each learning rate in LRS and each seed. The training loop restores
the epoch with the best validation accuracy. The learning rate is chosen by mean validation
accuracy, and only the models of that learning rate are evaluated on the test set.

Writes best_config.json, results.json, table_data.tex, table_norm.tex, table_lr.tex,
table_results.tex and curves.* to results/q2_1/.
Usage: python q2_1_linear.py
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import torch

from common import (classification_loaders, evaluate, fmt_mean_std, fmt_mean_std_tex, mean_std,
                    save_figure, save_json, stack_histories, train_classifier, write_table)
from data import channel_stats
from load_data import CLASSES, SPLITS, load_coco_dominant10
from train import get_device

# Linear model trained with plain mini-batch SGD for a fixed number of epochs (no early stopping);
# the learning rate is chosen from LRS on the validation set.
CONFIG = {"hidden_sizes": [], "activation": "relu", "dropout": 0.0, "optimizer": "sgd",
          "lr": None, "momentum": 0.0, "weight_decay": 0.0, "schedule": "constant",
          "batch_size": 64, "epochs": 20, "patience": None}
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]


def data_statistics(data):
    """Split sizes, class counts per split, and per-channel mean/std of the training images."""
    mean, std = channel_stats(data["train"]["images"])
    return {"split_sizes": {s: len(data[s]["labels"]) for s in SPLITS},
            "class_counts": {s: torch.bincount(data[s]["labels"], minlength=len(CLASSES)).tolist()
                             for s in SPLITS},
            "channel_mean": mean.tolist(), "channel_std": std.tolist()}


def plot_curves(histories, path, title):
    """Training loss and validation accuracy per epoch, mean ± std over seeds.
    The dotted lines mark the best-validation epoch of each seed."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, key, ylabel, scale in ((axes[0], "train_loss", "training loss (cross-entropy)", 1),
                                   (axes[1], "val_score", "validation accuracy (%)", 100)):
        y = scale * stack_histories(histories, key)
        epochs = list(range(1, y.shape[1] + 1))
        m, s = y.mean(0), y.std(0)
        ax.plot(epochs, m.tolist(), color="C0")
        ax.fill_between(epochs, (m - s).tolist(), (m + s).tolist(), color="C0", alpha=0.2)
        for h in histories:
            ax.axvline(h["best_epoch"], color="gray", ls=":", lw=0.8)
        ax.set(xlabel="epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    out = os.path.join("results", "q2_1")
    os.makedirs(out, exist_ok=True)

    data = load_coco_dominant10()
    stats = data_statistics(data)
    print("examples per split:", stats["split_sizes"])
    for split in SPLITS:
        print(f"class counts ({split}):", dict(zip(CLASSES, stats["class_counts"][split])))
    print("channel mean (R, G, B):", [round(v, 4) for v in stats["channel_mean"]])
    print("channel std  (R, G, B):", [round(v, 4) for v in stats["channel_std"]])

    loaders = classification_loaders(data, CONFIG["batch_size"])
    device = get_device()
    runs = {}  # lr -> list of (model, history), one per seed
    for lr in LRS:
        runs[lr] = [train_classifier(dict(CONFIG, lr=lr), seed, loaders, device=device)
                    for seed in args.seeds]
        val = [h["val_acc_best"] for _, h in runs[lr]]
        print(f"lr {lr:g}: val {fmt_mean_std(val)}% (best epochs "
              f"{[h['best_epoch'] for _, h in runs[lr]]})", flush=True)
    val_by_lr = {lr: [h["val_acc_best"] for _, h in runs[lr]] for lr in LRS}
    best_lr = max(LRS, key=lambda lr: mean_std(val_by_lr[lr])[0])
    config = dict(CONFIG, lr=best_lr)
    save_json(config, os.path.join(out, "best_config.json"))  # read by Q2.4
    print(f"selected lr: {best_lr:g}")

    # Test set: only the models of the selected learning rate (restored best-validation epochs).
    histories = []
    for seed, (model, h) in zip(args.seeds, runs[best_lr]):
        _, h["test_acc"] = evaluate(model, loaders[2])
        histories.append(h)
        print(f"seed {seed}: best epoch {h['best_epoch']}/{h['epochs_run']}, "
              f"val {100 * h['val_acc_best']:.2f}%, test {100 * h['test_acc']:.2f}%")

    val = [h["val_acc_best"] for h in histories]
    test = [h["test_acc"] for h in histories]
    num_params = histories[0]["num_parameters"]
    print(f"\nLinear ({num_params:,} parameters): val {fmt_mean_std(val)}%, "
          f"test {fmt_mean_std(test)}%")

    seed_keys = [str(s) for s in args.seeds]
    save_json({"config": dict(config, num_parameters=num_params),  # read by Q2.2
               "data": stats,
               "lr_search": {f"{lr:g}": val_by_lr[lr] for lr in LRS},
               "seeds": args.seeds,
               "val_acc": dict(zip(seed_keys, val)),
               "test_acc": dict(zip(seed_keys, test)),
               "val_acc_mean_std": mean_std(val),
               "test_acc_mean_std": mean_std(test),
               "best_epochs": [h["best_epoch"] for h in histories],
               "histories": {k: {key: h[key] for key in ("train_loss", "val_score", "best_epoch")}
                             for k, h in zip(seed_keys, histories)}},
              os.path.join(out, "results.json"))

    counts = stats["class_counts"]
    write_table(os.path.join(out, "table_data.tex"), "l r r r",
                ["Class", "Train", "Validation", "Test"],
                [[name] + [str(counts[s][c]) for s in SPLITS] for c, name in enumerate(CLASSES)]
                + [["Total"] + [str(stats["split_sizes"][s]) for s in SPLITS]])
    write_table(os.path.join(out, "table_norm.tex"), "l c c c", ["", "R", "G", "B"],
                [[name] + [f"{v:.4f}" for v in stats[key]]
                 for name, key in (("Mean", "channel_mean"), ("Std", "channel_std"))])
    write_table(os.path.join(out, "table_lr.tex"), "l c", ["Learning rate", r"Val. acc. (\%)"],
                [[f"{lr:g}" + (r" $\star$" if lr == best_lr else ""),
                  fmt_mean_std_tex(val_by_lr[lr])] for lr in LRS])
    write_table(os.path.join(out, "table_results.tex"), "l r c c",
                ["Model", "Parameters", r"Val. acc. (\%)", r"Test acc. (\%)"],
                [["Linear", f"{num_params:,}", fmt_mean_std_tex(val), fmt_mean_std_tex(test)]])
    plot_curves(histories, os.path.join(out, "curves"),
                f"Linear model (SGD, lr {best_lr:g}, batch {CONFIG['batch_size']}): "
                f"mean ± std over seeds {args.seeds}")
    print(f"saved everything to {out}/")


if __name__ == "__main__":
    main()
