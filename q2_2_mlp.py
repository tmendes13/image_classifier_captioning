"""Q2.2: tune an MLP on the validation set and compare it with the linear baseline (Q2.1).

The search always selects by validation accuracy (of the best epoch, restored by early stopping);
ties go to the model with fewer parameters.
  1. depth x width, seed 0, with lr 3e-4 and dropout 0.2;
  2. learning rate x dropout for the best architecture, seed 0;
  3. the 3 best configurations of stages 1-2, again with every seed (mean over seeds);
  4. constant vs cosine learning-rate schedule for the stage-3 winner, every seed.
The selected configuration is then retrained per seed to record the learning curves, and only
then is the test set used.

Writes best_config.json, results.json, table_*.tex, search.* and curves.* to results/q2_2/.
Usage: python q2_2_mlp.py [--quick]      (--quick: tiny grid and 2 epochs, to check the code)
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from common import (classification_loaders, evaluate, fmt_mean_std, fmt_mean_std_tex, load_json,
                    mean_std, save_figure, save_json, stack_histories, train_classifier,
                    train_eval_loader, write_table)
from load_data import load_coco_dominant10
from train import get_device

# Starting point of the search (stage 1 changes only the architecture).
BASE = {"hidden_sizes": None, "activation": "relu", "dropout": 0.2, "optimizer": "adam",
        "lr": 3e-4, "weight_decay": 0.0, "schedule": "constant", "batch_size": 64,
        "epochs": 30, "patience": 6}
GRID = {"depths": [1, 2, 3], "widths": [256, 512, 1024], "lrs": [1e-4, 3e-4, 1e-3],
        "dropouts": [0.0, 0.2, 0.5], "top_k": 3}
QUICK_GRID = {"depths": [1, 2], "widths": [64], "lrs": [1e-3], "dropouts": [0.0, 0.2], "top_k": 2}


def describe(config):
    """Short description for the console, e.g. '2x512, dropout 0.5, lr 0.0003'."""
    hs = config["hidden_sizes"]
    text = f"{len(hs)}x{hs[0]}, dropout {config['dropout']:g}, lr {config['lr']:g}"
    return text + (", cosine" if config["schedule"] == "cosine" else "")


def arch_tex(config):
    """Architecture for the LaTeX tables, e.g. $2\\times512$."""
    hs = config["hidden_sizes"]
    return rf"${len(hs)}\times{hs[0]}$"


class Search:
    """Train each (configuration, seed) once and keep the result. The same configuration can
    appear in more than one stage; it is trained only the first time."""

    def __init__(self, loaders, device):
        self.loaders, self.device, self.runs = loaders, device, {}

    @staticmethod
    def key(config, seed):
        return json.dumps(config, sort_keys=True), seed

    def __call__(self, config, seed, stage):
        key = self.key(config, seed)
        if key not in self.runs:
            _, history = train_classifier(config, seed, self.loaders, device=self.device)
            self.runs[key] = {"config": config, "seed": seed, "history": history,
                              "val_acc_best": history["val_acc_best"],
                              "best_epoch": history["best_epoch"],
                              "num_parameters": history["num_parameters"]}
        run = self.runs[key]
        print(f"  [{stage}] {describe(config)}, seed {seed}: val {100 * run['val_acc_best']:.2f}%, "
              f"epoch {run['best_epoch']}/{run['history']['epochs_run']}", flush=True)
        return run


def summarize(runs):
    """Validation accuracies of one configuration over the seeds."""
    vals = [r["val_acc_best"] for r in runs]
    m, s = mean_std(vals)
    return {"config": runs[0]["config"], "seeds": [r["seed"] for r in runs], "val_accs": vals,
            "val_mean": m, "val_std": s, "best_epochs": [r["best_epoch"] for r in runs],
            "num_parameters": runs[0]["num_parameters"]}


def pick_best(summaries):
    """Highest mean validation accuracy; ties -> fewer parameters."""
    return max(summaries, key=lambda s: (s["val_mean"], -s["num_parameters"]))


def heatmap(ax, values, row_labels, col_labels, title, xlabel, ylabel):
    """Validation accuracy (%) of a 2-D grid, with the value written in each cell."""
    pct = [[100 * v for v in row] for row in values]
    im = ax.imshow(pct, cmap="viridis")
    middle = (max(map(max, pct)) + min(map(min, pct))) / 2
    for i, row in enumerate(pct):
        for j, v in enumerate(row):  # dark text on bright cells, white text on dark cells
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                    color="black" if v > middle else "white")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="val. acc. (%)")


def plot_curves(histories, path, title):
    """Learning curves, mean ± std over seeds, up to the last epoch shared by all runs.
    The dotted lines mark the best-validation epoch of each seed."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    series = [(axes[0], "train_loss", "train (mini-batch average, dropout on)", "C0", "--", 1),
              (axes[0], "train_eval_loss", "train (eval mode)", "C0", "-", 1),
              (axes[0], "val_loss", "validation", "C1", "-", 1),
              (axes[1], "train_eval_acc", "train (eval mode)", "C0", "-", 100),
              (axes[1], "val_score", "validation", "C1", "-", 100)]
    for ax, key, label, color, style, scale in series:
        y = scale * stack_histories(histories, key)
        epochs = list(range(1, y.shape[1] + 1))
        m, s = y.mean(0), y.std(0)
        ax.plot(epochs, m.tolist(), color=color, ls=style, label=label)
        ax.fill_between(epochs, (m - s).tolist(), (m + s).tolist(), color=color, alpha=0.2)
    for h in histories:
        for ax in axes:
            ax.axvline(h["best_epoch"], color="gray", ls=":", lw=0.8)
    axes[0].set_ylabel("cross-entropy loss")
    axes[1].set_ylabel("accuracy (%)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    save_figure(fig, path)


def compare_with_linear(seeds, test):
    """Test-accuracy gain over the linear baseline, paired by seed (None without Q2.1 results)."""
    path = os.path.join("results", "q2_1", "results.json")
    keys = [str(s) for s in seeds]
    if not os.path.exists(path):
        print("Linear comparison skipped: run Q2.1 first.")
        return None
    linear = load_json(path)
    lin_val = [linear["val_acc"][k] for k in keys]
    lin_test = [linear["test_acc"][k] for k in keys]
    gains = {k: 100 * (t - b) for k, t, b in zip(keys, test, lin_test)}
    mean_gain = 100 * (mean_std(test)[0] - mean_std(lin_test)[0])
    print(f"Linear: val {fmt_mean_std(lin_val)}%, test {fmt_mean_std(lin_test)}%")
    for k, gain in gains.items():
        print(f"  seed {k}: test gain {gain:+.1f} points")
    print(f"Mean paired test gain: {mean_gain:+.1f} points")
    return {"linear_val_acc": lin_val, "linear_test_acc": lin_test,
            "linear_num_parameters": linear["config"]["num_parameters"],
            "test_gain_points_by_seed": gains, "test_gain_points": mean_gain}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true", help="tiny grid and 2 epochs")
    args = parser.parse_args()
    grid, out = GRID, os.path.join("results", "q2_2")
    if args.quick:
        grid, out = QUICK_GRID, os.path.join("results", "q2_2_quick")
        BASE.update(epochs=2, patience=1)
    os.makedirs(out, exist_ok=True)

    data = load_coco_dominant10()
    loaders = classification_loaders(data, BASE["batch_size"])
    search = Search(loaders, get_device())
    seed0 = args.seeds[0]

    print(f"\n== Stage 1: depth and width (seed {seed0}) ==")
    stage1 = {(d, w): search(dict(BASE, hidden_sizes=[w] * d), seed0, "stage1")
              for d in grid["depths"] for w in grid["widths"]}
    depth, width = max(stage1, key=lambda k: (stage1[k]["val_acc_best"],
                                              -stage1[k]["num_parameters"]))
    arch = [width] * depth
    print(f"best architecture: {depth} hidden layer(s) of {width}")

    print(f"\n== Stage 2: lr and dropout ({arch}, seed {seed0}) ==")
    stage2 = {(lr, p): search(dict(BASE, hidden_sizes=arch, lr=lr, dropout=p), seed0, "stage2")
              for lr in grid["lrs"] for p in grid["dropouts"]}

    # Stage 3. The stage-1 winner reappears in stage 2 (lr 3e-4, dropout 0.2): count it once.
    candidates = {Search.key(r["config"], seed0): r for r in [*stage1.values(), *stage2.values()]}
    top = sorted(candidates.values(),
                 key=lambda r: (-r["val_acc_best"], r["num_parameters"]))[:grid["top_k"]]
    print(f"\n== Stage 3: top {len(top)} configurations of stages 1-2, seeds {args.seeds} ==")
    stage3 = [summarize([search(r["config"], s, "stage3") for s in args.seeds]) for r in top]
    winner3 = pick_best(stage3)

    print(f"\n== Stage 4: schedule ({describe(winner3['config'])}) ==")
    stage4 = summarize([search(dict(winner3["config"], schedule="cosine"), s, "stage4")
                        for s in args.seeds])
    selected = pick_best([winner3, stage4])
    for s in stage3 + [stage4]:
        print(f"  {describe(s['config']):<38} val acc {fmt_mean_std(s['val_accs'], digits=2)}%"
              f"{'   <- selected' if s is selected else ''}")
    best_config = selected["config"]
    save_json(best_config, os.path.join(out, "best_config.json"))  # read by Q2.3 and Q2.4

    # Final runs: the search runs again, now also measuring the training set (for the curves).
    # The test set is used only here, after the configuration is fixed.
    print(f"\n== Final runs: {describe(best_config)}, seeds {args.seeds} ==")
    train_eval = train_eval_loader(data)
    finals = []
    for seed in args.seeds:
        model, h = train_classifier(best_config, seed, loaders, train_eval=train_eval,
                                    device=search.device)
        _, h["test_acc"] = evaluate(model, loaders[2])
        searched = search.runs[Search.key(best_config, seed)]["history"]
        h["same_as_search"] = all(h[k] == searched[k] for k in ("train_loss", "val_score",
                                                                 "val_loss", "best_epoch"))
        finals.append(h)
        print(f"  seed {seed}: best epoch {h['best_epoch']}/{h['epochs_run']}, "
              f"val {100 * h['val_acc_best']:.2f}%, test {100 * h['test_acc']:.2f}%, "
              f"same curves as the search run: {h['same_as_search']}")

    val = [h["val_acc_best"] for h in finals]
    test = [h["test_acc"] for h in finals]
    num_params = finals[0]["num_parameters"]
    print(f"\nMLP: val {fmt_mean_std(val)}%, test {fmt_mean_std(test)}%")
    comparison = compare_with_linear(args.seeds, test)

    seed_keys = [str(s) for s in args.seeds]
    save_json({
        "stage1": [{"depth": d, "width": w, "val_acc": r["val_acc_best"],
                    "best_epoch": r["best_epoch"], "num_parameters": r["num_parameters"]}
                   for (d, w), r in stage1.items()],
        "stage2": [{"lr": lr, "dropout": p, "val_acc": r["val_acc_best"],
                    "best_epoch": r["best_epoch"]} for (lr, p), r in stage2.items()],
        "stage3": stage3,
        "stage4_cosine": stage4,
        "selected_config": best_config,
        "num_parameters": num_params,
        "seeds": args.seeds,
        "val_acc": dict(zip(seed_keys, val)),
        "test_acc": dict(zip(seed_keys, test)),  # read by Q2.4
        "val_acc_mean_std": mean_std(val),
        "test_acc_mean_std": mean_std(test),
        "best_epochs": [h["best_epoch"] for h in finals],
        "final_runs_same_as_search": all(h["same_as_search"] for h in finals),
        "comparison_with_linear": comparison,
        "histories": {k: {key: h[key] for key in ("train_loss", "train_eval_loss",
                                                  "train_eval_acc", "val_loss", "val_score",
                                                  "best_epoch")}
                      for k, h in zip(seed_keys, finals)},
    }, os.path.join(out, "results.json"))

    write_table(os.path.join(out, "table_search_arch.tex"), "l " + "c" * len(grid["widths"]),
                [r"Depth $\backslash$ width", *map(str, grid["widths"])],
                [[str(d)] + [f"{100 * stage1[(d, w)]['val_acc_best']:.1f}" for w in grid["widths"]]
                 for d in grid["depths"]])
    write_table(os.path.join(out, "table_search_lr_dropout.tex"),
                "l " + "c" * len(grid["dropouts"]),
                [r"lr $\backslash$ dropout", *(f"{p:g}" for p in grid["dropouts"])],
                [[f"{lr:g}"] + [f"{100 * stage2[(lr, p)]['val_acc_best']:.1f}"
                                for p in grid["dropouts"]] for lr in grid["lrs"]])
    write_table(os.path.join(out, "table_confirm.tex"), "@{}l r r l c l@{}",
                ["Arch.", "Dropout", "LR", "Schedule", r"Val. acc. (\%)", "Best epochs"],
                [[arch_tex(s["config"]) + (r" $\star$" if s is selected else ""),
                  f"{s['config']['dropout']:g}", f"{s['config']['lr']:g}", s["config"]["schedule"],
                  fmt_mean_std_tex(s["val_accs"]), ", ".join(map(str, s["best_epochs"]))]
                 for s in stage3 + [stage4]])
    rows = [[f"MLP ({arch_tex(best_config)})", f"{num_params:,}", fmt_mean_std_tex(val),
             fmt_mean_std_tex(test)]]
    if comparison is not None:
        rows.insert(0, ["Linear (Q2.1)", f"{comparison['linear_num_parameters']:,}",
                        fmt_mean_std_tex(comparison["linear_val_acc"]),
                        fmt_mean_std_tex(comparison["linear_test_acc"])])
    write_table(os.path.join(out, "table_results.tex"), "l r c c",
                ["Model", "Parameters", r"Val. acc. (\%)", r"Test acc. (\%)"], rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    heatmap(axes[0], [[stage1[(d, w)]["val_acc_best"] for w in grid["widths"]]
                      for d in grid["depths"]], grid["depths"], grid["widths"],
            f"Stage 1 (lr {BASE['lr']:g}, dropout {BASE['dropout']:g}, seed {seed0})",
            "width", "depth")
    heatmap(axes[1], [[stage2[(lr, p)]["val_acc_best"] for p in grid["dropouts"]]
                      for lr in grid["lrs"]], [f"{lr:g}" for lr in grid["lrs"]],
            [f"{p:g}" for p in grid["dropouts"]], f"Stage 2 ({depth}x{width}, seed {seed0})",
            "dropout", "learning rate")
    save_figure(fig, os.path.join(out, "search"))
    plot_curves(finals, os.path.join(out, "curves"),
                f"MLP {describe(best_config)}: mean ± std over seeds {args.seeds}")
    print(f"\nsaved everything to {out}/")


if __name__ == "__main__":
    main()
