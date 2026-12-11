"""Q2.5: the existing CNN, trained with the Q2.2 protocol and tested as in Q2.4.

Original and fixed-permutation images, seeds 0/1/2. Model selection uses validation;
test is evaluated only after restoring the selected checkpoint. Completed runs are
saved individually and reused on restart. No pretrained weights are used.
Usage: python CNN.py [--seeds 0 1 2] [--condition all] [--threads 8]
       python CNN.py --report-only
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cnn_model import CNN, CNN_KWARGS
from common import (evaluate, fmt_mean_std_tex, load_json, mean_std, save_figure, save_json,
                    stack_histories, train_classifier, write_table)
from data import ImageDataset, channel_stats, image_loaders
from load_data import DEFAULT_ROOT, REVISION, load_coco_dominant10
from q2_4_inductive import PERM_SEED, SHIFTS, permute_data, shift_curve
from train import get_device

PROTOCOL_KEYS = ("optimizer", "lr", "weight_decay", "schedule", "batch_size", "epochs", "patience")
CONDITIONS = ("original", "permuted")
SHIFT_SETTINGS = {"horizontal": (-1, "zero"), "circular": (-1, "circular"),
                  "vertical": (-2, "zero")}


class ProgressLoader:
    """Print progress without changing the loader's batches or random-number draws."""

    def __init__(self, loader, label):
        self.loader, self.label, self.epoch = loader, label, 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        self.epoch += 1
        start = time.monotonic()
        for i, batch in enumerate(self.loader, 1):
            yield batch
            if i % 32 == 0:
                print(f"[{self.label}] epoch {self.epoch}, batch {i}/{len(self)} "
                      f"({time.monotonic() - start:.0f}s)", flush=True)


def build_cnn(config):
    return CNN(conv_channels=tuple(config["conv_channels"]), dropout=config["dropout"])


def configuration(project, quick=False):
    mlp = load_json(os.path.join(project, "results", "q2_2", "best_config.json"))
    config = {key: mlp[key] for key in PROTOCOL_KEYS}
    config.update(conv_channels=list(CNN_KWARGS["conv_channels"]), dropout=CNN_KWARGS["dropout"])
    if quick:
        config.update(epochs=2, patience=None)
    return config


def run_one(config, seed, condition, data, mean, std, args, device):
    """Train once, save the selected checkpoint, then evaluate test and perturbations."""
    label = f"{condition}, seed {seed}"
    checkpoint_path = os.path.join(args.checkpoint_dir, f"{condition}_seed{seed}.pt")
    metadata = {"config": config, "seed": seed, "condition": condition,
                "dataset_revision": REVISION, "perm_seed": PERM_SEED}
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["metadata"] != metadata:
            raise ValueError(f"checkpoint settings differ: {checkpoint_path}; use another directory")
        model = build_cnn(config).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        history = checkpoint["history"]
        print(f"[{label}] reusing completed training", flush=True)
    else:
        loaders = image_loaders(data, config["batch_size"], mean=mean, std=std)
        loaders = (ProgressLoader(loaders[0], label), loaders[1], loaders[2])
        model, history = train_classifier(config, seed, loaders, build_model=build_cnn,
                                           device=device, verbose=True)
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        torch.save({"metadata": metadata, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "history": history}, checkpoint_path + ".part")
        os.replace(checkpoint_path + ".part", checkpoint_path)

    loaders = image_loaders(data, config["batch_size"], mean=mean, std=std)
    val_loss, val_acc = evaluate(model, loaders[1])
    test_loss, test_acc = evaluate(model, loaders[2])
    run = {**metadata, "history": history, "val_loss": val_loss, "val_acc": val_acc,
           "test_loss": test_loss, "test_acc": test_acc, "best_epoch": history["best_epoch"],
           "num_parameters": sum(p.numel() for p in model.parameters()),
           "device": str(device), "torch_version": str(torch.__version__)}
    if condition == "original":
        x = ImageDataset(data["test"]["images"], data["test"]["labels"], mean, std).images
        y = data["test"]["labels"]
        run["shift_test_acc"] = {}
        for name, (dim, mode) in SHIFT_SETTINGS.items():
            run["shift_test_acc"][name] = shift_curve(model, x, y, dim, mode,
                                                      batch_size=config["batch_size"])
            print(f"[{label}] {name} shifts evaluated", flush=True)
    path = os.path.join(args.out, "runs", f"{condition}_seed{seed}.json")
    save_json(run, path + ".part")
    os.replace(path + ".part", path)
    print(f"[{label}] selected epoch {run['best_epoch']}, "
          f"validation {100 * val_acc:.2f}%, test {100 * test_acc:.2f}%", flush=True)


def report(out, project, seeds):
    """Generate every table/figure from saved runs; no training or checkpoint loading."""
    runs = {condition: [load_json(os.path.join(out, "runs", f"{condition}_seed{s}.json"))
                        for s in seeds] for condition in CONDITIONS}
    config = runs["original"][0]["config"]
    for condition, values in runs.items():
        assert all(r["config"] == config and r["condition"] == condition for r in values)
    linear = load_json(os.path.join(project, "results", "q2_1", "results.json"))
    mlp = load_json(os.path.join(project, "results", "q2_2", "results.json"))
    inductive = load_json(os.path.join(project, "results", "q2_4", "results.json"))
    assert all(config[key] == mlp["selected_config"][key] for key in PROTOCOL_KEYS)
    assert inductive["perm_seed"] == PERM_SEED and inductive["shifts"] == SHIFTS
    indices = [inductive["seeds"].index(seed) for seed in seeds]
    summary = {c: {key: mean_std([r[key] for r in values]) for key in ("val_acc", "test_acc")}
               for c, values in runs.items()}
    shifts = {key: [r["shift_test_acc"][key] for r in runs["original"]] for key in SHIFT_SETTINGS}
    paired = [p["test_acc"] - o["test_acc"]
              for p, o in zip(runs["permuted"], runs["original"])]
    save_json({"config": config, "seeds": seeds, "dataset_revision": REVISION,
               "perm_seed": PERM_SEED, "shifts": SHIFTS, "summary": summary, "runs": runs,
               "shift_test_acc": shifts, "permuted_minus_original": mean_std(paired),
               "baselines": {"linear": linear["test_acc"], "mlp": mlp["test_acc"]}},
              os.path.join(out, "results.json"))

    write_table(os.path.join(out, "table_results.tex"), "l r c",
                ["Model", "Parameters", r"Test accuracy (\%)"],
                [["Linear (Q2.1)", "122,890", fmt_mean_std_tex([linear["test_acc"][str(s)] for s in seeds])],
                 ["MLP (Q2.2)", f"{mlp['num_parameters']:,}", fmt_mean_std_tex([mlp["test_acc"][str(s)] for s in seeds])],
                 ["CNN", f"{runs['original'][0]['num_parameters']:,}",
                  fmt_mean_std_tex([r["test_acc"] for r in runs["original"]])]])
    write_table(os.path.join(out, "table_shift.tex"), "r c c c c c c",
                ["Shift (px)", "MLP horiz.", "CNN horiz.", "MLP vert.", "CNN vert.",
                 "MLP circ.", "CNN circ."],
                [[str(shift)] + [fmt_mean_std_tex([values[i][j] for i in range(len(seeds))])
                                 for values in ([inductive["shift_test_acc"]["mlp_h"][i] for i in indices],
                                                shifts["horizontal"],
                                                [inductive["shift_test_acc"]["mlp_v"][i] for i in indices],
                                                shifts["vertical"],
                                                [inductive["shift_test_acc"]["mlp_h_circ"][i] for i in indices],
                                                shifts["circular"])]
                 for j, shift in enumerate(SHIFTS)])
    mlp_original = {r["seed"]: r["test_acc"] for r in inductive["original"]["mlp"]}
    mlp_permuted = {r["seed"]: r["test_acc"] for r in inductive["permuted"]}
    write_table(os.path.join(out, "table_permutation.tex"), "l c c c",
                ["Model", r"Original test (\%)", r"Permuted test (\%)", r"Paired $\Delta$ (pp)"],
                [["MLP", fmt_mean_std_tex([mlp_original[s] for s in seeds]),
                  fmt_mean_std_tex([mlp_permuted[s] for s in seeds]),
                  fmt_mean_std_tex([mlp_permuted[s] - mlp_original[s] for s in seeds])],
                 ["CNN", fmt_mean_std_tex([r["test_acc"] for r in runs["original"]]),
                  fmt_mean_std_tex([r["test_acc"] for r in runs["permuted"]]), fmt_mean_std_tex(paired)]])

    histories = [r["history"] for r in runs["original"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for key, label in (("train_loss", "train (running, dropout on)"), ("val_loss", "validation")):
        values = stack_histories(histories, key)
        epochs = list(range(1, values.shape[1] + 1))
        axes[0].plot(epochs, values.mean(0).tolist(), label=label)
    val = stack_histories(histories, "val_score") * 100
    axes[1].plot(list(range(1, val.shape[1] + 1)), val.mean(0).tolist(), label="validation")
    for ax, ylabel in zip(axes, ("cross-entropy loss", "accuracy (%)")):
        ax.set(xlabel="epoch", ylabel=ylabel)
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out, "curves"))

    fig, axes = plt.subplots(1, 3, figsize=(11, 3))
    for ax, (key, baseline) in zip(axes, (("horizontal", "mlp_h"), ("vertical", "mlp_v"),
                                         ("circular", "mlp_h_circ"))):
        for values, label in (([inductive["shift_test_acc"][baseline][i] for i in indices], "MLP"),
                              (shifts[key], "CNN")):
            t = torch.tensor(values, dtype=torch.float64) * 100
            error = t.std(0) if len(seeds) > 1 else torch.zeros(t.shape[1])
            ax.errorbar(SHIFTS, t.mean(0).tolist(), yerr=error.tolist(), marker="o", ms=3,
                        capsize=2, label=label)
        ax.set(title=key, xlabel="shift (pixels)", ylabel="test accuracy (%)")
        ax.grid(alpha=.3); ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out, "shift"))
    print("Final original/permuted accuracy:", summary, flush=True)
    print(f"saved report files to {out}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--quick", action="store_true", help="two epochs in separate directories")
    parser.add_argument("--data-root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.threads < 1 or len(args.seeds) != len(set(args.seeds)):
        parser.error("threads must be positive and seeds must be distinct")
    if args.quick and args.report_only:
        parser.error("quick runs are for checking execution, not final reporting")
    torch.set_num_threads(args.threads)
    project = os.path.dirname(os.path.abspath(__file__))
    suffix = "q2_5_quick" if args.quick else "q2_5"
    args.out = args.out or os.path.join(project, "results", suffix)
    args.checkpoint_dir = args.checkpoint_dir or os.path.join(project, "checkpoints", suffix)
    if args.report_only:
        report(args.out, project, args.seeds)
        return
    config = configuration(project, args.quick)
    data = load_coco_dominant10(args.data_root)
    mean, std = channel_stats(data["train"]["images"])
    permutation = torch.randperm(64 * 64, generator=torch.Generator().manual_seed(PERM_SEED))
    device = get_device()
    print(f"device: {device} | threads: {args.threads} | config: {config}", flush=True)
    for condition in (CONDITIONS if args.condition == "all" else (args.condition,)):
        selected_data = permute_data(data, permutation) if condition == "permuted" else data
        for seed in args.seeds:
            run_one(config, seed, condition, selected_data, mean, std, args, device)
    if not args.quick and args.condition == "all":
        report(args.out, project, args.seeds)


if __name__ == "__main__":
    main()
