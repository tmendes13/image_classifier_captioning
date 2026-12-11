"""Q3.3: classifier pretraining and captioner analysis in one file.

The original training, probe, metrics and output calculations are unchanged.
Stages:
  --stage pretrain   train classification encoders and save their checkpoints
  --stage analysis   compare the four captioners (default; requires pretraining)
  --stage all        run pretraining followed by analysis
Usage: python q3_3_analysis.py [--stage all] [--seeds 0 1 2] [--pool 4] [--quick]
"""

import argparse
import copy
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from captioning import caption_data, references, train_captioner
from cnn_model import (CNN, CNN_CONFIG, CNN_KWARGS, build_cnn, checkpoint_path, results_dir)
from common import (build_mlp, classification_loaders, evaluate, load_json, mean_std,
                    save_figure, save_json, train_classifier, train_eval_loader, write_table)
from load_data import load_coco_dominant10
from q3_2_captioner import CONFIG, LRS, SPLITS, evaluate_split
from train import count_parameters, get_device, set_seed

NAMES = ["mlp_joint", "mlp_frozen", "cnn_joint", "cnn_frozen"]
LABELS = {"mlp_joint": "MLP, joint", "mlp_frozen": "MLP, frozen",
          "cnn_joint": "CNN, joint", "cnn_frozen": "CNN, frozen"}


class Frozen(nn.Module):
    """Wraps a pretrained encoder: no gradients, and always in eval mode, even when the
    captioner is in train mode (train() of the skeleton loop calls model.train() every epoch)."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        for p in encoder.parameters():
            p.requires_grad_(False)
        encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        with torch.no_grad():
            return self.encoder(x)


def _state(path):
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def cnn_head(cnn, pool):
    """CNN features, average-pooled to pool x pool and flattened: image -> 128 * pool^2 vector.
    (Pooling keeps the layer that feeds the GRU at about 1M instead of 17M parameters.)"""
    return nn.Sequential(cnn.features, nn.AdaptiveAvgPool2d(pool), nn.Flatten())


def make_encoder_factory(name, seed, mlp_config, pool, quick):
    kind, mode = name.split("_")
    dim = mlp_config["hidden_sizes"][-1] if kind == "mlp" else CNN_KWARGS["conv_channels"][-1] * pool ** 2

    def factory():
        if kind == "mlp":
            net = build_mlp(mlp_config)
            if mode == "frozen":
                net.load_state_dict(_state(checkpoint_path("mlp", seed, quick)))
            encoder = net.net[:-1]              # without the output layer
        else:
            net = CNN(**CNN_KWARGS)
            if mode == "frozen":
                net.load_state_dict(_state(checkpoint_path("cnn", seed, quick)))
            encoder = cnn_head(net, pool)
        return (Frozen(encoder) if mode == "frozen" else encoder), dim
    return factory


# ----------------------------------------------------------------------------- linear probe
@torch.no_grad()
def extract(encoder, loader, device):
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def probe_accuracy(model, data, seed, device, epochs=30):
    """Linear classifier on the (standardized) encoder features, trained on the training set; the
    epoch is chosen on validation accuracy. Returns (validation, test) accuracy of that epoch."""
    model.eval()
    _, val_loader, test_loader = classification_loaders(data, 256)
    (ftr, ytr), (fva, yva), (fte, yte) = [extract(model.encoder, loader, device) for loader in
                                          (train_eval_loader(data), val_loader, test_loader)]
    m, s = ftr.mean(0), ftr.std(0) + 1e-6
    ftr, fva, fte = [(f - m) / s for f in (ftr, fva, fte)]
    set_seed(seed)
    probe = nn.Linear(ftr.shape[1], 10)
    opt = torch.optim.Adam(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    best_val, best_state = -1.0, None
    for _ in range(epochs):
        order = torch.randperm(len(ytr))
        for i in range(0, len(ytr), 256):
            idx = order[i:i + 256]
            loss = F.cross_entropy(probe(ftr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = (probe(fva).argmax(1) == yva).double().mean().item()
        if val > best_val:  # keep the probe of the best validation epoch
            best_val, best_state = val, copy.deepcopy(probe.state_dict())
    probe.load_state_dict(best_state)
    with torch.no_grad():  # the test set is used once, for the selected probe
        test = (probe(fte).argmax(1) == yte).double().mean().item()
    return best_val, test


# ----------------------------------------------------------------------------- statistics
def rank(values):
    """Ranks 0..n-1; tied values all get the mean of their ranks."""
    v = torch.tensor(values, dtype=torch.float64)
    position = v.argsort().argsort().double()  # ties end up in consecutive positions
    return torch.stack([position[v == value].mean() for value in v])


def spearman(x, y):
    """Spearman rank correlation: the Pearson correlation of the ranks."""
    rx, ry = rank(x), rank(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return ((rx * ry).sum() / (rx.pow(2).sum() * ry.pow(2).sum()).sqrt()).item()


def run_pretraining(args):
    mlp_config = load_json(os.path.join("results", "q2_2", "best_config.json"))
    cnn_config = dict(CNN_CONFIG)
    if args.quick:
        for cfg in (mlp_config, cnn_config):
            cfg.update(epochs=2, patience=None)
    device = get_device()
    data = load_coco_dominant10()
    results = {}
    for kind, cfg, build in (("mlp", mlp_config, build_mlp), ("cnn", cnn_config, build_cnn)):
        loaders = classification_loaders(data, cfg["batch_size"])
        results[kind] = {"config": cfg, "seeds": {}}
        for seed in args.seeds:
            model, h = train_classifier(cfg, seed, loaders, build_model=build, device=device)
            _, test_acc = evaluate(model, loaders[2])
            path = checkpoint_path(kind, seed, args.quick)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "config": cfg}, path)
            results[kind]["seeds"][str(seed)] = {"val_acc": h["val_acc_best"], "test_acc": test_acc,
                                                 "best_epoch": h["best_epoch"],
                                                 "num_parameters": h["num_parameters"]}
            print(f"[{kind}, seed {seed}] val {100 * h['val_acc_best']:.2f}%, "
                  f"test {100 * test_acc:.2f}% (best epoch {h['best_epoch']}/{h['epochs_run']})",
                  flush=True)
    save_json(results, os.path.join(results_dir(args.quick), "classifiers.json"))
    print("saved", os.path.join(results_dir(args.quick), "classifiers.json"))


def run_analysis(args):
    assert len(set(args.seeds)) == len(args.seeds), "repeated seeds"
    out = results_dir(args.quick)
    os.makedirs(out, exist_ok=True)
    device = get_device()

    data = load_coco_dominant10()
    vocab, captions, images = caption_data(data, CONFIG["batch_size"])
    refs = {s: references(data[s]["captions"]) for s in SPLITS}
    labels = {s: data[s]["labels"].tolist() for s in SPLITS}
    mlp_config = load_json(os.path.join("results", "q2_2", "best_config.json"))
    classifiers = load_json(os.path.join(out, "classifiers.json"))
    base = dict(CONFIG, epochs=2 if args.quick else CONFIG["epochs"])

    runs = {name: {} for name in NAMES}
    for name in NAMES:
        factory = lambda seed: make_encoder_factory(name, seed, mlp_config, args.pool, args.quick)
        # Learning rate: lowest validation loss on the first seed (same protocol as Q3.2).
        search = {}
        for lr in LRS:
            print(f"--- {name}: learning rate {lr}, seed {args.seeds[0]}", flush=True)
            search[lr] = train_captioner(dict(base, lr=lr), args.seeds[0], factory(args.seeds[0]),
                                         vocab, captions, verbose=False)
        lr = min(LRS, key=lambda v: min(search[v][1]["val_loss"]))
        print(f"{name}: selected learning rate {lr}", flush=True)
        for seed in args.seeds:
            if seed == args.seeds[0]:
                model, history = search[lr]
            else:
                model, history = train_captioner(dict(base, lr=lr), seed, factory(seed), vocab,
                                                 captions, verbose=False)
            run = {"lr": lr, "best_epoch": history["best_epoch"],
                   "trainable_parameters": count_parameters(model),
                   "total_parameters": sum(p.numel() for p in model.parameters())}
            for split in SPLITS:
                run[split], _ = evaluate_split(model, split, vocab, captions, images, refs, labels)
            run["probe_val_acc"], run["probe_test_acc"] = probe_accuracy(model, data, seed, device)
            kind = name.split("_")[0]
            run["classifier"] = (classifiers[kind]["seeds"][str(seed)] if name.endswith("frozen")
                                 else None)
            runs[name][seed] = run
            print(f"{name}, seed {seed}: test BLEU-4 {run['test']['bleu4']:.2f}, class mention "
                  f"{100 * run['test']['class_mention']:.1f}%, probe test acc "
                  f"{100 * run['probe_test_acc']:.1f}%", flush=True)

    # ---- summaries over seeds ----
    def collect(name, getter):
        return mean_std([getter(runs[name][s]) for s in args.seeds])
    pm = lambda pair, scale, digits: f"{scale * pair[0]:.{digits}f} $\\pm$ {scale * pair[1]:.{digits}f}"
    summary = {name: {
        "trainable_parameters": runs[name][args.seeds[0]]["trainable_parameters"],
        "total_parameters": runs[name][args.seeds[0]]["total_parameters"],
        **{f"{split}_{metric}": collect(name, lambda r, s=split, m=metric: r[s][m])
           for split in SPLITS for metric in ("loss", "perplexity", "bleu4", "class_mention",
                                              "avg_length", "distinct1", "distinct2")},
        "probe_test_acc": collect(name, lambda r: r["probe_test_acc"]),
        "classifier_test_acc": (collect(name, lambda r: r["classifier"]["test_acc"])
                                if name.endswith("frozen") else None)} for name in NAMES}

    write_table(os.path.join(out, "table_captioning.tex"), "l r r c c c c",
                ["Captioner", "Trainable", "Total", "Val. BLEU-4", "Test loss", "Test ppl.",
                 "Test BLEU-4"],
                [[LABELS[n], f"{summary[n]['trainable_parameters']:,}",
                  f"{summary[n]['total_parameters']:,}", pm(summary[n]["validation_bleu4"], 1, 2),
                  pm(summary[n]["test_loss"], 1, 3), pm(summary[n]["test_perplexity"], 1, 2),
                  pm(summary[n]["test_bleu4"], 1, 2)] for n in NAMES])
    write_table(os.path.join(out, "table_class_mention.tex"), "l c c c",
                ["Captioner", r"Classifier acc. (\%)", r"Probe acc. (\%)",
                 r"Class mention (\%)"],
                [[LABELS[n],
                  pm(summary[n]["classifier_test_acc"], 100, 1) if summary[n]["classifier_test_acc"]
                  else "--", pm(summary[n]["probe_test_acc"], 100, 1),
                  pm(summary[n]["test_class_mention"], 100, 1)]
                 for n in NAMES])

    # ---- relations between the metrics (all 4 x len(seeds) captioners; test set) ----
    points = [(name, runs[name][s]) for name in NAMES for s in args.seeds]
    probe = [r["probe_test_acc"] for _, r in points]
    mention = [r["test"]["class_mention"] for _, r in points]
    bleu = [r["test"]["bleu4"] for _, r in points]
    correlations = {"probe_acc_vs_class_mention": spearman(probe, mention),
                    "class_mention_vs_bleu4": spearman(mention, bleu),
                    "probe_acc_vs_bleu4": spearman(probe, bleu), "n_points": len(points)}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, (xs, ys, xl, yl) in zip(axes, [(probe, mention, "encoder probe accuracy (test, %)",
                                            "class mention accuracy (test, %)"),
                                           (mention, bleu, "class mention accuracy (test, %)",
                                            "BLEU-4 (test)")]):
        for k, name in enumerate(NAMES):
            idx = [i for i, (n, _) in enumerate(points) if n == name]
            scale = lambda v, a: [100 * v[i] if "%" in a else v[i] for i in idx]
            ax.scatter(scale(xs, xl), scale(ys, yl), color=f"C{k}", label=LABELS[name])
        ax.set(xlabel=xl, ylabel=yl)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save_figure(fig, os.path.join(out, "relations"))

    save_json({"seeds": args.seeds, "config": base, "pool": args.pool, "mlp_config": mlp_config,
               "runs": {n: {str(s): r for s, r in runs[n].items()} for n in NAMES},
               "summary": summary, "spearman": correlations}, os.path.join(out, "results.json"))

    print("\ncaptioner     | params (train/total) | test BLEU-4 | class mention % | probe acc %")
    for n in NAMES:
        t = summary[n]
        print(f"{LABELS[n]:12s} | {t['trainable_parameters']:>10,}/{t['total_parameters']:>10,} | "
              f"{t['test_bleu4'][0]:.2f} ± {t['test_bleu4'][1]:.2f} | "
              f"{100 * t['test_class_mention'][0]:.1f} ± {100 * t['test_class_mention'][1]:.1f} | "
              f"{100 * t['probe_test_acc'][0]:.1f} ± {100 * t['probe_test_acc'][1]:.1f}")
    print("Spearman rank correlations (12 points):", correlations)
    print(f"saved everything to {out}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pretrain", "analysis", "all"), default="analysis")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--pool", type=int, default=4, help="average-pool size of the CNN features")
    parser.add_argument("--quick", action="store_true", help="2 epochs, to check that it runs")
    args = parser.parse_args()
    if args.stage in ("pretrain", "all"):
        run_pretraining(args)
    if args.stage in ("analysis", "all"):
        run_analysis(args)


if __name__ == "__main__":
    main()
