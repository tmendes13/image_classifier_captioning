"""Q3.3 (step 1): pretrain the image encoders on classification, one per seed.

Trains the Q2.2 MLP (results/q2_2/best_config.json) and the CNN (cnn_model.CNN) on the class
labels with common.train_classifier (model selection on validation accuracy), and saves the
best-validation weights to checkpoints/q3_3/<kind>_seed<seed>.pt (not submitted). The classification
accuracies are written to results/q3_3/classifiers.json.
Usage: python q3_3_pretrain.py [--seeds 0 1 2] [--quick]
"""

import argparse
import os

import torch

from cnn_model import CNN_CONFIG, build_cnn, checkpoint_path, results_dir
from common import (build_mlp, classification_loaders, evaluate, load_jsona, save_json,
                    train_classifier)
from load_data import load_coco_dominant10
from train import get_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true", help="2 epochs, to check that it runs")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
