"""Q3.2: an RNN captioner, with the Q2.2 MLP as image encoder trained jointly with a GRU decoder.

1. Learning rate chosen on the validation loss (first seed only).
2. The chosen configuration is trained with every seed (early stopping on the validation loss)
   and evaluated on validation and test: loss and perplexity with teacher forcing, and BLEU-4
   of the captions generated with greedy decoding.
3. Figures: training/validation loss and perplexity per epoch, and 8 test images with their
   generated captions (the 4 with the highest sentence BLEU-4 and the first 4 remaining ones
   whose caption does not name the class of the image).

Reads results/q2_2/best_config.json (the encoder architecture). Writes results.json,
table_results.tex, curves.* and examples.* to results/q3_2/, and the model of each seed,
with its vocabulary, to checkpoints/q3_2_seed<seed>.pt (for Q3.4; not submitted).
--quick trains for 2 epochs only, writes to results/q3_2_quick/ and saves no checkpoint.
Usage: python q3_2_captioner.py [--seeds 0 1 2] [--quick]
"""

import argparse
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MaxNLocator

from captioning import (MAX_LEN, MIN_COUNT, caption_data, caption_metrics, generate,
                        loss_and_perplexity, mlp_encoder, references, train_captioner)
from common import load_json, mean_std, save_figure, save_json, stack_histories, write_table
from load_data import CLASSES, load_coco_dominant10
from metrics import bleu4, class_mention_accuracy
from train import count_parameters

CONFIG = {"embed_dim": 256, "hidden_dim": 512, "batch_size": 64, "epochs": 20, "patience": 3,
          "grad_clip": 5.0}
LRS = [3e-4, 1e-3]  # Adam learning rates compared on the validation loss
SPLITS = ("validation", "test")


def evaluate_split(model, split, vocab, captions, images, refs, labels):
    """Loss and perplexity with teacher forcing (one item per image-caption pair), and the
    metrics of the greedy captions (one caption per image, compared with its 5 references)."""
    loss, perplexity = loss_and_perplexity(model, captions[split], vocab.pad_id)
    generated = generate(model, images[split], vocab)
    return {"loss": loss, "perplexity": perplexity,
            **caption_metrics(generated, refs[split], labels[split])}, generated


def plot_curves(histories, path):
    """Loss and perplexity per epoch. Training: the mean loss over the epoch's mini-batches,
    recorded by the training loop (dropout on, weights changing during the epoch). Validation:
    loss per real token after the epoch, in eval mode. Mean over seeds (shaded: ± std), up to
    the last epoch reached by every seed."""
    train_loss = stack_histories(histories, "train_loss")
    val_loss = stack_histories(histories, "val_loss")
    epochs = list(range(1, train_loss.shape[1] + 1))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, transform, name in [(axes[0], lambda x: x, "loss (cross-entropy per token)"),
                                (axes[1], torch.exp, "perplexity")]:
        for values, label, color in [(train_loss, "train (running, dropout on)", "C0"),
                                     (val_loss, "validation", "C1")]:
            values = transform(values)
            mean = values.mean(0)
            ax.plot(epochs, mean.tolist(), color=color, label=label)
            if len(histories) > 1:
                std = values.std(0)
                ax.fill_between(epochs, (mean - std).tolist(), (mean + std).tolist(),
                                color=color, alpha=0.2)
        for h in histories:
            ax.axvline(h["best_epoch"], color="gray", ls=":", lw=1)
        ax.set(xlabel="epoch", ylabel=name)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.3)
    axes[0].legend()
    save_figure(fig, path)


def pick_examples(generated, refs, labels):
    """(index, kind, sentence BLEU-4) of 8 distinct test images: the 4 with the highest sentence
    BLEU-4 and the first 4 others whose caption does not name the class of the image."""
    scores = torch.tensor([bleu4([g], [r]) for g, r in zip(generated, refs)])
    best = scores.argsort(descending=True, stable=True)[:4].tolist()
    missed = [i for i in range(len(generated))
              if i not in best and class_mention_accuracy([generated[i]], [labels[i]]) == 0][:4]
    assert len(missed) == 4, "fewer than 4 test captions miss their class"
    return ([(i, "high BLEU-4", scores[i].item()) for i in best] +
            [(i, "class not named", scores[i].item()) for i in missed])


def plot_examples(examples, images, path):
    fig, axes = plt.subplots(2, 4, figsize=(10, 7.4))
    for ax, example in zip(axes.flat, examples):
        ax.imshow(images[example["index"]].permute(1, 2, 0).tolist())
        ax.set_title(f"{example['kind']} ({example['class']})", fontsize=9)
        text = "\n".join(textwrap.wrap("gen: " + " ".join(example["generated"]), 34) +
                         textwrap.wrap("ref: " + " ".join(example["reference"]), 34))
        ax.set_xlabel(text, fontsize=7.5)
        ax.set_xticks([])
        ax.set_yticks([])
    save_figure(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--quick", action="store_true", help="2 epochs, to check that it runs")
    args = parser.parse_args()
    assert len(set(args.seeds)) == len(args.seeds), "repeated seeds"
    out = os.path.join("results", "q3_2_quick" if args.quick else "q3_2")
    os.makedirs(out, exist_ok=True)

    data = load_coco_dominant10()
    vocab, captions, images = caption_data(data, CONFIG["batch_size"])
    refs = {s: references(data[s]["captions"]) for s in SPLITS}
    labels = {s: data[s]["labels"].tolist() for s in SPLITS}
    encoder_config = load_json(os.path.join("results", "q2_2", "best_config.json"))
    config = dict(CONFIG, epochs=2 if args.quick else CONFIG["epochs"])

    # 1. Learning rate: lowest validation loss on the first seed.
    search = {}
    for lr in LRS:
        print(f"--- learning rate {lr}, seed {args.seeds[0]}")
        search[lr] = train_captioner(dict(config, lr=lr), args.seeds[0],
                                     lambda: mlp_encoder(encoder_config), vocab, captions)
    config["lr"] = min(LRS, key=lambda lr: min(search[lr][1]["val_loss"]))
    print(f"selected learning rate: {config['lr']}")

    # 2. All seeds with the selected learning rate (the first seed's run is reused).
    runs, histories = {}, []
    for seed in args.seeds:
        if seed == args.seeds[0]:
            model, history = search[config["lr"]]
        else:
            print(f"--- seed {seed}")
            model, history = train_captioner(config, seed, lambda: mlp_encoder(encoder_config),
                                             vocab, captions)
        if not args.quick:
            os.makedirs("checkpoints", exist_ok=True)
            checkpoint_path = os.path.join("checkpoints", f"q3_2_seed{seed}.pt")
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "itos": vocab.itos, "config": config, "encoder": encoder_config,
                        "seed": seed, "history": history}, checkpoint_path + ".part")
            os.replace(checkpoint_path + ".part", checkpoint_path)
        results, generated = {}, {}
        for split in SPLITS:
            results[split], generated[split] = evaluate_split(model, split, vocab, captions,
                                                              images, refs, labels)
        runs[seed] = {"best_epoch": history["best_epoch"], **results}
        histories.append(history)
        if seed == args.seeds[0]:
            first_test_captions = generated["test"]
        print(f"seed {seed}: val BLEU-4 {results['validation']['bleu4']:.2f}, "
              f"test BLEU-4 {results['test']['bleu4']:.2f}")

    # Summary over seeds, table and figures.
    summary = {split: {metric: mean_std([runs[s][split][metric] for s in args.seeds])
                       for metric in runs[args.seeds[0]][split]}
               for split in SPLITS}
    examples = [{"index": i, "kind": kind, "class": CLASSES[labels["test"][i]],
                 "sentence_bleu4": score, "generated": first_test_captions[i],
                 "reference": refs["test"][i][0]}
                for i, kind, score in pick_examples(first_test_captions, refs["test"],
                                                    labels["test"])]
    save_json({"config": config, "encoder": encoder_config, "min_count": MIN_COUNT,
               "vocab_size": len(vocab), "max_len": MAX_LEN, "seeds": args.seeds,
               "device": str(next(model.parameters()).device),
               "num_parameters": count_parameters(model),
               "lr_search": {str(lr): {"best_val_loss": min(h["val_loss"]),
                                       "best_epoch": h["best_epoch"]}
                             for lr, (_, h) in search.items()},
               "runs": {str(s): r for s, r in runs.items()}, "summary": summary,
               "examples": examples,
               "histories": {str(s): h for s, h in zip(args.seeds, histories)}},
              os.path.join(out, "results.json"))

    pm = lambda pair, digits: f"{pair[0]:.{digits}f} $\\pm$ {pair[1]:.{digits}f}"
    write_table(os.path.join(out, "table_results.tex"), "l c c c",
                ["Split", "Loss", "Perplexity", "BLEU-4"],
                [[split.capitalize(), pm(summary[split]["loss"], 3),
                  pm(summary[split]["perplexity"], 2), pm(summary[split]["bleu4"], 2)]
                 for split in SPLITS])
    plot_curves(histories, os.path.join(out, "curves"))
    plot_examples(examples, data["test"]["images"], os.path.join(out, "examples"))
    for split in SPLITS:
        m = summary[split]
        print(f"{split}: loss {m['loss'][0]:.3f} ± {m['loss'][1]:.3f}, perplexity "
              f"{m['perplexity'][0]:.1f} ± {m['perplexity'][1]:.1f}, BLEU-4 "
              f"{m['bleu4'][0]:.2f} ± {m['bleu4'][1]:.2f}")
    print(f"saved everything to {out}/")


if __name__ == "__main__":
    main()
