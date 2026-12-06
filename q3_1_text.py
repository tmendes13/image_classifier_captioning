"""Q3.1: tokenizer, vocabulary and caption statistics.

Builds the vocabulary from the training captions only, for several frequency thresholds, and
reports for each the vocabulary size and the fraction of <unk> tokens in the validation
captions. For the chosen threshold, reports the distribution of caption lengths and how much
padding the provided loaders add, and checks that the loss ignores padding.

Writes results.json, table_vocab.tex and lengths.* to results/q3_1/.
Usage: python q3_1_text.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from torch import nn

from captioning import Captioner, Vocabulary, caption_loss, tokenize
from common import save_figure, save_json, write_table
from data import caption_loaders, channel_stats
from load_data import SPLITS, load_coco_dominant10
from train import set_seed

MIN_COUNT = 5                  # words seen fewer than 5 times in training become <unk>
THRESHOLDS = [1, 2, 3, 5, 10]  # alternatives reported for comparison


def unk_fraction(vocab, captions):
    """Fraction of tokens (words and punctuation, without <bos>/<eos>) that are <unk>."""
    ids = [i for image_captions in captions for c in image_captions for i in vocab.encode(c)[1:-1]]
    return (torch.tensor(ids) == vocab.unk_id).double().mean().item()


def main():
    out = os.path.join("results", "q3_1")
    os.makedirs(out, exist_ok=True)
    data = load_coco_dominant10()
    captions = {s: data[s]["captions"] for s in SPLITS}

    # Vocabulary size and validation <unk> rate for each threshold.
    thresholds = []
    for t in THRESHOLDS:
        vocab = Vocabulary(captions["train"], t)
        thresholds.append({"min_count": t, "vocab_size": len(vocab),
                           "val_unk_fraction": unk_fraction(vocab, captions["validation"])})
        print(f"min count {t:2d}: {len(vocab):5d} tokens, "
              f"validation <unk> {100 * thresholds[-1]['val_unk_fraction']:.2f}%")
    vocab = Vocabulary(captions["train"], MIN_COUNT)
    train_coverage = 1 - unk_fraction(vocab, captions["train"])
    print(f"min count {MIN_COUNT} keeps {100 * train_coverage:.2f}% of the training tokens")

    # Caption lengths in tokens (words and punctuation, without <bos>/<eos>).
    lengths = {s: torch.tensor([len(tokenize(c)) for image_captions in captions[s]
                                for c in image_captions], dtype=torch.float64) for s in SPLITS}
    stats = {s: {"captions": len(x), "mean": x.mean().item(), "std": x.std().item(),
                 "median": x.median().item(), "p95": x.quantile(0.95).item(),
                 "min": x.min().item(), "max": x.max().item()} for s, x in lengths.items()}
    for s in SPLITS:
        print(f"{s}: {stats[s]['captions']} captions, length {stats[s]['mean']:.1f} ± "
              f"{stats[s]['std']:.1f} tokens (median {stats[s]['median']:.0f}, 95% <= "
              f"{stats[s]['p95']:.0f}, max {stats[s]['max']:.0f})")

    # Padding added by the provided loaders: each mini-batch is padded to its longest caption.
    set_seed(0)
    mean, std = channel_stats(data["train"]["images"])
    train_loader, _, _ = caption_loaders(data, vocab.encode, vocab.pad_id, batch_size=64,
                                         mean=mean, std=std)
    pad = total = 0
    for _, batch_captions in train_loader:
        pad += (batch_captions == vocab.pad_id).sum().item()
        total += batch_captions.numel()
    print(f"padding: {100 * pad / total:.1f}% of the positions of a training epoch (batch 64)")

    # The loss ignores padding: on a batch that does contain padded targets, caption_loss must
    # equal the mean cross-entropy over the real (non-padding) targets only. This check fails if
    # ignore_index is removed from caption_loss.
    images, batch_captions = next(iter(train_loader))
    targets = batch_captions[:, 1:]
    real = targets != vocab.pad_id
    assert not real.all(), "the batch has no padding to test"
    model = Captioner(nn.Flatten(), images[0].numel(), len(vocab), pad_id=vocab.pad_id)
    with torch.no_grad():
        loss = caption_loss(model, (images, batch_captions), vocab.pad_id)
        logits = model(images, batch_captions[:, :-1])
        manual = F.cross_entropy(logits[real], targets[real])
    assert torch.allclose(loss, manual)
    print(f"padding check: {(~real).sum().item()} padded targets in the batch are ignored by the loss")

    save_json({"min_count": MIN_COUNT, "vocab_size": len(vocab), "thresholds": thresholds,
               "val_unk_fraction": unk_fraction(vocab, captions["validation"]),
               "train_token_coverage": train_coverage,
               "length_stats": stats, "train_padding_fraction": pad / total,
               "most_frequent_words": vocab.itos[4:24]}, os.path.join(out, "results.json"))
    write_table(os.path.join(out, "table_vocab.tex"), "r r r", ["Min.\\ count", "Vocabulary",
                r"Val.\ \texttt{<unk>} (\%)"],
                [[str(t["min_count"]) + (r" $\star$" if t["min_count"] == MIN_COUNT else ""),
                  f"{t['vocab_size']:,}", f"{100 * t['val_unk_fraction']:.2f}"]
                 for t in thresholds])

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bins = list(range(int(lengths["train"].max().item()) + 2))
    ax.hist(lengths["train"].tolist(), bins=bins, color="C0", alpha=0.8)
    ax.axvline(stats["train"]["mean"], color="C1", ls="--", label="mean")
    ax.axvline(stats["train"]["p95"], color="gray", ls=":", label="95th percentile")
    ax.set(xlabel="caption length (tokens: words and punctuation)", ylabel="training captions")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save_figure(fig, os.path.join(out, "lengths"))
    print(f"vocabulary: {len(vocab)} tokens (min count {MIN_COUNT}); saved everything to {out}/")


if __name__ == "__main__":
    main()
