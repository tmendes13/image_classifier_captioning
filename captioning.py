"""Shared code for Part 3 (image captioning): tokenizer, vocabulary, model, loss, training,
decoding and caption metrics."""

import math
import re
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from torch.utils.data import DataLoader

from common import build_mlp
from data import caption_loaders, channel_stats, image_loaders
from metrics import bleu4, class_mention_accuracy, distinct_ngrams
from train import set_seed, train

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
MIN_COUNT = 5  # Q3.1: tokens seen fewer than 5 times in the training captions become <unk>
MAX_LEN = 20   # longest generated caption; 95% of the training captions have at most 15 tokens


def tokenize(text):
    """Lowercase, then split into words and single punctuation marks:
    'A dog, on the grass.' -> ['a', 'dog', ',', 'on', 'the', 'grass', '.']"""
    return re.findall(r"\w+|[^\w\s]", text.lower())


class Vocabulary:
    """Word-level vocabulary built from the training captions only. Words seen fewer than
    `min_count` times map to <unk>. Ids 0-3 are <pad>, <bos>, <eos> and <unk>."""

    def __init__(self, captions, min_count):
        counts = Counter(token for image_captions in captions for caption in image_captions
                         for token in tokenize(caption))
        kept = sorted((w for w, n in counts.items() if n >= min_count),
                      key=lambda w: (-counts[w], w))  # most frequent first
        self.itos = [PAD, BOS, EOS, UNK] + kept
        self.stoi = {word: i for i, word in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = range(4)

    def __len__(self):
        return len(self.itos)

    def encode(self, caption):
        """Caption string -> token ids, with <bos> at the start and <eos> at the end (the
        `encode` function that data.caption_loaders expects)."""
        ids = [self.stoi.get(token, self.unk_id) for token in tokenize(caption)]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids):
        """Token ids -> list of words, stopping at <eos> and skipping <bos> and <pad>."""
        words = []
        for i in ids:
            if i == self.eos_id:
                break
            if i not in (self.bos_id, self.pad_id):
                words.append(self.itos[i])
        return words


class Captioner(nn.Module):
    """Image encoder + GRU decoder, in the style of Vinyals et al. (2015). Instead of feeding the
    image as the first input, the image feature, through a linear layer and tanh, is the initial
    hidden state of the GRU; the GRU then reads word embeddings."""

    def __init__(self, encoder, feature_dim, vocab_size, embed_dim=256, hidden_dim=512, pad_id=0):
        super().__init__()
        self.encoder = encoder
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def initial_state(self, images):
        return torch.tanh(self.init_hidden(self.encoder(images))).unsqueeze(0)  # (1, B, hidden)

    def forward(self, images, tokens):
        """Teacher forcing: logits (B, T, vocab) of the next token after each input token."""
        outputs, _ = self.gru(self.embed(tokens), self.initial_state(images))
        return self.out(outputs)

    def step(self, tokens, state):
        """One decoding step: last tokens (B,) -> log-probabilities (B, vocab), new state."""
        output, state = self.gru(self.embed(tokens).unsqueeze(1), state)
        return F.log_softmax(self.out(output.squeeze(1)), dim=-1), state


def caption_loss(model, batch, pad_id, reduction="mean"):
    """Token-level cross-entropy with teacher forcing: the input is the caption without its last
    token, the target is the caption without <bos>. Padding positions are ignored."""
    images, captions = batch
    logits = model(images, captions[:, :-1])
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), captions[:, 1:].reshape(-1),
                           ignore_index=pad_id, reduction=reduction)


@torch.no_grad()
def loss_and_perplexity(model, loader, pad_id):
    """Mean cross-entropy per real (non-padding) target token, and its exponential."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for images, captions in loader:
        images, captions = images.to(device), captions.to(device)
        total += caption_loss(model, (images, captions), pad_id, reduction="sum").item()
        count += (captions[:, 1:] != pad_id).sum().item()
    model.train(was_training)
    return total / count, math.exp(total / count)


@torch.no_grad()
def greedy_decode(model, images, vocab, max_len=MAX_LEN):
    """Most likely next word at every step, for a batch of images. Returns lists of words."""
    was_training = model.training
    model.eval()
    state = model.initial_state(images)
    tokens = torch.full((len(images),), vocab.bos_id, device=images.device)
    finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
    generated = []
    for _ in range(max_len):
        log_probs, state = model.step(tokens, state)
        tokens = log_probs.argmax(-1)
        generated.append(tokens)
        finished |= tokens == vocab.eos_id
        if finished.all():  # every caption has produced <eos> (decode cuts at the first one)
            break
    model.train(was_training)
    return [vocab.decode(ids) for ids in torch.stack(generated, 1).tolist()]


def caption_data(data, batch_size):
    """Vocabulary and two kinds of loaders, with images normalized by the training statistics:
    - captions[split]: (images, padded captions), one item per (image, caption) pair, for the
      loss and perplexity. "train" is shuffled (for training); "train_eval" is the same training
      pairs, unshuffled, to measure the training loss after each epoch.
    - images[split]: (images, labels), one item per image, to generate one caption per image
      and compare it with its 5 references (BLEU-4)."""
    vocab = Vocabulary(data["train"]["captions"], MIN_COUNT)
    mean, std = channel_stats(data["train"]["images"])
    train, validation, test = caption_loaders(data, vocab.encode, vocab.pad_id, batch_size,
                                              mean=mean, std=std)
    # Its own generator, so that evaluating it never changes the training random state.
    train_eval = DataLoader(train.dataset, batch_size=256, collate_fn=train.collate_fn,
                            generator=torch.Generator().manual_seed(0))
    captions = {"train": train, "train_eval": train_eval, "validation": validation, "test": test}
    _, val_images, test_images = image_loaders(data, 256, mean, std)
    return vocab, captions, {"validation": val_images, "test": test_images}


def references(captions):
    """Tokenized reference captions (5 per image), the format that bleu4 expects."""
    return [[tokenize(c) for c in image_captions] for image_captions in captions]


def mlp_encoder(config):
    """The Part 2 MLP described by `config`, without its output layer: image -> vector of size
    hidden_sizes[-1]. Returns (encoder, feature_dim)."""
    return build_mlp(config).net[:-1], config["hidden_sizes"][-1]


def train_captioner(config, seed, make_encoder, vocab, captions, verbose=True):
    """Train a Captioner with Adam and teacher forcing on captions["train"], with early stopping
    on the validation loss. make_encoder() -> (encoder, feature_dim). Returns the model, restored
    to its best epoch, and the history of the skeleton loop plus the loss per real token, in eval
    mode, on the training and validation sets after every epoch."""
    set_seed(seed)  # fixes the initialization and the order of the training mini-batches
    encoder, feature_dim = make_encoder()
    model = Captioner(encoder, feature_dim, len(vocab), config["embed_dim"], config["hidden_dim"],
                      vocab.pad_id)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=config["lr"])
    losses = {"train": [], "validation": []}

    def validation_score(model):
        """Called by train() after every epoch, in eval mode. train() keeps the epoch with the
        highest score, so the score is minus the validation loss (the lowest loss is also the
        lowest perplexity)."""
        for split in losses:
            split_loader = captions["train_eval" if split == "train" else split]
            losses[split].append(loss_and_perplexity(model, split_loader, vocab.pad_id)[0])
        return -losses["validation"][-1]

    history = train(model, optimizer, lambda m, batch: caption_loss(m, batch, vocab.pad_id),
                    captions["train"], validation_score, epochs=config["epochs"],
                    patience=config["patience"], grad_clip=config["grad_clip"], verbose=verbose)
    history["eval_train_loss"], history["val_loss"] = losses["train"], losses["validation"]
    return model, history


def generate(model, image_loader, vocab, decode=greedy_decode, **kwargs):
    """Captions (lists of words) for all the images of a loader, in order. `decode` is greedy
    decoding by default; Q3.4 passes beam search instead."""
    device = next(model.parameters()).device
    return [caption for images, _ in image_loader
            for caption in decode(model, images.to(device), vocab, **kwargs)]


def caption_metrics(hypotheses, refs, labels):
    """BLEU-4, class mention accuracy, average length and diversity of generated captions."""
    return {"bleu4": bleu4(hypotheses, refs),
            "class_mention": class_mention_accuracy(hypotheses, labels),
            "avg_length": torch.tensor([len(h) for h in hypotheses], dtype=torch.float64)
            .mean().item(),
            "distinct1": distinct_ngrams(hypotheses, 1),
            "distinct2": distinct_ngrams(hypotheses, 2)}
