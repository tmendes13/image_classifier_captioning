"""Shared code for Part 3 (image captioning): tokenizer, vocabulary, model, loss and decoding."""

import math
import re
from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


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
def greedy_decode(model, images, vocab, max_len=20):
    """Most likely next word at every step, for a batch of images. Returns lists of words."""
    was_training = model.training
    model.eval()
    state = model.initial_state(images)
    tokens = torch.full((len(images),), vocab.bos_id, device=images.device)
    generated = []
    for _ in range(max_len):
        log_probs, state = model.step(tokens, state)
        tokens = log_probs.argmax(-1)
        generated.append(tokens)
        if (torch.stack(generated, 1) == vocab.eos_id).any(1).all():
            break
    model.train(was_training)
    return [vocab.decode(ids) for ids in torch.stack(generated, 1).tolist()]
