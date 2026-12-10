"""Q3.4(a): greedy decoding vs beam search, without training or changing the weights.

Loads the Q3.2 checkpoint and its vocabulary. Compares beam sizes 1, 3 and 5,
ranking completed captions by log-probability or log-probability / length.
Writes results.json (metrics and captions) and table_decoding.tex to results/q3_4/.
Usage: python q3_4_decoding.py [--checkpoint checkpoints/q3_2_seed0.pt]
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from captioning import (BOS, EOS, MAX_LEN, PAD, UNK, Captioner, Vocabulary,
                        caption_metrics, generate, greedy_decode, mlp_encoder, references)
from common import load_json, save_json, write_table
from data import ImageDataset, channel_stats
from load_data import DEFAULT_ROOT, load_coco_dominant10
from train import get_device

BEAM_SIZES = (1, 3, 5)
SPLITS = ("validation", "test")


@torch.no_grad()
def beam_search(model, images, vocab, beam_size=3, length_normalization=False, max_len=MAX_LEN):
    """Return one tokenized caption per image, using the existing GRU step function.

    At every step, retain the beam_size most probable extensions of the active
    prefixes. Store completed captions separately and never extend them. Prefix
    pruning always uses cumulative log-probability; normalization changes only
    the final ranking of completed captions. Length includes <eos>, excludes <bos>.
    If no caption finishes by max_len, rank the remaining truncated prefixes.
    Beam size 1 follows exactly the same choices as greedy decoding.
    """
    if beam_size < 1 or max_len < 1:
        raise ValueError("beam_size and max_len must be positive")
    was_training = model.training
    model.eval()
    generated = []
    try:
        initial_states = model.initial_state(images)
        for i in range(len(images)):
            state = initial_states[:, i:i + 1].contiguous()
            prefixes = [[]]  # <bos> is an input, not a predicted token
            scores = torch.zeros(1, device=images.device)
            tokens = torch.full((1,), vocab.bos_id, dtype=torch.long, device=images.device)
            finished = []

            for _ in range(max_len):
                log_probs, next_state = model.step(tokens, state)
                candidate_scores = (scores[:, None] + log_probs).reshape(-1)
                # argmax gives the same tie-breaking as greedy when the beam is 1.
                if beam_size == 1:
                    indices = candidate_scores.argmax().reshape(1)
                    values = candidate_scores[indices]
                else:
                    values, indices = candidate_scores.topk(min(beam_size, candidate_scores.numel()))

                next_prefixes, next_scores, parents, next_tokens = [], [], [], []
                vocab_size = log_probs.shape[-1]
                for position, (index, score) in enumerate(zip(indices.tolist(), values.tolist())):
                    parent, token = divmod(index, vocab_size)
                    prefix = prefixes[parent] + [token]
                    if token == vocab.eos_id:
                        finished.append((prefix, score))
                    else:
                        next_prefixes.append(prefix)
                        next_scores.append(values[position])
                        parents.append(parent)
                        next_tokens.append(token)

                prefixes = next_prefixes
                if not prefixes:
                    break
                scores = torch.stack(next_scores)
                parent_indices = torch.tensor(parents, dtype=torch.long, device=images.device)
                # Siblings share the parent's state, then read their own token next step.
                state = next_state.index_select(1, parent_indices)
                tokens = torch.tensor(next_tokens, dtype=torch.long, device=images.device)

            candidates = finished or list(zip(prefixes, scores.tolist()))

            def rank(candidate):
                ids, log_probability = candidate
                return log_probability / len(ids) if length_normalization else log_probability

            best_ids, _ = max(candidates, key=rank)
            generated.append(vocab.decode(best_ids))
    finally:
        model.train(was_training)
    return generated


def load_captioner(path, device, data=None):
    """Load a full Q3.2 checkpoint or raw weights with the saved Q3.2 metadata.

    For raw weights, rebuild the deterministic vocabulary from training captions
    only, using the frequency threshold recorded in results/q3_2/results.json.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in checkpoint:
        vocab = Vocabulary([], min_count=1)
        vocab.itos = checkpoint["itos"]
        config, encoder_config = checkpoint["config"], checkpoint["encoder"]
        weights = checkpoint["state_dict"]
    else:
        if data is None:
            raise ValueError("raw weights require training captions to rebuild the vocabulary")
        metadata = load_json(os.path.join(os.path.dirname(__file__), "results", "q3_2", "results.json"))
        vocab = Vocabulary(data["train"]["captions"], metadata["min_count"])
        config, encoder_config = metadata["config"], metadata["encoder"]
        weights = checkpoint
    if vocab.itos[:4] != [PAD, BOS, EOS, UNK]:
        raise ValueError("checkpoint special tokens do not match the Q3.2 vocabulary")
    vocab.stoi = {word: i for i, word in enumerate(vocab.itos)}
    encoder, feature_dim = mlp_encoder(encoder_config)
    model = Captioner(encoder, feature_dim, len(vocab), config["embed_dim"], config["hidden_dim"],
                      vocab.pad_id)
    model.load_state_dict(weights)
    return model.to(device).eval(), vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.path.join("checkpoints", "q3_2_seed0.pt"))
    parser.add_argument("--data-root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=os.path.join("results", "q3_4"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_len < 1:
        parser.error("--batch-size and --max-len must be positive")
    if not os.path.isfile(args.checkpoint):
        parser.error(f"checkpoint not found: {args.checkpoint}. Copy the checkpoint saved by "
                     "Q3.2 into checkpoints/, or pass its path with --checkpoint. "
                     "This script does not train a model.")

    device = get_device()
    data = load_coco_dominant10(args.data_root)
    model, vocab = load_captioner(args.checkpoint, device, data)
    mean, std = channel_stats(data["train"]["images"])
    os.makedirs(args.out, exist_ok=True)
    print(f"device: {device} | checkpoint: {args.checkpoint} | max_len: {args.max_len}", flush=True)

    results, rows = {}, []
    for split in SPLITS:
        dataset = ImageDataset(data[split]["images"], data[split]["labels"], mean, std)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        refs = references(data[split]["captions"])
        labels = data[split]["labels"].tolist()
        results[split] = {}

        def record(name, score_name, beam_size, captions):
            metrics = caption_metrics(captions, refs, labels)
            results[split][name] = {"beam_size": beam_size, "ranking": score_name,
                                    "metrics": metrics, "captions": captions}
            rows.append([split.capitalize(), score_name, str(beam_size),
                         f"{metrics['bleu4']:.2f}", f"{metrics['avg_length']:.2f}",
                         str(metrics["distinct1"]), str(metrics["distinct2"])])
            print(f"{split}, {name}: BLEU-4 {metrics['bleu4']:.2f}, "
                  f"length {metrics['avg_length']:.2f}, "
                  f"words {metrics['distinct1']}, bigrams {metrics['distinct2']}", flush=True)

        greedy = generate(model, loader, vocab, decode=greedy_decode, max_len=args.max_len)
        record("greedy", "Greedy", 1, greedy)
        for beam_size in BEAM_SIZES:
            for normalized in (False, True):
                score_name = "Log-prob. / length" if normalized else "Log-prob."
                name = f"beam{beam_size}_{'normalized' if normalized else 'raw'}"
                # With a single path, final ranking cannot change the greedy caption.
                captions = (greedy if beam_size == 1 else
                            generate(model, loader, vocab, decode=beam_search,
                                     beam_size=beam_size, length_normalization=normalized,
                                     max_len=args.max_len))
                record(name, score_name, beam_size, captions)

    save_json({"checkpoint": args.checkpoint, "device": str(device),
               "max_len": args.max_len, "beam_sizes": list(BEAM_SIZES),
               "prefix_pruning": "cumulative log-probability",
               "ranking_length": "predicted tokens including eos, excluding bos",
               "metric_length": "decoded tokens excluding bos, eos and pad",
               "unfinished_policy": "use truncated prefixes only if no caption finished",
               "results": results}, os.path.join(args.out, "results.json"))
    write_table(os.path.join(args.out, "table_decoding.tex"), "l l r r r r r",
                ["Split", "Ranking", "Beam", "BLEU-4", "Avg. length", "Words", "Bigrams"], rows)
    print(f"saved everything to {args.out}/", flush=True)


if __name__ == "__main__":
    main()
