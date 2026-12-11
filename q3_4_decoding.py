"""Q3.4(a): greedy vs beam search over the three Q3.2 seeds.

Loads the Q3.2 checkpoint and its vocabulary. Compares beam sizes 1, 3 and 5,
ranking completed captions by log-probability or log-probability / length.
Writes results.json (metrics and captions) and table_decoding.tex to results/q3_4/.
Usage: python q3_4_decoding.py --seeds 0 1 2
       python q3_4_decoding.py --train-missing --require-cuda
       python q3_4_decoding.py --report-only
       python q3_4_decoding.py --checkpoint checkpoints/q3_2_seed0.pt

No training by default. --train-missing explicitly recovers missing checkpoints
with the already selected Q3.2 configuration, without repeating model selection.
Completed decoding runs are saved separately and reused on restart.
"""

import argparse
import hashlib
import os

import torch
from torch.utils.data import DataLoader

from captioning import (BOS, EOS, MAX_LEN, PAD, UNK, Captioner, Vocabulary,
                        caption_metrics, generate, greedy_decode, mlp_encoder, references)
from common import load_json, mean_std, save_json, write_table
from data import ImageDataset, channel_stats
from load_data import DEFAULT_ROOT, REVISION, load_coco_dominant10
from train import get_device

BEAM_SIZES = (1, 3, 5)
SPLITS = ("validation", "test")
METHODS = [("greedy", "Greedy", 1)] + [
    (f"beam{beam}_{suffix}", label, beam)
    for beam in BEAM_SIZES
    for suffix, label in (("raw", "Raw"), ("normalized", r"Raw/$L$"))]


@torch.no_grad()
def beam_search_both(model, images, vocab, beam_size=3, max_len=MAX_LEN):
    """Batch the independent images and share search between the two final rankings.

    Prefix pruning uses raw cumulative log-probability in both cases. Completed
    captions never re-enter the active beam. Only their final ranking differs.
    Length includes eos and excludes bos; unfinished prefixes are a fallback only
    when that image has no completed caption. Padding beam slots have score -inf.
    """
    if beam_size < 1 or max_len < 1:
        raise ValueError("beam_size and max_len must be positive")
    was_training = model.training
    model.eval()
    try:
        n, device = len(images), images.device
        state = model.initial_state(images)
        prefixes = torch.empty((n, 1, 0), dtype=torch.long, device=device)
        scores = torch.zeros(n, 1, device=device)
        tokens = torch.full((n,), vocab.bos_id, dtype=torch.long, device=device)
        best_scores = [torch.full((n,), -torch.inf, device=device) for _ in range(2)]
        best_ids = [torch.full((n, max_len), vocab.eos_id, dtype=torch.long, device=device)
                    for _ in range(2)]
        image_indices = torch.arange(n, device=device)
        for step in range(max_len):
            width = scores.shape[1]
            log_probs, next_state = model.step(tokens, state)
            vocab_size = log_probs.shape[-1]
            candidates = (scores[..., None] + log_probs.reshape(n, width, vocab_size)).flatten(1)
            if beam_size == 1:
                indices = candidates.argmax(1, keepdim=True)
                values = candidates.gather(1, indices)
            else:
                values, indices = candidates.topk(min(beam_size, candidates.shape[1]), dim=1)
            parents, next_tokens = indices // vocab_size, indices % vocab_size
            width = values.shape[1]
            prefixes = torch.cat((prefixes.gather(1, parents[..., None].expand(n, width, step)),
                                  next_tokens[..., None]), dim=2)
            completed = torch.isfinite(values) & (next_tokens == vocab.eos_id)
            for ranking, ranked in enumerate((values, values.double() / (step + 1))):
                finished_scores, choice = ranked.masked_fill(~completed, -torch.inf).max(1)
                improved = finished_scores > best_scores[ranking]
                best_scores[ranking] = torch.maximum(best_scores[ranking], finished_scores)
                chosen = prefixes[image_indices, choice]
                best_ids[ranking][improved] = vocab.eos_id
                best_ids[ranking][improved, :step + 1] = chosen[improved]
            active = torch.isfinite(values) & ~completed
            scores = values.masked_fill(~active, -torch.inf)
            if not active.any():
                break
            # Keep the active prefixes in their previous order, followed by padding slots.
            order = (~active).to(torch.int64).argsort(dim=1, stable=True)
            scores = scores.gather(1, order)
            prefixes = prefixes.gather(1, order[..., None].expand_as(prefixes))
            parents, next_tokens = parents.gather(1, order), next_tokens.gather(1, order)
            layers, _, hidden = next_state.shape
            state = next_state.reshape(layers, n, -1, hidden).gather(
                2, parents[None, ..., None].expand(layers, n, width, hidden))
            state = state.reshape(layers, n * width, hidden).contiguous()
            tokens = next_tokens.flatten()
        for ranking in range(2):
            unfinished = ~torch.isfinite(best_scores[ranking])
            fallback = prefixes[image_indices, scores.argmax(1)]
            best_ids[ranking][unfinished, :fallback.shape[1]] = fallback[unfinished]
        return tuple([[vocab.decode(ids) for ids in result.tolist()] for result in best_ids])
    finally:
        model.train(was_training)


def beam_search(model, images, vocab, beam_size=3, length_normalization=False, max_len=MAX_LEN):
    return beam_search_both(model, images, vocab, beam_size, max_len)[int(length_normalization)]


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


def atomic_json(data, path):
    save_json(data, path + ".part")
    os.replace(path + ".part", path)


def checkpoint_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover_checkpoint(path, seed, data):
    """Recover weights using the saved Q3.2 selection; keep Q3.2 results intact."""
    from captioning import MIN_COUNT, caption_data, train_captioner

    selected = load_json(os.path.join(os.path.dirname(__file__), "results", "q3_2", "results.json"))
    config, encoder_config = selected["config"], selected["encoder"]
    if selected["min_count"] != MIN_COUNT:
        raise ValueError("Q3.2 vocabulary threshold differs from caption_data")
    vocab, captions, _ = caption_data(data, config["batch_size"])
    if len(vocab) != selected["vocab_size"]:
        raise ValueError("Q3.2 vocabulary size differs from the training captions")
    print(f"Recovering seed {seed} using the selected Q3.2 configuration: {config}", flush=True)
    model, history = train_captioner(config, seed, lambda: mlp_encoder(encoder_config),
                                     vocab, captions)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "itos": vocab.itos, "config": config, "encoder": encoder_config,
                "seed": seed, "history": history, "dataset_revision": REVISION,
                "recovered_for": "q3_4", "torch_version": str(torch.__version__),
                "device": str(next(model.parameters()).device)}, path + ".part")
    os.replace(path + ".part", path)
    del model, captions
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def decode_run(model, vocab, data, args):
    mean, std = channel_stats(data["train"]["images"])
    results = {}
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
            print(f"{split}, {name}: BLEU-4 {metrics['bleu4']:.2f}, "
                  f"length {metrics['avg_length']:.2f}, "
                  f"words {metrics['distinct1']}, bigrams {metrics['distinct2']}", flush=True)

        greedy = generate(model, loader, vocab, decode=greedy_decode, max_len=args.max_len)
        record("greedy", "Greedy", 1, greedy)
        for beam_size in BEAM_SIZES:
            if beam_size == 1:
                paired = (greedy, greedy)
            else:
                paired = ([], [])
                device = next(model.parameters()).device
                for images, _ in loader:
                    decoded = beam_search_both(model, images.to(device), vocab, beam_size, args.max_len)
                    for target, captions in zip(paired, decoded):
                        target.extend(captions)
            for normalized, captions in zip((False, True), paired):
                score_name = "Log-prob. / length" if normalized else "Log-prob."
                name = f"beam{beam_size}_{'normalized' if normalized else 'raw'}"
                record(name, score_name, beam_size, captions)
    return results


def summarize(out, seeds):
    """Mean and sample std across seeds; no dataset loads, decoding or training."""
    runs = {str(seed): load_json(os.path.join(out, "runs", f"seed{seed}.json")) for seed in seeds}
    settings = runs[str(seeds[0])]["settings"]
    for seed in seeds:
        if runs[str(seed)]["seed"] != seed or runs[str(seed)]["settings"] != settings:
            raise ValueError("saved decoding runs have different seeds or settings")
    metrics = ("bleu4", "avg_length", "distinct1", "distinct2", "class_mention")
    summary, rows = {}, []
    for split in SPLITS:
        summary[split] = {}
        for name, label, beam in METHODS:
            values = {key: mean_std([runs[str(s)]["results"][split][name]["metrics"][key]
                                     for s in seeds]) for key in metrics}
            summary[split][name] = values
            row = [split.capitalize(), label, str(beam)]
            for key in metrics[:4]:
                mean, std = values[key]
                digits = 2 if key in ("bleu4", "avg_length") else 1
                row.append(f"{mean:.{digits}f} $\\pm$ {std:.{digits}f}")
            rows.append(row)
    result = {"seeds": seeds, "settings": settings, "runs": runs, "summary": summary}
    if len(seeds) == 1:
        # Preserve the previous single-checkpoint JSON interface.
        result.update(runs[str(seeds[0])])
    atomic_json(result, os.path.join(out, "results.json"))
    write_table(os.path.join(out, "table_decoding.tex"), "l l r c c c c",
                ["Split", "Ranking", "Beam", "BLEU-4", "Length", "Words", "Bigrams"], rows)
    print(f"Saved mean/sample std over seeds {seeds} to {out}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--checkpoint", help="one checkpoint; defaults to seed 0 unless --seeds is given")
    parser.add_argument("--checkpoint-template", default=os.path.join("checkpoints", "q3_2_seed{seed}.pt"))
    parser.add_argument("--train-missing", action="store_true", help="train only missing Q3.2 checkpoints")
    parser.add_argument("--require-cuda", action="store_true", help="stop before any work if no GPU is available")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--data-root", default=DEFAULT_ROOT)
    parser.add_argument("--out", default=os.path.join("results", "q3_4"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-len", type=int, default=MAX_LEN)
    args = parser.parse_args()
    args.seeds = args.seeds or ([0] if args.checkpoint else [0, 1, 2])
    if args.batch_size < 1 or args.max_len < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("batch size and max length must be positive; seeds must be distinct")
    if args.checkpoint and len(args.seeds) != 1:
        parser.error("--checkpoint selects one model; use --checkpoint-template for several seeds")
    if args.report_only:
        summarize(args.out, args.seeds)
        return
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("GPU unavailable. In Colab select a GPU runtime; no CPU work was started.")
    paths = {seed: args.checkpoint or args.checkpoint_template.format(seed=seed) for seed in args.seeds}
    if len(set(map(os.path.abspath, paths.values()))) != len(paths):
        parser.error("each seed must use a different checkpoint path")
    missing = [path for path in paths.values() if not os.path.isfile(path)]
    if missing and not args.train_missing:
        parser.error(f"missing checkpoints: {missing}. Recover them or explicitly use --train-missing.")
    device = get_device()
    data = load_coco_dominant10(args.data_root)
    settings = {"max_len": args.max_len, "beam_sizes": list(BEAM_SIZES),
                "decoder_version": "batched_raw_prefix_v1",
                "dataset_revision": REVISION, "prefix_pruning": "cumulative log-probability",
                "ranking_length": "predicted tokens including eos, excluding bos",
                "metric_length": "decoded tokens excluding bos, eos and pad",
                "unfinished_policy": "use truncated prefixes only if no caption finished"}
    for seed, path in paths.items():
        if not os.path.isfile(path):
            recover_checkpoint(path, seed, data)
        digest = checkpoint_hash(path)
        run_path = os.path.join(args.out, "runs", f"seed{seed}.json")
        if os.path.isfile(run_path):
            saved = load_json(run_path)
            if saved["checkpoint_sha256"] != digest or saved["settings"] != settings or saved["seed"] != seed:
                raise ValueError(f"cached run differs from the checkpoint/settings: {run_path}; use another --out")
            print(f"Seed {seed}: reusing completed decoding", flush=True)
            continue
        model, vocab = load_captioner(path, device, data)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "seed" in checkpoint and checkpoint["seed"] != seed:
            raise ValueError(f"checkpoint belongs to seed {checkpoint['seed']}, not {seed}")
        recovery = {key: checkpoint[key] for key in ("recovered_for", "history", "torch_version", "device")
                    if key in checkpoint}
        del checkpoint
        print(f"Seed {seed}: {path}, device {device}", flush=True)
        results = decode_run(model, vocab, data, args)
        atomic_json({"seed": seed, "checkpoint": path, "checkpoint_sha256": digest,
                     "device": str(device), "torch_version": str(torch.__version__),
                     "settings": settings, "checkpoint_provenance": recovery, "results": results}, run_path)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    summarize(args.out, args.seeds)


if __name__ == "__main__":
    main()
