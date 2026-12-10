# Deep Learning 2026-27: Course Project (Group 51)

Image classification (Part 2) and image captioning (Part 3) on COCO-Dominant10-64. The report is in `report/main.tex`.

## Setup

Python 3.10 or newer, then, from this directory:

```
pip install -r requirements.txt
python load_data.py
```

The second command downloads the dataset (about 80 MB) into `data/`. Part 2 runs on a laptop CPU.

## Files

| File | Origin | Purpose |
|---|---|---|
| `load_data.py`, `data.py`, `train.py`, `metrics.py` | Skeleton | Data loading, data loaders, training loop with early stopping, metrics |
| `common.py` | Group | Shared classification protocol (training, evaluation), statistics and output helpers |
| `models.py` | Group | Configurable MLP (`hidden_sizes=()` gives the linear model) |
| `q2_1_linear.py` | Group | Q2.1: data statistics, linear baseline and its learning curves |
| `q2_2_mlp.py` | Group | Q2.2: MLP hyperparameter search on validation, learning curves, comparison with the baseline |
| `q2_3_study.py` | Group | Q2.3: controlled depth, width and dropout study, per-class accuracy and confusion matrix |
| `q2_4_inductive.py` | Group | Q2.4: first-layer weights as images, shifted test images, pixel permutation |
| `CNN.py` | Group | Q2.5: CNN |
| `captioning.py` | Group | Part 3: tokenizer, vocabulary, captioning model, loss, training, decoding and caption metrics |
| `q3_1_text.py` | Group | Q3.1: vocabulary, `<unk>` rate, caption lengths and padding |
| `q3_2_captioner.py` | Group | Q3.2: MLP encoder + GRU decoder, loss/perplexity curves, BLEU-4, example captions |
| `cnn_model.py` | Group | Importable CNN of Q2.5 and the paths of the Q3.3 classifier checkpoints |
| `q3_3_pretrain.py` | Group | Q3.3: pretrains the MLP and CNN encoders on classification (one per seed) |
| `q3_3_analysis.py` | Group | Q3.3: MLP vs CNN, frozen vs joint encoders, class mention, linear probe, correlations |
| `q3_4_decoding.py` | Group | Q3.4(a): greedy vs beam search (1, 3, 5), raw and length-normalized scores; no training |
| `report/` | Group | Report (`main.tex`, `references.bib`) |

Changes to the skeleton code: none.

## Reproducing the results

| Question | Command | Approximate CPU time | Seeds |
|---|---|---|---|
| Q2.1 | `python q2_1_linear.py` | A few minutes | 0, 1, 2 |
| Q2.2 | `python q2_2_mlp.py` | About 30 min | 0, 1, 2 |
| Q2.3 | `python q2_3_study.py` | About 35 min | 0, 1, 2 |
| Q2.4 | `python q2_4_inductive.py` | About 20 min | 0, 1, 2 |
| Q2.5 | `python CNN.py` | | 0, 1, 2 |
| Q3.1 | `python q3_1_text.py` | Under a minute | — |
| Q3.2 | `python q3_2_captioner.py` | About 10 min on a GPU; several hours on a CPU | 0, 1, 2 |
| Q3.3 | `python q3_3_pretrain.py`, then `python q3_3_analysis.py` | GPU recommended | 0, 1, 2 |
| Q3.4(a) | `python q3_4_decoding.py` | Decoding only; no training | Saved Q3.2 seed 0 |

Q2.1 to Q2.4 write `results.json`, LaTeX tables (`table_*.tex`) and figures to
`results/<question>/`; Q2.5 writes its learning curves to `results/q2_5/`. Run the questions in
order: Q2.2 compares with the Q2.1 results, Q2.3 reads `results/q2_2/best_config.json`, and
Q2.4 reads the selected configurations of Q2.1 and Q2.2 (`results/q2_*/best_config.json`). Q2.2 and Q2.4 accept `--quick` (two epochs) to check that the
code runs.

Q3.2 reads the encoder architecture selected in Q2.2 (`results/q2_2/best_config.json`) and
saves the model of its first seed, with its vocabulary, to `checkpoints/` (used by Q3.4; not
submitted). Q3.2 accepts `--quick` (two epochs, no checkpoint). We ran Q3.2 on a Google Colab
T4 GPU; on a CPU the same command takes several hours, and GPU and CPU runs can differ
slightly. Loaded on a CPU, the saved seed-0 model gives the same validation loss and BLEU-4 as
on the GPU.

Q3.4(a) loads `checkpoints/q3_2_seed0.pt`. Full checkpoints include the weights, architecture
and vocabulary. Raw state dictionaries are also accepted: the architecture and frequency
threshold come from `results/q3_2/results.json`, and the vocabulary is rebuilt deterministically
from the training captions only.
If Q3.2 was run on Colab, copy that checkpoint here; it is not included in Git. For another
location, use `python q3_4_decoding.py --checkpoint PATH`. This command never trains.
It compares greedy with beam sizes 1, 3 and 5 on validation and test, using both cumulative
log-probability and log-probability divided by length to rank finished captions. Prefixes
are always pruned by cumulative log-probability. Ranking length includes `<eos>` and excludes
`<bos>`; reported average length excludes special tokens. Finished captions are not extended;
if none finishes within 20 predicted tokens, the remaining truncated prefixes are ranked.
Beam 1 follows greedy, so its captions are reused for both scores. All settings use the same
weights, image normalization and length limit. The command writes metrics and captions to
`results/q3_4/results.json` and the report table to `results/q3_4/table_decoding.tex`.
The report includes this table and discusses the observed trade-offs. The saved results use
CPU decoding of the original Q3.2 seed-0 weights; the greedy metrics and all eight saved
examples match that run exactly. This is a comparison using one fixed checkpoint.
Optional arguments: `--data-root PATH`, `--out PATH`, `--batch-size N`,
`--max-len N` (default 20).

All model selection uses the validation set; the test set is used only to report the final
results. Results are mean ± sample standard deviation (n − 1) over seeds 0, 1 and 2, computed
with PyTorch.

Q2.3 compares the selected Q2.2 configuration with three one-factor changes: one fewer hidden
layer, half the hidden width, and dropout disabled. All runs use 30 full epochs without early
stopping; each run restores its best-validation checkpoint. Only the configuration with the
highest mean validation accuracy is evaluated on test. To regenerate the Q2.3 tables and figures
without training, run `python q2_3_study.py --report-only`. Use `--data-root PATH` if the dataset
is stored elsewhere.

## Software

Only `torch`, `torchvision.transforms`, `matplotlib`, `tqdm` and the skeleton code are used.
No `numpy`, `scikit-learn`, pretrained weights or high-level training frameworks. `pyarrow` and
`Pillow` are used only inside `load_data.py`.
