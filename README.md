# Deep Learning 2026-27: Course Project (Group 51)

Image classification (Part 2) and image captioning (Part 3) on COCO-Dominant10-64. The report is `report/main.pdf` (LaTeX source `report/main.tex`).

We are Tomás Mendes (ist199840), Gonçalo Rolo (ist1109785) and Gabriel Ferreira (ist1109802).
We contributed equally: one third each (approximately 33.3%). The report contains our
contribution statement and the collaboration/AI use checklist. Part 4 is not attempted.

## Setup

Python 3.10 or newer, then, from this directory:

```
pip install -r requirements.txt
python load_data.py
```

The second command downloads the dataset (about 80 MB) into `data/`. Part 2 runs on a laptop
CPU; a GPU is recommended for Q2.5 and Part 3.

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
| `CNN.py` | Group | Q2.5: CNN with the MLP training protocol, shifts and fixed-permutation retraining |
| `cnn_model.py` | Group | Importable CNN of Q2.5 and the paths of the Q3.3 classifier checkpoints |
| `captioning.py` | Group | Part 3: tokenizer, vocabulary, captioning model, loss, training, decoding and caption metrics |
| `q3_1_text.py` | Group | Q3.1: vocabulary, `<unk>` rate, caption lengths and padding |
| `q3_2_captioner.py` | Group | Q3.2: MLP encoder + GRU decoder, loss/perplexity curves, BLEU-4, example captions |
| `q3_3_analysis.py` | Group | Q3.3: classifier pretraining and MLP/CNN, frozen/joint captioner analysis |
| `q3_4_decoding.py` | Group | Q3.4(a): three-seed greedy/beam search comparison |
| `report/` | Group | Report (`main.tex`, `references.bib`) |

Changes to the skeleton code: none.
"Group" identifies code maintained by the group. AI use is declared in the report checklist.

## Methodology

All model selection (hyperparameters, early stopping, architectures) uses the validation set;
the test set is used only to report the final results. Results are mean ± sample standard
deviation (n − 1) over seeds 0, 1 and 2, computed with PyTorch.

## Reproducing the results

| Question | Command | Runtime notes | Seeds |
|---|---|---|---|
| Q2.1 | `python q2_1_linear.py` | A few minutes | 0, 1, 2 |
| Q2.2 | `python q2_2_mlp.py` | About 30 min | 0, 1, 2 |
| Q2.3 | `python q2_3_study.py` | About 35 min | 0, 1, 2 |
| Q2.4 | `python q2_4_inductive.py` | About 20 min | 0, 1, 2 |
| Q2.5 | `python CNN.py --threads 4` | Six training runs; GPU recommended | 0, 1, 2 |
| Q3.1 | `python q3_1_text.py` | Under a minute | — |
| Q3.2 | `python q3_2_captioner.py` | About 10 min on a GPU; several hours on a CPU | 0, 1, 2 |
| Q3.3 | `python q3_3_analysis.py --stage all` | GPU recommended | 0, 1, 2 |
| Q3.4(a) | `python q3_4_decoding.py --seeds 0 1 2` | GPU recommended for decoding | Saved Q3.2 seeds 0, 1, 2 |

Each script writes its outputs to `results/<question>/`: `results.json`, LaTeX tables
(`table_*.tex`) and, where applicable, figures (`.pdf` and `.png`). Run the questions in order:

- Q2.2 compares with the Q2.1 results; Q2.3, Q2.5 and Q3.2 read the configuration selected in
  Q2.2 (`results/q2_2/best_config.json`); Q2.4 reads the selected configurations of Q2.1 and
  Q2.2 (`results/q2_*/best_config.json`).
- Q3.4 needs the checkpoints saved by Q3.2.
- Q2.2, Q2.4, Q2.5, Q3.2 and Q3.3 accept `--quick` (two epochs) to check that the code runs.
- Q2.3, Q2.5 and Q3.4 accept `--data-root PATH` if the dataset is stored elsewhere.

Checkpoints are saved under `checkpoints/` and are not submitted.

### Notes per question

**Q2.3.** Compares the selected Q2.2 configuration with three one-factor changes: one fewer
hidden layer, half the hidden width, and dropout disabled. All runs use 30 full epochs without
early stopping; each run restores its best-validation checkpoint. Only the configuration with
the highest mean validation accuracy is evaluated on test.

**Q2.5.** Keeps the CNN architecture (two 128-channel convolutions, dropout 0.2) and copies
the optimizer, learning rate, weight decay, schedule, batch size, maximum epochs and
early-stopping patience from `results/q2_2/best_config.json`. For each seed it trains on
original and on fixed-permutation images. The permutation seed (1234), the shared RGB spatial
permutation and the shifts (0, 1, 2, 3, 4, 6, 8 pixels; horizontal/vertical mean-fill and
horizontal circular) are the same as in Q2.4, and the training-set normalization statistics are
reused for every condition. Selection uses validation accuracy; test metrics are computed after
restoring the selected checkpoint. The Q2.1/Q2.2/Q2.4 results are reused for comparison.
Per-run metrics are saved in `results/q2_5/runs/` and completed runs with the same configuration
are reused when the command is repeated. Options: `--condition original|permuted`, `--seeds`,
`--checkpoint-dir`, `--out` and `--threads`. The saved runs used the CPU with four threads.

**Q3.2.** Uses the encoder architecture selected in Q2.2 and saves the model of each seed,
with its vocabulary, to `checkpoints/q3_2_seed{0,1,2}.pt` (used by Q3.4). We ran Q3.2 on a
Google Colab T4 GPU; GPU and CPU runs can differ slightly. Loaded on a CPU, the saved seed-0
model gives the same validation loss and BLEU-4 as on the GPU.

**Q3.3.** `--stage pretrain` trains the classification encoders, `--stage analysis` (the
default) trains the captioners and runs the analysis, and `--stage all` does both in that
order. `--pool` sets the average-pooled size of the CNN features (default 4).

**Q3.4(a).** Loads `checkpoints/q3_2_seed{0,1,2}.pt` (`--checkpoint PATH` for a single
checkpoint, `--checkpoint-template PATH_WITH_{seed}` for another directory) and compares greedy
decoding with beam sizes 1, 3 and 5, ranking finished captions by raw or length-normalized
log-probability. The decoding details are described in the report. Our original Q3.2 run kept
only the seed-0 weights, so seeds 1 and 2 were retrained on Colab with
`python q3_4_decoding.py --seeds 0 1 2 --train-missing --require-cuda`, which trains only
missing checkpoints with the configuration already selected in `results/q3_2/results.json`
(no new hyperparameter search). Their validation-loss histories and all three seeds' greedy
metrics match the Q3.2 results exactly. Per-seed results are saved in
`results/q3_4/runs/seedN.json` and the Colab environment (Tesla T4, PyTorch 2.14.1+cu130) in
`results/q3_4/environment.json`. Other options: `--out`, `--batch-size`, `--max-len`
(default 20).

## Rebuild tables and figures without training

The saved metrics regenerate these tables and figures without data or model weights:

```
python q2_3_study.py --report-only
python CNN.py --report-only
python q3_4_decoding.py --report-only
```

## Software

Only `torch`, `torchvision.transforms`, `matplotlib`, `tqdm` and the skeleton code are used.
No `numpy`, `scikit-learn`, pretrained weights or high-level training frameworks. `pyarrow` and
`Pillow` are used only inside `load_data.py`.

## Compile the report

With a LaTeX distribution installed:

```
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cd ..
```

The report uses the supplied 11 pt, A4, 2.5 cm margin template: 8 pages of main text and 13 in
total (references and appendices are outside the limit).

## Submission contents

The submission contains the report PDF, the source code, this README and the saved
results (tables, figures and metrics); the LaTeX sources are included for reproducibility.
It excludes `data/`, `checkpoints/`, `.venv/`, `.git/`, `__pycache__/` and LaTeX build files.
