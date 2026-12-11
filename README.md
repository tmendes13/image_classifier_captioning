# Deep Learning 2026-27: Course Project (Group 51)

Image classification (Part 2) and image captioning (Part 3) on COCO-Dominant10-64. The report is in `report/main.tex`.

We are Tomás Mendes (ist199840), Gonçalo Rolo (ist1109785) and Gabriel Ferreira (ist1109802).
We contributed equally: one third each (approximately 33.3%). The report contains our
contribution statement. The collaboration/AI checklist is blank pending completion by the group.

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
| `CNN.py` | Group | Q2.5: CNN with the MLP training protocol, shifts and fixed-permutation retraining |
| `captioning.py` | Group | Part 3: tokenizer, vocabulary, captioning model, loss, training, decoding and caption metrics |
| `q3_1_text.py` | Group | Q3.1: vocabulary, `<unk>` rate, caption lengths and padding |
| `q3_2_captioner.py` | Group | Q3.2: MLP encoder + GRU decoder, loss/perplexity curves, BLEU-4, example captions |
| `cnn_model.py` | Group | Importable CNN of Q2.5 and the paths of the Q3.3 classifier checkpoints |
| `q3_3_analysis.py` | Group | Q3.3: classifier pretraining and MLP/CNN, frozen/joint captioner analysis; selectable stages |
| `q3_4_decoding.py` | Group | Q3.4(a): three-seed greedy/beam comparison; optional recovery of missing Q3.2 weights |
| `report/` | Group | Report (`main.tex`, `references.bib`) |

Changes to the skeleton code: none.
"Group" identifies code maintained by the group. AI assistance must be documented in the report checklist before submission.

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

Q2.1 to Q2.4 write `results.json`, LaTeX tables (`table_*.tex`) and figures to
`results/<question>/`; Q2.5 writes metrics, three tables and learning/shift curves to `results/q2_5/`. Run the questions in
order: Q2.2 compares with the Q2.1 results, Q2.3 reads `results/q2_2/best_config.json`, and
Q2.4 reads the selected configurations of Q2.1 and Q2.2 (`results/q2_*/best_config.json`). Q2.2 and Q2.4 accept `--quick` (two epochs) to check that the
code runs.

Q2.5 keeps the existing CNN architecture (two 128-channel convolutions, dropout 0.2) and
copies the optimizer, learning rate, weight decay, schedule, batch size, maximum epochs and
early-stopping patience from `results/q2_2/best_config.json`. It trains on original and
fixed-permutation images for each seed. The permutation seed (1234), shared RGB spatial
permutation and shifts (0, 1, 2, 3, 4, 6, 8 pixels; horizontal/vertical mean-fill and horizontal
circular) are the same as Q2.4. Training-set normalization statistics are reused for every
condition. Selection uses validation accuracy; test metrics are computed after restoring the
selected checkpoint. The Q2.1/Q2.2/Q2.4 baseline results are reused for comparison.

Each completed training run is saved under `checkpoints/q2_5/` (not submitted); individual
metrics are under `results/q2_5/runs/`. Repeating the command reuses completed training when
its configuration matches. Use `--condition original` or `--condition permuted` and `--seeds`
for individual runs, or `python CNN.py --report-only` to rebuild tables and figures from the
saved metrics without training. `--quick` uses two epochs and separate directories;
`--data-root`, `--out`, `--checkpoint-dir` and `--threads` configure paths and CPU execution.
The saved Q2.5 runs use CPU execution with four threads and record their PyTorch version.
The shared CNN implementation is in `cnn_model.py`; the Q3.3 pretraining protocol is unchanged.

Q3.2 reads the encoder architecture selected in Q2.2 (`results/q2_2/best_config.json`) and
saves the model of each seed, with its vocabulary, to `checkpoints/` (used by Q3.4; not
submitted). Q3.2 accepts `--quick` (two epochs, no checkpoint). We ran Q3.2 on a Google Colab
T4 GPU; on a CPU the same command takes several hours, and GPU and CPU runs can differ
slightly. Loaded on a CPU, the saved seed-0 model gives the same validation loss and BLEU-4 as
on the GPU.

Q3.3 uses a single file. Run `python q3_3_analysis.py --stage pretrain` to train the
classification encoders, `python q3_3_analysis.py --stage analysis` for captioning and analysis,
or `python q3_3_analysis.py --stage all` for both in that order. The default stage is
`analysis`, preserving the previous behaviour of `python q3_3_analysis.py`. Existing arguments
`--seeds`, `--pool` (analysis only) and `--quick` retain their defaults. Training algorithms,
hyperparameters, checkpoints and result paths are unchanged.

Q3.4(a) loads `checkpoints/q3_2_seed{0,1,2}.pt`. Full checkpoints include the weights, architecture
and vocabulary. Raw state dictionaries are also accepted: the architecture and frequency
threshold come from `results/q3_2/results.json`, and the vocabulary is rebuilt deterministically
from the training captions only.
If Q3.2 was run on Colab, copy those checkpoints here; they are not included in Git.
The older Q3.2 code only saved the first seed. To recover missing weights on a GPU, run
`python q3_4_decoding.py --seeds 0 1 2 --train-missing --require-cuda`. This explicitly
trains only missing checkpoints with the already selected configuration stored in
`results/q3_2/results.json`; it does not repeat the learning-rate search or overwrite Q3.2
results. The original seed-0 checkpoint is reused. Recovered models use the same protocol
but may differ numerically from the original GPU runs; training histories and software/device
provenance are saved with their weights.
Without `--train-missing`, the script only decodes and stops if a checkpoint is missing.
`--require-cuda` stops before downloading data or training if no GPU is available.
For a single checkpoint, use `python q3_4_decoding.py --checkpoint PATH` (defaults to seed 0;
specify `--seeds N` for another seed). Use `--checkpoint-template PATH_WITH_{seed}` for
several checkpoints in another directory.
It compares greedy with beam sizes 1, 3 and 5 on validation and test, using both cumulative
log-probability and log-probability divided by length to rank finished captions. Prefixes
are always pruned by cumulative log-probability. Ranking length includes `<eos>` and excludes
`<bos>`; reported average length excludes special tokens. Finished captions are not extended;
if none finishes within 20 predicted tokens, the remaining truncated prefixes are ranked.
Beam 1 follows greedy, so its captions are reused for both scores. All settings within each seed
use the same weights, image normalization and length limit. Beam search batches independent
images and computes both final rankings from one search per beam size.
Individual metrics and captions are saved atomically to `results/q3_4/runs/seedN.json`, with
checkpoint hashes; matching completed runs are reused on restart. After all requested seeds
finish, `results/q3_4/results.json` and `table_decoding.tex` report mean and sample standard
deviation across seeds, including diversity counts (counts are computed within each seed).
`python q3_4_decoding.py --report-only` rebuilds the summary/table without data or models.
The saved three-seed results were executed on a Google Colab Tesla T4 with PyTorch
2.14.1+cu130. Seed 0 uses the original checkpoint; the recovered seeds 1 and 2 restore epochs
10 and 11. Their validation-loss histories and all three seeds' greedy metrics exactly
match the original Q3.2 results. Raw beam 5 wins on mean validation BLEU-4 (10.72 +/- 0.65);
on test it obtains 9.99 +/- 0.45, compared with greedy's 8.72 +/- 0.52.
The report contains the three-seed comparison and discussion. Saved checkpoint paths in the
run metadata identify their Colab execution location; cache validation uses weight hashes,
so copying the weights and results to this project preserves restart support.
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

## Rebuild outputs without training

The saved metrics can regenerate these tables and figures without loading model weights:

```powershell
python q2_3_study.py --report-only
python CNN.py --report-only
python q3_4_decoding.py --report-only
```

These commands use the saved JSON files. To reproduce experiments from scratch, run the
question commands in order as listed above. A fresh copy downloads the pinned dataset;
Q3.2 saves all three checkpoints and Q3.3 pretrains its own classification encoders.
External pretrained weights are not used. Software/hardware can affect numerical results;
Q2.5 records PyTorch in its per-seed runs and Q3.4 records the Colab environment in
`results/q3_4/environment.json`.

## Compile and submit

With a LaTeX distribution installed, compile from the report directory:

```powershell
cd report
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
cd ..
```

The report uses the supplied 11 pt, A4, 2.5 cm margin template. The checked PDF has
8 pages of main text and 13 total; references and appendices are outside the limit.
Part 4 is not attempted.
The equal contribution paragraph is filled in. The collaboration/AI checklist remains unanswered
and must be completed by the group before submission.

Submit one `Group51.zip` to Fenix containing the report PDF, source code, this README and
the saved result tables/figures/metrics. LaTeX sources are included for reproducibility.
Exclude `data/`, `checkpoints/`, `.venv/`, `.git/`, `__pycache__/`, quick-run outputs and
LaTeX build files. Checkpoints remain available locally but are not part of the submission.
