"""Q3.3: importable CNN encoder (same class as in CNN.py, which cannot be imported because it
trains at import time) and the paths of the pretrained classifier checkpoints."""

import os

from torch import nn

CNN_KWARGS = dict(conv_channels=(128, 128), dropout=0.2)
# Classification training of the CNN (Adam, lr 3e-4, dropout 0.2 as in CNN.py), with early stopping.
CNN_CONFIG = {"optimizer": "adam", "lr": 3e-4, "weight_decay": 0.0, "schedule": "constant",
              "batch_size": 64, "epochs": 20, "patience": 5}


class CNN(nn.Module):
    def __init__(self, in_channels=3, conv_channels=(128, 128), n_classes=10, dropout=0.2, size=64):
        super().__init__()
        layers = []
        c = in_channels
        for out in conv_channels:
            layers.append(nn.Conv2d(c, out, kernel_size=3, padding=1))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))      # halves height and width
            c = out
            size //= 2
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(c * size * size, n_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_cnn(config=None):
    return CNN(**CNN_KWARGS)


def results_dir(quick=False):
    return os.path.join("results", "q3_3_quick" if quick else "q3_3")


def checkpoint_path(kind, seed, quick=False):
    """Pretrained classifier ('mlp' or 'cnn') of a seed (checkpoints are not submitted)."""
    return os.path.join("checkpoints", "q3_3_quick" if quick else "q3_3", f"{kind}_seed{seed}.pt")
