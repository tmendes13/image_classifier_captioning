import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from train import set_seed, to_device
from data import image_loaders, channel_stats
from load_data import load_coco_dominant10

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
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c * size * size, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))

@torch.no_grad()
def evaluate_metrics(model, loader):
    model.eval()
    device = next(model.parameters()).device
    correct = total = 0
    loss_sum = 0.0
    for batch in loader:
        x, y = to_device(batch, device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total, loss_sum / total

def loss_fn(model, batch):
    x, y = batch
    return F.cross_entropy(model(x), y)

data = load_coco_dominant10()
mean, std = channel_stats(data["train"]["images"])
train_loader, val_loader, test_loader = image_loaders(data, batch_size=64, mean=mean, std=std)

seeds = [0, 1, 2]
histories = []
best_validation_metrics = []
best_test_metrics = []
epochs = 5
for seed in seeds:
    set_seed(seed)

    model = CNN(conv_channels=(128, 128), dropout=0.2)
    if seed == 0:
        print("Trainable parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    opt = optim.Adam(model.parameters(), lr=3e-4)
    history = {"val_acc": [], "val_loss": [], "test_acc": [], "test_loss": []}
    best_val_acc = float("-inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        num_batches = 0
        for batch in train_loader:
            loss = loss_fn(model, to_device(batch, next(model.parameters()).device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            num_batches += 1

        val_acc, val_loss = evaluate_metrics(model, val_loader)
        test_acc, test_loss = evaluate_metrics(model, test_loader)
        history["val_acc"].append(val_acc)
        history["val_loss"].append(val_loss)
        history["test_acc"].append(test_acc)
        history["test_loss"].append(test_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"Seed {seed} | Epoch {epoch:2d} | Train Loss: {total_loss / num_batches:.4f} | "
              f"Validation Accuracy: {100 * val_acc:.2f}% | Validation Loss: {val_loss:.4f} | "
              f"Test Accuracy: {100 * test_acc:.2f}% | Test Loss: {test_loss:.4f}")

    model.load_state_dict(best_state)
    best_val_acc, best_val_loss = evaluate_metrics(model, val_loader)
    best_test_acc, best_test_loss = evaluate_metrics(model, test_loader)
    best_validation_metrics.append((best_val_acc, best_val_loss))
    best_test_metrics.append((best_test_acc, best_test_loss))
    histories.append(history)
    print(f"Seed {seed} | Best-checkpoint validation accuracy: {100 * best_val_acc:.2f}% | "
          f"Test accuracy: {100 * best_test_acc:.2f}%")

mean_acc = sum(acc for acc, _ in best_test_metrics) / len(best_test_metrics)
print(f"\nMédia Test Accuracy: {100 * mean_acc:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for ax, key, title, ylabel, scale in (
    (axes[0], "loss", "Cross-Entropy Loss", "Loss", 1),
    (axes[1], "acc", "Accuracy", "Accuracy (%)", 100),
):
    for split, label, color in (("test", "testing", "C0"),
                                ("val", "validation", "C1")):
        values = torch.tensor([history[f"{split}_{key}"] for history in histories],
                              dtype=torch.float64) * scale 
        mean, std = values.mean(0), values.std(0)
        epoch_numbers = list(range(1, epochs + 1))
        ax.plot(epoch_numbers, mean.tolist(), label=label, color=color)
        ax.fill_between(epoch_numbers, (mean - std).tolist(), (mean + std).tolist(),
                        alpha=0.18, color=color)
    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")

plot_path = Path(__file__).resolve().parent / "results" / "q2_5" / "curves.png"
plot_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(plot_path, dpi=150)
print(f"Saved validation/test metric plot to {plot_path}")
plt.close(fig)
