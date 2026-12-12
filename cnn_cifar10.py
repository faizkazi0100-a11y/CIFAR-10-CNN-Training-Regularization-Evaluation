
import copy
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
import torchvision

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 50
MIN_EPOCHS = 10
PATIENCE = 7
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
VAL_SIZE = 5_000
DATA_DIR = "./data"
OUTPUT_DIR = Path("./results")

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders():
    train_tf = torchvision.transforms.Compose([
        torchvision.transforms.RandomCrop(32, padding=4),
        torchvision.transforms.RandomHorizontalFlip(),
        torchvision.transforms.RandomRotation(15),
        torchvision.transforms.RandomAffine(degrees=0, scale=(0.9, 1.1)),
        torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    eval_tf = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    train_aug = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    train_clean = torchvision.datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_tf)
    test_set = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_tf)

    indices = np.random.permutation(len(train_aug))
    val_idx, train_idx = indices[:VAL_SIZE], indices[VAL_SIZE:]

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(Subset(train_aug, train_idx), BATCH_SIZE, shuffle=True,
                              num_workers=2, pin_memory=pin)
    val_loader = DataLoader(Subset(train_clean, val_idx), BATCH_SIZE, shuffle=False,
                            num_workers=2, pin_memory=pin)
    test_loader = DataLoader(test_set, BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=pin)
    return train_loader, val_loader, test_loader


def conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class CNN(nn.Module):

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, 0.10),
            conv_block(32, 64, 0.20),
            conv_block(64, 128, 0.30),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            preds = outputs.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            correct += (preds == labels).sum().item()
            n += images.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

    return (total_loss / n, correct / n,
            torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy())


def train(model, train_loader, val_loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_loss, best_weights, epochs_without_improvement = float("inf"), None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc, _, _ = run_epoch(model, val_loader, criterion)
        scheduler.step(va_loss)

        for key, value in zip(history, (tr_loss, va_loss, tr_acc, va_acc)):
            history[key].append(value)
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
              f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
              f"lr {optimizer.param_groups[0]['lr']:.1e}")

        if va_loss < best_loss:
            best_loss = va_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch >= MIN_EPOCHS and epochs_without_improvement >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (best val loss {best_loss:.4f})")
            break

    model.load_state_dict(best_weights)
    return history


def plot_history(history, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric, title in zip(axes, ("loss", "acc"), ("Loss", "Accuracy")):
        ax.plot(history[f"train_{metric}"], label="train")
        ax.plot(history[f"val_{metric}"], label="validation")
        ax.set(title=title, xlabel="Epoch", ylabel=title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(xticks=range(len(CLASS_NAMES)), yticks=range(len(CLASS_NAMES)),
           xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted label", ylabel="True label", title="Confusion Matrix (Test Set)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    threshold = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(model, test_loader) -> None:
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, preds, labels = run_epoch(model, test_loader, criterion)
    print(f"\nTest loss: {test_loss:.4f} | Test accuracy: {test_acc:.4f}\n")

    report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
    print(report)
    (OUTPUT_DIR / "classification_report.txt").write_text(report)

    plot_confusion_matrix(confusion_matrix(labels, preds), OUTPUT_DIR / "confusion_matrix.png")


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Using device: {DEVICE}")

    train_loader, val_loader, test_loader = build_dataloaders()
    model = CNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    print(model)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}\n")

    history = train(model, train_loader, val_loader)
    plot_history(history, OUTPUT_DIR / "training_curves.png")
    evaluate(model, test_loader)

    torch.save(model.state_dict(), OUTPUT_DIR / "cnn_cifar10.pt")
    print(f"\nArtifacts saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
