# day5_opt_compare_mnist.py
# Compare SGD (momentum) vs Adam on a small MNIST run (CPU-friendly).
# We keep everything tiny and well-commented.

import os, time, random
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

# -----------------------------
# 0) Reproducibility
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)

# -----------------------------
# 1) A tiny MNIST model (MLP) to keep CPU training fast
#    Input: 28x28 grayscale -> flatten -> MLP -> 10 classes
# -----------------------------
class SmallMLP(nn.Module):
    def __init__(self, hidden=128, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                  # [B, 1, 28, 28] -> [B, 784]
            nn.Linear(28*28, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes) # logits (no softmax)
        )

    def forward(self, x):
        return self.net(x)

# -----------------------------
# 2) Data: MNIST tensors + normalization
# -----------------------------
def get_loaders(data_root: str, batch_size: int = 256, num_workers: int = 2,
                subset_train: int = 10_000, subset_test: int = 2_000) -> Tuple[DataLoader, DataLoader]:
    # Basic transform: ToTensor -> Normalize
    tfm = transforms.Compose([
        transforms.ToTensor(),                  # [0,1]
        transforms.Normalize((0.1307,), (0.3081,))  # standard MNIST mean/std
    ])

    train_full = datasets.MNIST(root=data_root, train=True, download=True, transform=tfm)
    test_full  = datasets.MNIST(root=data_root, train=False, download=True, transform=tfm)

    # Subset for speed on CPU
    train_idx = list(range(min(subset_train, len(train_full))))
    test_idx  = list(range(min(subset_test, len(test_full))))

    train_set = Subset(train_full, train_idx)
    test_set  = Subset(test_full, test_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=False)
    return train_loader, test_loader

# -----------------------------
# 3) Train/Eval helpers
# -----------------------------
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss, total_correct, total_ex = 0.0, 0, 0
    for x, y in tqdm(loader, desc="Train", ncols=80):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * y.size(0)
        total_ex += y.size(0)

    return total_loss / total_ex, total_correct / total_ex

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, total_correct, total_ex = 0.0, 0, 0
    for x, y in tqdm(loader, desc="Eval ", ncols=80):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_loss += loss.item() * y.size(0)
        total_ex += y.size(0)
    return total_loss / total_ex, total_correct / total_ex

# -----------------------------
# 4) Single run function so we can swap optimizers
# -----------------------------
def run_experiment(optimizer_name: str, device: torch.device,
                   epochs: int = 2, lr: float = 1e-3, momentum: float = 0.9):
    print(f"\n=== {optimizer_name} ===")
    # Data
    data_root = os.path.join("..", "data")
    train_loader, test_loader = get_loaders(data_root, batch_size=256, num_workers=2)

    # Model / Loss
    model = SmallMLP(hidden=128, num_classes=10).to(device)
    loss_fn = nn.CrossEntropyLoss()

    # Optimizer
    if optimizer_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    elif optimizer_name == "Adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError("optimizer_name must be 'SGD' or 'Adam'")

    # Train
    best = 0.0
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = evaluate(model, test_loader, loss_fn, device)
        dt = time.time() - t0
        print(f"{optimizer_name}: train_loss={train_loss:.3f} acc={train_acc:.3f} | "
              f"val_loss={val_loss:.3f} acc={val_acc:.3f} | {dt:.1f}s")
        best = max(best, val_acc)
    return best

# -----------------------------
# 5) Main: run both optimizers, compare best accuracy
# -----------------------------
def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Tune learning rates a bit: SGD usually needs a higher LR than Adam
    best_sgd  = run_experiment(optimizer_name="SGD",  device=device, epochs=2, lr=0.1, momentum=0.9)
    best_adam = run_experiment(optimizer_name="Adam", device=device, epochs=2, lr=0.001)

    print(f"\nBest SGD  acc: {best_sgd:.3f}")
    print(f"Best Adam acc: {best_adam:.3f}")
    print("Note: Adam often converges faster initially; with tuning, SGD can match/beat Adam in the long run.")

if __name__ == "__main__":
    main()
