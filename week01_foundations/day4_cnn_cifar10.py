# cnn_cifar10.py  — CPU-only friendly CIFAR-10 trainer with detailed comments
import os, time, math, random
from typing import Tuple

import torch                           # PyTorch core
import torch.nn as nn                  # neural network layers
import torch.optim as optim            # optimizers (Adam/SGD)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm                  # progress bar

# -----------------------------
# 1) Reproducibility (same results each run)
# -----------------------------
def set_seed(seed: int = 42):
    random.seed(seed)                  # Python RNG
    torch.manual_seed(seed)            # PyTorch RNG (CPU)
    # If you later use CUDA, also set torch.cuda.manual_seed_all(seed)

# -----------------------------
# 2) Simple CNN model for CIFAR-10 (3×32×32 inputs, 10 classes)
#    Architecture is "LeNet-like" but with 3-channel input and a bit wider.
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        # Input: [B, 3, 32, 32]
        self.conv1 = nn.Conv2d(in_channels=3,  out_channels=32, kernel_size=3, padding=1)
        # -> [B, 32, 32, 32]
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        # -> [B, 64, 32, 32]
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)   # halves H,W
        # after 1 pool -> [B, 64, 16, 16]

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        # -> [B, 128, 16, 16]
        self.conv4 = nn.Conv2d(in_channels=128,out_channels=128, kernel_size=3, padding=1)
        # -> [B, 128, 16, 16]
        # after 2nd pool -> [B, 128, 8, 8]

        # Flattened size = 128 * 8 * 8 = 8192
        self.fc1 = nn.Linear(128*8*8, 256)
        self.fc2 = nn.Linear(256, num_classes)

        self.act = nn.ReLU(inplace=True)   # ReLU activation
        self.drop = nn.Dropout(p=0.25)     # Dropout for regularization

    def forward(self, x):
        # Block 1: two convs + pool
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.pool(x)

        # Block 2: two convs + pool
        x = self.act(self.conv3(x))
        x = self.act(self.conv4(x))
        x = self.pool(x)

        # Flatten: [B, 128, 8, 8] -> [B, 8192]
        x = x.view(x.size(0), -1)

        # Classifier head
        x = self.drop(self.act(self.fc1(x)))
        x = self.fc2(x)                  # logits (no softmax; CrossEntropyLoss expects raw logits)
        return x

# -----------------------------
# 3) Data transforms
#    - ToTensor: convert PIL image->tensor, scale to [0,1]
#    - Normalize: per-channel mean/std (CIFAR-10 standard)
# -----------------------------
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

def build_transforms(train: bool = True):
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),    # simple augmentation
            transforms.RandomCrop(32, padding=4),      # small random crop
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

# -----------------------------
# 4) Dataloaders
#    - batch_size: choose a CPU-friendly value; you measured good perf with larger batches
#    - num_workers: 2 on Windows/CPU is a good start (you benchmarked this!)
# -----------------------------
# def build_loaders(data_root: str, batch_size: int = 128, num_workers: int = 2) -> Tuple[DataLoader, DataLoader]:
#     train_set = datasets.CIFAR10(root=data_root, train=True,  download=True, transform=build_transforms(True))
#     test_set  = datasets.CIFAR10(root=data_root, train=False, download=True, transform=build_transforms(False))

DATA_ROOT = os.environ.get("DATA_ROOT", "data")  # default inside container: /workspace/data

def build_loaders(data_root: str, batch_size: int = 128, num_workers: int = 2):
    # try download=False first (no internet needed in container)
    try:
        train_set = datasets.CIFAR10(root=data_root, train=True,  download=False, transform=build_transforms(True))
        test_set  = datasets.CIFAR10(root=data_root, train=False, download=False, transform=build_transforms(False))
    except RuntimeError:
        # fallback if not found locally (only works if container can reach internet/certs ok)
        train_set = datasets.CIFAR10(root=data_root, train=True,  download=True,  transform=build_transforms(True))
        test_set  = datasets.CIFAR10(root=data_root, train=False, download=True,  transform=build_transforms(False))

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=False
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=False
    )
    return train_loader, test_loader

# -----------------------------
# 5) Training & evaluation helpers
# -----------------------------
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    """Run one training epoch. Returns (avg_loss, avg_accuracy)."""
    model.train()                         # enable dropout/batchnorm in train mode
    total_loss, total_correct, total_ex = 0.0, 0, 0

    pbar = tqdm(loader, desc="Train", ncols=80)
    for x, y in pbar:
        # move batch to device (CPU here)
        x, y = x.to(device), y.to(device)

        # forward pass: predictions
        logits = model(x)

        # compute loss
        loss = loss_fn(logits, y)

        # backward pass: zero grad -> backward -> step
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # metrics
        preds = logits.argmax(dim=1)     # predicted class indices
        correct = (preds == y).sum().item()
        total_correct += correct
        total_ex += y.size(0)
        total_loss += loss.item() * y.size(0)

        pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(total_correct/total_ex):.3f}")

    avg_loss = total_loss / total_ex
    avg_acc  = total_correct / total_ex
    return avg_loss, avg_acc

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Evaluate on validation/test set. Returns (avg_loss, avg_accuracy)."""
    model.eval()                          # eval mode disables dropout, uses running stats
    total_loss, total_correct, total_ex = 0.0, 0, 0

    pbar = tqdm(loader, desc="Eval ", ncols=80)
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)

        preds = logits.argmax(dim=1)
        correct = (preds == y).sum().item()
        total_correct += correct
        total_ex += y.size(0)
        total_loss += loss.item() * y.size(0)

        pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(total_correct/total_ex):.3f}")

    avg_loss = total_loss / total_ex
    avg_acc  = total_correct / total_ex
    return avg_loss, avg_acc

# -----------------------------
# 6) Main entry — build everything and run
# -----------------------------
def main():
    set_seed(42)

    # Device: keep generic, will be "cpu" on your laptop
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Paths & hyperparameters
    # data_root = os.path.join("..", "data")  # store datasets at project_root/data
    data_root = DATA_ROOT
    batch_size = 128                         # good starting point on CPU
    num_workers = 2                          # you measured this was fast
    epochs = 5                               # start small on CPU (5~10 min depending on machine)
    lr = 1e-3

    # Data
    train_loader, test_loader = build_loaders(data_root, batch_size, num_workers)

    # Model, loss, optimizer
    model = SimpleCNN(num_classes=10).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Train loop
    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = evaluate(model, test_loader, loss_fn, device)
        dt = time.time() - t0

        print(f"Epoch {epoch}: train_loss={train_loss:.3f} acc={train_acc:.3f} | "
              f"val_loss={val_loss:.3f} acc={val_acc:.3f} | {dt:.1f}s")

        # Save best checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            ckpt = {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc": best_acc,
                "epoch": epoch,
            }
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(ckpt, f"checkpoints/best_cifar10.pt")
            print(f"Saved new best checkpoint (acc={best_acc:.3f})")

    print("Training done. Best val acc:", f"{best_acc:.3f}")

if __name__ == "__main__":   # required on Windows when using num_workers>0
    main()
