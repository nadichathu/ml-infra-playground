# day3_dataloader_bench.py  (Windows-safe)
import os, time
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---- Configurable knobs ----
BATCH_SIZES = (32, 64, 128, 256)
WORKERS_TO_TRY = (0, 1, 2, 4)
LIMIT_BATCHES = 200

# Small deterministic transform
TFM = transforms.Compose([transforms.ToTensor()])

def make_loader(trainset, batch_size, num_workers):
    """Create a DataLoader with given params."""
    return DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,          # GPU-only benefit; keep False on CPU
        persistent_workers=(num_workers > 0)  # reuse workers between iterations
    )

def bench(trainset, batch_size, num_workers, limit_batches=LIMIT_BATCHES):
    """Measure images/sec for given DataLoader settings."""
    try:
        loader = make_loader(trainset, batch_size, num_workers)
        t0 = time.time()
        n = 0
        for i, (x, y) in enumerate(loader):
            # light dummy work
            _ = x.view(x.size(0), -1).mean()
            n += x.size(0)
            if i >= limit_batches:
                break
        dt = time.time() - t0
        ips = n / dt if dt > 0 else float("inf")
        print(f"BS={batch_size:4d} workers={num_workers:2d} -> {ips:8.1f} images/sec in {dt:.2f}s")
    except Exception as e:
        # If multiprocessing breaks, fall back to single-process
        print(f"BS={batch_size:4d} workers={num_workers:2d} -> ERROR ({e.__class__.__name__}). Falling back to workers=0.")
        if num_workers > 0:
            bench(trainset, batch_size, num_workers=0, limit_batches=limit_batches)

def main():
    # Windows-safe multiprocessing setup
    try:
        torch.multiprocessing.set_start_method("spawn", force=True)
    except RuntimeError:
        pass  # already set

    print("Torch threads:", torch.get_num_threads())

    # Build dataset ONCE at top level (fast) — safe to share with DataLoader
    trainset = datasets.MNIST(root="./data", train=True, download=True, transform=TFM)

    # Warm-up (stabilize caches, disk)
    print("Warming up…")
    bench(trainset, batch_size=64, num_workers=0, limit_batches=20)

    # Bench grid
    print("\nBenchmark:")
    for bs in BATCH_SIZES:
        for nw in WORKERS_TO_TRY:
            bench(trainset, batch_size=bs, num_workers=nw, limit_batches=LIMIT_BATCHES)

if __name__ == "__main__":  # <-- REQUIRED on Windows when using num_workers>0
    main()
