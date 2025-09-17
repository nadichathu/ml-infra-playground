import time, math             # import time for timing, math for any math ops (not used much here)
import numpy as np            # import NumPy (scientific array library)
import torch                  # import PyTorch (deep learning + tensor library)

# Use all CPU cores that PyTorch/NumPy can leverage for speed
print("Torch threads:", torch.get_num_threads())

# 1) Sum of N random numbers (Python loop vs NumPy vs Torch)
N = 5_000_000                 # number of random numbers to generate (5 million)

# --- Pure Python loop (slow) ---
t0 = time.time()              # record start time
s = 0.0                       # running sum
import random                 # Python built-in random number generator
for _ in range(N):            # loop N times
    s += random.random()      # add one random float (0–1)
print("Loop sum     :", time.time() - t0, "s")  # elapsed time for loop

# --- NumPy vectorized ---
t0 = time.time()              # start timing
a = np.random.rand(N).sum()   # generate N random numbers in one call and sum them (fast, in C)
print("NumPy sum    :", time.time() - t0, "s")  # elapsed time for NumPy

# --- PyTorch vectorized (CPU) ---
t0 = time.time()              # start timing
b = torch.rand(N).sum()       # generate N random numbers with PyTorch tensor API and sum
print("Torch sum    :", time.time() - t0, "s")  # elapsed time for Torch

# 2) Matrix multiply (sizes chosen to fit comfortably in memory)
# float32 memory cost guide:
# 2000x2000 ~ 16 MB per matrix; 4000x4000 ~ 64 MB
M = 3000                      # matrix size: 3000x3000

t0 = time.time()              # start timing
A = torch.randn(M, M)         # create random matrix A of size MxM
B = torch.randn(M, M)         # create random matrix B of size MxM
C = A @ B                     # matrix multiplication (optimized BLAS under the hood)
print(f"Matmul {M}x{M}:", time.time() - t0, "s   C.shape=", tuple(C.shape))
# prints runtime and confirms C has shape (M, M)
