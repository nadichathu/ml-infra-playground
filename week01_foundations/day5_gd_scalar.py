# day5_gd_scalar.py
# Goal: build intuition - run vanilla gradient descent on a simple function.

import math
import random

# We'll minimize a 1D quadratic: f(w) = (w - 3)^2
# True minimum is at w* = 3, f(w*) = 0
def f(w):
    return (w - 3.0) ** 2

def grad_f(w):
    # derivative: d/dw (w - 3)^2 = 2*(w - 3)
    return 2.0 * (w - 3.0)

# Initialize w somewhere random
w = random.uniform(-5, 5)
lr = 0.1  # learning rate
steps = 40

print(f"Start: w={w:.3f}, f(w)={f(w):.6f}")

for t in range(1, steps + 1):
    g = grad_f(w)           # compute gradient at current w
    w = w - lr * g          # gradient descent update
    if t % 5 == 0:
        print(f"step {t:02d}: w={w:.4f}, f(w)={f(w):.6f}, grad={g:.4f}")

print(f"End:   w={w:.3f}, f(w)={f(w):.6f}")
