# Day 3 Notes - Pobability and CPU Performance (no CUDA)

##Prabability
- Coin flip P(H) emperical ≈ 0.4983 95%CI = (0.4885, 0.5081) - matches 0.5 within CI
- Two dice P(sum=7) emperical ≈ 0.1683 - close to 1/6 (0.1667).
- Urn conditional prob emperical ≈ 0.5983 - matches theory 0.6.

**Takeaway:** Mote Carlo estimates converage to theory as trails grow; use CIs to gauge uncertainity.

## CPU Performance
## Vectorization

- Loop sum: 0.4412236213684082 s
- NumPy sum: 0.10935735702514648 s
- Torch sum: 0.04960465431213379 s

**Takeaway:** Vectorized ops (NumPy/Torch) use optimized C/BLAS, massive faster than Python loops.

### Matrix Multiply
- Matmul 3000x3000: 0.5306835174560547 s

**Takeawayas:** Even without GPU, BLAS makes matmul fast enough for small/madium experiments.

## DAtaLoader throughput
- Best setting (BS= 256, workers=2):  16031.9 images/sec

**Takeaway:** Tuning batch size and worker improves input pipeline speed on CPU.

## Big picture
- You don't need to learn CUDA to learn ML foundations.
- Probility experimentation: Monte Carlo + confidence intervals build intution you'll reuse in training/eval.
- Performance: prefer vectorized ops; tune DataLoader for better CPU throughput.