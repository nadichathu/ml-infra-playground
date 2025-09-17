# Day 1 Notes — Linear Algebra & PyTorch

Today I learned that **matrix multiplication is not just arithmetic**, it represents **chaining linear transformations**.

- A vector can be transformed (rotated, scaled, stretched) by multiplying with a matrix.
- If I have two matrices A and B:
  - Applying B to a vector `v` → gives a new vector.
  - Then applying A → transforms it again.
  - Multiplying A @ B gives a new matrix C, which does both steps in one shot: C v = A(Bv).

Example:
A = [[1,2],[3,4]], B = [[5,6],[7,8]]
A @ B = [[19,22],[43,50]]
This means the combined transform is a single matrix that “compresses” both actions.

In PyTorch:
```python
import torch
A = torch.tensor([[1.,2.],[3.,4.]])
B = torch.tensor([[5.,6.],[7.,8.]])
print(torch.matmul(A,B))

Result:
tensor([[19., 22.],
        [43., 50.]])
		
Takeaway:
Matrix multiplication = combining transformations.
torch.matmul is how PyTorch does it efficiently.