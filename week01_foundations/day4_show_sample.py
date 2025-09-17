import matplotlib.pyplot as plt
import torch
from torchvision.datasets import CIFAR10
from torchvision import transforms

# 1) Transform: just ToTensor (no normalization yet)
tfm = transforms.Compose([transforms.ToTensor()])

# 2) Load CIFAR-10 train set
cifar = CIFAR10(root="../data", train=True, download=True, transform=tfm)

# 3) Pick one sample
x0, y0 = cifar[0]      # x0 = image tensor, y0 = label number

print("Tensor shape:", x0.shape)   # [3, 32, 32]
print("Label (int):", y0)
print("Raw tensor slice:\n", x0[:, :2, :4])  # tiny slice to inspect

# 4) Convert tensor back to image format
img = x0.permute(1, 2, 0).numpy()  # reshape [3,32,32] -> [32,32,3]

# 5) CIFAR-10 label names
classes = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# 6) Show with matplotlib
plt.imshow(img)
plt.title(f"Label: {classes[y0]} ({y0})")
plt.axis("off")
plt.show()
