from torchvision.datasets import CIFAR10
from torchvision import transforms

tfm = transforms.Compose([transforms.ToTensor()])
cifar = CIFAR10(root="../data", train=True, download=True, transform=tfm)
print("Train samples:", len(cifar))     #should be 50,000

test = CIFAR10(root="../data", train=False, download=True, transform=tfm)
print("Test samples:", len(test))       #should be 10,000

x0, y0 = cifar[0]
print("One sample tensor shape:", x0.shape) #torch.Size([3, 32, 32])
print("One label:", y0)                 #int in [0..9]