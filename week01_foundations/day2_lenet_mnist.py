import torch                     # import PyTorch core library
import torch.nn as nn            # import neural network (nn) module with layers
from torch.utils.data import DataLoader          # DataLoader → creates batches, shuffles, loads data efficiently
from torchvision import datasets, transforms     # datasets & transforms → quick access to MNIST + preprocessing


# Define the LeNet model (inherits from nn.Module, the base class for all PyTorch models)
class LeNet(nn.Module):
    def __init__(self):
        super().__init__()       # call parent constructor to initialize the model

        # 1st convolution layer: input=1 channel (grayscale), output=6 feature maps, kernel size=5x5
        self.conv1 = nn.Conv2d(1, 6, 5)

        # Pooling layer: max pooling over 2x2 window, stride=2 → halves the width & height
        self.pool = nn.MaxPool2d(2, 2)

        # 2nd convolution layer: input=6 channels, output=16 channels, kernel size=5x5
        self.conv2 = nn.Conv2d(6, 16, 5)

        # Fully connected (dense) layer: input size = 16*4*4=256, output size = 120
        self.fc1 = nn.Linear(16*4*4, 120)

        # 2nd fully connected layer: input=120, output=84
        self.fc2 = nn.Linear(120, 84)

        # Final fully connected layer: input=84, output=10 (digits 0–9)
        self.fc3 = nn.Linear(84, 10)

    # Define the forward pass (how data flows through the network)
    def forward(self, x):
        # Input → conv1 → ReLU → pool
        x = self.pool(torch.relu(self.conv1(x)))

        # Then conv2 → ReLU → pool
        x = self.pool(torch.relu(self.conv2(x)))

        # Flatten the tensor: shape [batch, 16*4*4]
        x = x.view(-1, 16*4*4)

        # Fully connected layer 1 with ReLU
        x = torch.relu(self.fc1(x))

        # Fully connected layer 2 with ReLU
        x = torch.relu(self.fc2(x))

        # Final layer (logits for 10 classes, no activation because CrossEntropyLoss expects raw scores)
        x = self.fc3(x)

        return x                 # return model output (batch_size × 10)


# Load the MNIST training dataset
trainset = datasets.MNIST(
    root="./data",                               # folder where data will be stored
    train=True,                                  # True = training set (60,000 images), False = test set
    download=True,                               # download if not already in ./data
    transform=transforms.ToTensor()              # convert each image (28x28 pixels) to PyTorch tensor [0,1]
)

# Wrap dataset in a DataLoader to create batches and shuffle
trainloader = DataLoader(
    trainset,
    batch_size=64,                               # number of images per batch
    shuffle=True                                 # shuffle order each epoch for better training
)

# Initialize the LeNet model (defined earlier)
model = LeNet()

# Adam optimizer → updates model weights based on gradients
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Loss function → compares predictions vs true labels (CrossEntropy for classification)
loss_fn = nn.CrossEntropyLoss()

# Training loop (1 epoch = 1 pass over the entire training dataset)
for epoch in range(1):                           # run for 1 epoch
    for imgs, labels in trainloader:             # each loop = one batch of (images, labels)
        optimizer.zero_grad()                    # clear old gradients (otherwise they accumulate)
        outputs = model(imgs)                    # forward pass → model makes predictions
        loss = loss_fn(outputs, labels)          # compute loss vs true labels
        loss.backward()                          # backpropagation → compute gradients
        optimizer.step()                         # update weights using gradients
    print("Epoch done")                          # print message after one epoch finishes
