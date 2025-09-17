# Small, reliable base
FROM python:3.11-slim

# System deps for PyTorch/torchvision and PIL
RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential libjpeg62-turbo-dev zlib1g-dev libpng-dev && \
    rm -rf /var/lib/apt/lists/*

# Workdir
WORKDIR /workspace

# Copy dependency list first (better cache)
COPY requirements.txt .

# Install CPU wheels of torch/vision/audio from the official index
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt --index-url https://download.pytorch.org/whl/cpu

# Copy the rest of your project
COPY . .

# Default command
CMD ["python", "week01_foundations/day4_cnn_cifar10.py"]
