# 📝 Day 4 Notes — CNN on CIFAR-10 + Docker

## CNN Concepts
- **Convolutions**: filters slide over images, learning edges, textures, shapes.
- **Pooling (MaxPool2d)**: reduces spatial size, keeps strongest signals, lowers compute.
- **Fully Connected Layers**: take extracted features and map them into class probabilities.

## Data Preprocessing
- **Normalization**: applied per-channel (mean=0.491, 0.482, 0.446 / std=0.247, 0.243, 0.261).
  - Ensures pixel values are centered and scaled → faster, more stable training.
- **DataLoader settings**:  
  - **Batch size & num_workers** chosen based on Day-3 DataLoader benchmark.
  - Tuned to balance throughput and CPU efficiency.

## Training Results
- **Epochs trained**: 5  
- **Device**: CPU  
- **Final accuracy (val)**: ~73.7%  
- **Checkpoint saved at**: `checkpoints/best_cifar10.pt`

## Docker Setup
- Built custom image from `pytorch/pytorch:2.2.0-cpu`.
- Installed requirements, copied code into `/workspace`.
- Ran training inside Docker container with:
  ```bash
  docker run --rm -v "${PWD}\data:/workspace/data" -e DATA_ROOT=/workspace/data mlweek1
