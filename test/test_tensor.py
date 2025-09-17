import torch

def test_add():
    # create two small tensors
    x = torch.tensor([1.0])
    y = torch.tensor([2.0])
    # ensure sum is correct
    assert (x + y).item() == 3.0