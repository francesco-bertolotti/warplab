import torch

def init(rows, cols):
    A = torch.randn((rows, cols), dtype=torch.float32, device="cuda:0")
    O = torch.empty_like(A)
    return A, O
