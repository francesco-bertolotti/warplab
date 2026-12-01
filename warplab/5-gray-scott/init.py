import torch
  
def init(frames, size):
    U = torch.empty((frames, size, size), dtype=torch.float32, device="cuda:0")
    V = torch.empty((frames, size, size), dtype=torch.float32, device="cuda:0")
    U[0].fill_(1)
    V[0].fill_(0)
    for _ in range(20):
        i, j = torch.randint(0, size - 20, (2,)).tolist()
        U[0, i:i+20, j:j+20] = 0.50
        V[0, i:i+20, j:j+20] = 0.25
    U[0] += 0.02 * torch.rand_like(U[0])
    V[0] += 0.02 * torch.rand_like(V[0])

    return U, V
