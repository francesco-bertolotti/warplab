import torch

from warplab.utils.timed import timed
from init import init

@torch.compile()
def softmax(A):
    m = A.max(dim=1, keepdim=True).values
    e = torch.exp(A - m)
    return e / e.sum(dim=1, keepdim=True)

@timed
@torch.no_grad()
def run(A, iters):
    for _ in range(iters):
        O = softmax(A)
    return O

if __name__ == "__main__":
    A, _ = init(4096, 4096)
    with torch.no_grad():  # same grad mode as run(), or torch.compile recompiles
        softmax(A)  # warm up: keep compile time out of the measurement
    iters = 100
    time, O = run(A, iters)
    torch.testing.assert_close(O, torch.softmax(A, dim=1))
    gbs = 2 * A.numel() * A.element_size() * iters / (time * 1e-3) / 1e9
    print(f"{time / iters:.3f} ms/iter, {gbs:.0f} GB/s")
