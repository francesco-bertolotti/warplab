import torch

from warplab.utils.timed import timed
from warplab.utils.show import show
from init import init

def lapU(U):
    return (
        torch.roll(U, +1, 0) + 
        torch.roll(U, +1, 1) +
        torch.roll(U, -1, 0) +
        torch.roll(U, -1, 1) -
        4 * U
    )

def lapV(V):
    return (
        torch.roll(V, +1, 0) +
        torch.roll(V, +1, 1) +
        torch.roll(V, -1, 0) +
        torch.roll(V, -1, 1) -
        4 * V
    )

def dU(U, V, Du = .16, F = 0.0545, k = 0.062):
    return (
        U +
        Du * lapU(U) -
        U * V * V +
        F *  (1 - U)
    )

def dV(V, U, Dv = 0.08, F = 0.0545, k = 0.062):
    return (
        V +
        Dv * lapV(V) + 
        U * V * V -
        (F + k) * V
    )

@torch.compile()
def step(u, v):
    return dU(u, v), dV(v, u)

@timed
@torch.no_grad()
def run(U, V, frames, every):
    u, v = U[0].clone(), V[0].clone()
    for frame in range(1, frames):
        for _ in range(every):
            u, v = step(u, v)
        U[frame] = u
        V[frame] = v
    return U, V

def gray_scott(frames, size=1024, every=50):
    U, V = init(frames, size)
    step(U[0], V[0])  # warm up: keep compile time out of the measurement
    return run(U, V, frames, every)


if __name__ == "__main__":
    time, (U, V) = gray_scott(100, every=500)
    print(f"{time:.1f} ms")
    show(V)
