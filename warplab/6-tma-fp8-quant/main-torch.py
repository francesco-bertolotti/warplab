import torch
import os
from warplab.utils.timed import timed
from init import init

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
BLOCK = 128

@timed
@torch.compile
def quantize_blocks(x: torch.Tensor, out_fp8: torch.Tensor, out_scale: torch.Tensor) -> None:
    xb = x.view(-1, BLOCK)
    scale = (xb.abs().amax(dim=1) / FP8_MAX).clamp_min(torch.finfo(torch.float32).tiny)
    q = (xb / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    out_fp8.view(-1, BLOCK).copy_(q)
    out_scale.copy_(scale)

if __name__ == "__main__":
    x, q, s = init()
    for _ in range(3):  # compile + warmup
        quantize_blocks(x, q, s)

    time, _ = quantize_blocks(x, q, s)
    print(f"{time} ms")
