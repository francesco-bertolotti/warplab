import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import triton
import triton.language as tl
from warplab.utils.timed import timed
from init import init

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
FP32_TINY = torch.finfo(torch.float32).tiny
BLOCK = 128
ROWS = 8  # quantization blocks per program

@triton.jit
def kernel_quantize(
    x_ptr, q_ptr, s_ptr, n_blocks,
    FP8_MAX: tl.constexpr, FP32_TINY: tl.constexpr,
    BLOCK: tl.constexpr, ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    offs = rows[:, None] * BLOCK + cols[None, :]
    mask = rows[:, None] < n_blocks

    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1) / FP8_MAX, FP32_TINY)
    q = tl.clamp(x / scale[:, None], -FP8_MAX, FP8_MAX)

    tl.store(q_ptr + offs, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + rows, scale, mask=rows < n_blocks)

@timed
def quantize_blocks(x: torch.Tensor, out_fp8: torch.Tensor, out_scale: torch.Tensor) -> None:
    n_blocks = x.numel() // BLOCK
    grid = (triton.cdiv(n_blocks, ROWS),)
    kernel_quantize[grid](x, out_fp8, out_scale, n_blocks, FP8_MAX, FP32_TINY, BLOCK, ROWS)

if __name__ == "__main__":
    x, q, s = init()
    for _ in range(3):  # compile + warmup
        quantize_blocks(x, q, s)

    time, _ = quantize_blocks(x, q, s)
    print(f"{time} ms")
