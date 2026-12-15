import cutlass.cute
import cutlass
import torch

from warplab.utils.timed import timed
from init import init

@cutlass.cute.kernel
def kernel_softmax(
    A: cutlass.cute.Tensor,
    O: cutlass.cute.Tensor,

):
    tx, _, _ = cutlass.cute.arch.thread_idx()
    bx, _, _ = cutlass.cute.arch.block_idx()

    gmem_A = cutlass.cute.make_tensor(
        A.iterator,
        cutlass.cute.make_layout(
            (A.shape[0], A.shape[1]),
            stride = (A.shape[1], 1),
        ),
    )
    gmem_O = cutlass.cute.make_tensor(
        O.iterator,
        cutlass.cute.make_layout(
            (O.shape[0], O.shape[1]),
            stride = (O.shape[1], 1),
        ),
    )

    tile_A = cutlass.cute.local_tile(
        gmem_A,
        (1, A.shape[1]),
        (bx, 0),
    )
    tile_O = cutlass.cute.local_tile(
        gmem_O,
        (1, O.shape[1]),
        (bx, 0),
    )

    tile_A_threaded = cutlass.cute.make_tensor(
        tile_A.iterator,
        cutlass.cute.make_layout(
            (4, 32, A.shape[1] // 128),
            stride = (1, 4, 128),
        )
    )[None, tx, None]
    tile_O_threaded = cutlass.cute.make_tensor(
        tile_O.iterator,
        cutlass.cute.make_layout(
            (4, 32, O.shape[1] // 128),
            stride = (1, 4, 128),
        )
    )[None, tx, None]

    frag = cutlass.cute.make_rmem_tensor_like(tile_A_threaded)
    cutlass.cute.autovec_copy(tile_A_threaded, frag)
    x = frag.load()
    m = x.reduce(cutlass.cute.ReductionOp.MAX, -float("inf"), 0)
    m = cutlass.cute.arch.warp_reduction_max(m)
    e = cutlass.cute.math.exp(x - m)
    s = e.reduce(cutlass.cute.ReductionOp.ADD, 0.0, 0)
    s = cutlass.cute.arch.warp_reduction_sum(s) 
    frag.store(e / s)
    cutlass.cute.autovec_copy(frag, tile_O_threaded)


@cutlass.cute.jit
def host_softmax(
    A: cutlass.cute.Tensor,
    O: cutlass.cute.Tensor,
):

    kernel_softmax(A, O).launch(
        grid = (A.shape[0], 1, 1),
        block = (32, 1, 1),
    )


@timed
def run(compiled, A, O, iters):
    for _ in range(iters):
        compiled(A, O)

if __name__ == "__main__":
    torch_A, torch_O = init(4096, 4096)

    cute_A = cutlass.cute.runtime.from_dlpack(torch_A, assumed_align=16)
    cute_O = cutlass.cute.runtime.from_dlpack(torch_O, assumed_align=16)
    compiled = cutlass.cute.compile(
        host_softmax,
        cute_A,
        cute_O,
    )

    iters = 100
    compiled(cute_A, cute_O)
    time, _ = run(compiled, cute_A, cute_O, iters)
    torch.testing.assert_close(torch_O, torch.softmax(torch_A, dim=1))
    gbs = 2 * torch_A.numel() * torch_A.element_size() * iters / (time * 1e-3) / 1e9
    print(f"{time / iters:.3f} ms/iter, {gbs:.0f} GB/s")
