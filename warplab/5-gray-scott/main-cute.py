import cutlass.cute
import cutlass
import torch

from init import init
from warplab.utils.show import show
from warplab.utils.timed import timed

@cutlass.cute.kernel
def kernel_gray_scott(
    src_U: cutlass.cute.Tensor,
    src_V: cutlass.cute.Tensor,
    dst_U: cutlass.cute.Tensor,
    dst_V: cutlass.cute.Tensor,
):
    smem = cutlass.memory.SmemAllocator()
    tx, ty, _ = cutlass.cute.arch.thread_idx()
    bx, by, _ = cutlass.cute.arch.block_idx()
    sx, sy, _ = cutlass.cute.arch.block_dim()

    # gmem periodic
    gmem_periodic_U = cutlass.cute.make_tensor(
        src_U.iterator,
        cutlass.cute.make_layout(
            ((src_U.shape[0], 3), (src_U.shape[0], 3)),
            stride = ((src_U.shape[0], 0), (1, 0)),
        ),
    )
    gmem_periodic_V = cutlass.cute.make_tensor(
        src_V.iterator,
        cutlass.cute.make_layout(
            ((src_V.shape[0], 3), (src_V.shape[0], 3)),
            stride = ((src_U.shape[0], 0), (1, 0)),
        ),
    )

    # smem tile
    smem_src_U = smem.allocate_tensor(
        cutlass.Float32, 
        cutlass.cute.make_layout(
            (18, 18), 
            stride=(18, 1)
        ),
    )
    smem_src_V = smem.allocate_tensor(
        cutlass.Float32,
        cutlass.cute.make_layout(
            (18, 18),
            stride=(18,1),
        ),
    )

    # out tile
    tile_dst_U = cutlass.cute.local_tile(
        dst_U,
        (16, 16),
        (by, bx),
    )
    tile_dst_V = cutlass.cute.local_tile(
        dst_V,
        (16, 16),
        (by, bx),
    )

    atom = cutlass.cute.make_copy_atom(
        cutlass.cute.nvgpu.cpasync.CopyG2SOp(),
        cutlass.Float32,
        num_bits_per_copy=32,
    )

    # copy main tile
    cutlass.cute.copy(
        atom,
        cutlass.cute.local_tile(
            gmem_periodic_U,
            (1,1),
            (by * 16 + ty, bx * 16 + tx),
        ),
        cutlass.cute.local_tile(
            smem_src_U,
            (1,1),
            (ty+1, tx+1),
        ),
    )
    cutlass.cute.copy(
        atom,
        cutlass.cute.local_tile(
            gmem_periodic_V,
            (1,1),
            (by * 16 + ty, bx * 16 + tx),
        ),
        cutlass.cute.local_tile(
            smem_src_V,
            (1,1),
            (ty+1, tx+1),
        ),
    )
    
    # copy top halo
    if ty == 0 and tx < 16:
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_U,
                (1,1),
                (by * 16 + ty - 1 + src_U.shape[0], bx * 16 + tx + src_U.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_U,
                (1,1),
                (ty, tx+1),
            ),
        )
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_V,
                (1,1),
                (by * 16 + ty - 1 + src_V.shape[0], bx * 16 + tx + src_V.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_V,
                (1,1),
                (ty, tx+1),
            ),
        )

    # copy bottom halo
    if ty == 15 and tx < 16:
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_U,
                (1,1),
                (by * 16 + ty + 1 + src_U.shape[0], bx * 16 + tx + src_U.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_U,
                (1,1),
                (ty+2, tx+1),
            ),
        )
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_V,
                (1,1),
                (by * 16 + ty + 1 + src_V.shape[0], bx * 16 + tx + src_V.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_V,
                (1,1),
                (ty+2, tx+1),
            ),
        )

    # copy left halo
    if ty < 16 and tx == 0:
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_U,
                (1,1),
                (by * 16 + ty + src_U.shape[0], bx * 16 + tx - 1 + src_U.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_U,
                (1,1),
                (ty + 1, tx),
            ),
        )
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_V,
                (1,1),
                (by * 16 + ty + src_V.shape[0], bx * 16 + tx - 1 + src_V.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_V,
                (1,1),
                (ty + 1, tx),
            ),
        )


    # right halo
    if ty < 16 and tx == 15:
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_U,
                (1,1),
                (by * 16 + ty + src_U.shape[0], bx * 16 + tx + 1 + src_U.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_U,
                (1,1),
                (ty + 1, tx + 2),
            ),
        )
        cutlass.cute.copy(
            atom,
            cutlass.cute.local_tile(
                gmem_periodic_V,
                (1,1),
                (by * 16 + ty + src_V.shape[0], bx * 16 + tx + 1 + src_V.shape[1]),
            ),
            cutlass.cute.local_tile(
                smem_src_V,
                (1,1),
                (ty + 1, tx + 2),
            ),
        )

    cutlass.cute.arch.cp_async_commit_group()
    cutlass.cute.arch.cp_async_wait_group(0)
    cutlass.cute.arch.sync_threads()

    # update
    u = smem_src_U[ty+1, tx+1]
    v = smem_src_V[ty+1, tx+1]
    uvv = u * v * v
    lap_u = (
        smem_src_U[ty+0, tx+1] +
        smem_src_U[ty+2, tx+1] +
        smem_src_U[ty+1, tx+0] +
        smem_src_U[ty+1, tx+2] -
        u * 4
    )
    lap_v = (
        smem_src_V[ty+0, tx+1] +
        smem_src_V[ty+2, tx+1] +
        smem_src_V[ty+1, tx+0] +
        smem_src_V[ty+1, tx+2] -
        v * 4
    )
    new_u = (
        u +
        0.16*lap_u -
        uvv +
        0.0545*(1 - u)
    )
    new_v = (
        v +
        0.08*lap_v +
        uvv -
        (0.0545 + 0.062)*v
    )

    tile_dst_U[ty, tx] = new_u
    tile_dst_V[ty, tx] = new_v






def step(src_U, src_V, dst_U, dst_V):
    kernel_gray_scott(
        src_U,
        src_V,
        dst_U,
        dst_V,
    ).launch(
        grid=(
            src_U.shape[0] // 16,
            src_U.shape[1] // 16,
            1,
        ),
        block=(
            16,
            16,
            1,
        ),
    )

@cutlass.cute.jit
def host_gray_scott(
    U: cutlass.cute.Tensor,
    V: cutlass.cute.Tensor,
    tU: cutlass.cute.Tensor,
    tV: cutlass.cute.Tensor,
    frame: cutlass.Int32,
    every: cutlass.Int32,
):
    # one frame per call: launching thousands of kernels from a single
    # compiled host call overflows the stack, so the frame loop is in Python
    prev_U = U[frame - 1, None, None]
    prev_V = V[frame - 1, None, None]
    cur_U = U[frame, None, None]
    cur_V = V[frame, None, None]

    step(prev_U, prev_V, tU, tV)
    step(tU, tV, cur_U, cur_V)
    for i in range(every // 2 - 1):
        step(cur_U, cur_V, tU, tV)
        step(tU, tV, cur_U, cur_V)

@timed
def run(compiled, cute_U, cute_V, tmpU, tmpV, frames, every):
    for frame in range(1, frames):
        compiled(cute_U, cute_V, tmpU, tmpV, frame, every)

def gray_scott(frames, size=1024, every=50):
    assert every % 2 == 0, "every must be even"

    U, V = init(frames, size)
    cute_U = cutlass.cute.runtime.from_dlpack(U)
    cute_V = cutlass.cute.runtime.from_dlpack(V)
    torch_tmpU = torch.empty_strided(
        size = (size, size),
        stride = (size, 1),
        dtype = torch.float32,
        device = "cuda:0",
    )
    torch_tmpV = torch.empty_strided(
        size = (size, size),
        stride = (size, 1),
        dtype = torch.float32,
        device = "cuda:0",
    )
    tmpU = cutlass.cute.runtime.from_dlpack(torch_tmpU)
    tmpV = cutlass.cute.runtime.from_dlpack(torch_tmpV)

    compiled = cutlass.cute.compile(
        host_gray_scott,
        cute_U,
        cute_V,
        tmpU,
        tmpV,
        1,
        every
    )
    time, _ = run(compiled, cute_U, cute_V, tmpU, tmpV, frames, every)

    return time, (U, V)

if __name__ == "__main__":
    time, (U, V) = gray_scott(100, every=500)
    print(f"{time:.1f} ms")
    show(V)


