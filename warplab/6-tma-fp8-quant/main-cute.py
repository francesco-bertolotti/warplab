import cutlass
import cutlass.testing
import torch

from init import init
from warplab.utils.show import show
from warplab.utils.timed import timed

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
FP32_TINY = torch.finfo(torch.float32).tiny

@cutlass.cute.kernel
def kernel_quantize(
    atom_A: cutlass.cute.CopyAtom, tma_A: cutlass.cute.Tensor,
    atom_B: cutlass.cute.CopyAtom, tma_B: cutlass.cute.Tensor,
    atom_C: cutlass.cute.CopyAtom, tma_C: cutlass.cute.Tensor,
    threads: cutlass.Constexpr[int],
):

    smem = cutlass.memory.SmemAllocator()
    barrier = smem.allocate_array(cutlass.Int64, 1)
    warp = cutlass.cute.arch.make_warp_uniform(cutlass.cute.arch.warp_idx())
    tidx, _, _, = cutlass.cute.arch.thread_idx()
    bidx, _, _, = cutlass.cute.arch.block_idx()
    lane = cutlass.cute.arch.lane_idx()

    if warp == 0:
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_A)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_B)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_C)

    # smem allocation
    smem_A = smem.allocate_tensor(cutlass.Float32, cutlass.cute.make_layout((threads, 128), stride=(128, 1)), byte_alignment=128)
    smem_B = smem.allocate_tensor(cutlass.Float8E4M3FN, cutlass.cute.make_layout((threads, 128), stride=(128, 1)), byte_alignment=128)
    smem_C = smem.allocate_tensor(cutlass.Float32, cutlass.cute.make_layout(threads), byte_alignment=128)

    # barrier initialization
    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_init(barrier, 1)
    cutlass.cute.arch.mbarrier_init_fence()
    cutlass.cute.arch.sync_threads()

    gmem_A = cutlass.cute.local_tile(tma_A, (threads, 128), (bidx, 0))
    gmem_B = cutlass.cute.local_tile(tma_B, (threads, 128), (bidx, 0))
    gmem_C = cutlass.cute.local_tile(tma_C, (threads,), (bidx,))

    tAsA, tAgA = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_A, 0, cutlass.cute.make_layout(1),
        cutlass.cute.group_modes(smem_A, 0, 2),
        cutlass.cute.group_modes(gmem_A, 0, 2),
    )
    tBsB, tBgB = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_B, 0, cutlass.cute.make_layout(1),
        cutlass.cute.group_modes(smem_B, 0, 2),
        cutlass.cute.group_modes(gmem_B, 0, 2),
    )
    tCsC, tCgC = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_C, 0, cutlass.cute.make_layout(1),
        cutlass.cute.group_modes(smem_C, 0, 1),
        cutlass.cute.group_modes(gmem_C, 0, 1),
    )
    fragA = cutlass.cute.make_rmem_tensor(cutlass.cute.make_layout((4, 32), stride=(1, 4)), cutlass.Float32)
    rowA  = cutlass.cute.make_tensor(smem_A[tidx, None].iterator, cutlass.cute.make_layout((4, 32), stride=(1, 4)))
    fragB = cutlass.cute.make_rmem_tensor(cutlass.cute.make_layout((4, 32), stride=(1, 4)), cutlass.Float8E4M3FN)
    rowB  = cutlass.cute.make_tensor(smem_B[tidx, None].iterator, cutlass.cute.make_layout((4, 32), stride=(1, 4)))

    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_arrive_and_expect_tx(
                barrier,
                cutlass.cute.size_in_bytes(cutlass.Float32, smem_A.layout),
            )
        cutlass.cute.copy(atom_A, tAgA, tAsA, tma_bar_ptr=barrier)
    cutlass.cute.arch.mbarrier_wait(barrier, 0)

    #v = smem_A[tidx, None].load()
    for k in cutlass.range_constexpr(32):
        fragA[None, k].store(rowA[None, (k + lane) % 32].load())
    v = fragA.load()
    scale = cutlass.cute.max(
        cutlass.cute.math.absf(v).reduce(cutlass.cute.ReductionOp.MAX, 0.0, reduction_profile=0) / FP8_MAX,
        FP32_TINY,
    )
    smem_C[tidx] = scale 

    inv = 1 / scale
    fragB.store((v * inv).to(cutlass.Float8E4M3FN))
    for k in cutlass.range_constexpr(32):
        rowB[None, (k + lane) % 32].store(fragB[None, k].load())

    cutlass.cute.arch.fence_proxy("async.shared", space="cta")
    cutlass.cute.arch.sync_threads()
    if tidx == 0:
        cutlass.cute.copy(atom_C, tCsC, tCgC)
        cutlass.cute.copy(atom_B, tBsB, tBgB)
        cutlass.cute.arch.cp_async_bulk_commit_group()
        cutlass.cute.arch.cp_async_bulk_wait_group(0, read=True)



@cutlass.cute.jit
def host_quantize(
    cute_input: cutlass.cute.Tensor,
    cute_fp8: cutlass.cute.Tensor,
    cute_scale: cutlass.cute.Tensor,
    threads: cutlass.Constexpr[int] = 32,
):

    A = cutlass.cute.make_tensor(
        cute_input.iterator,
        cutlass.cute.make_layout(
            (cutlass.cute.size(cute_input) // 128, 128),
            stride = (128, 1),
        ),
    )
    B = cutlass.cute.make_tensor(
        cute_fp8.iterator,
        cutlass.cute.make_layout(
            ( cutlass.cute.size(cute_input) // 128, 128),
            stride = (128, 1),
        ),
    )
    C = cutlass.cute.make_tensor(
        cute_scale.iterator,
        cutlass.cute.make_layout((cutlass.cute.size(cute_input) // 128,)),
    )

    blocks = cutlass.cute.size(A) // (128 * threads)

    atom_A, tma_A = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        A,
        cutlass.cute.make_layout((threads, 128), stride=(128, 1)),
        (threads, 128),
    )
    atom_B, tma_B = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
        B,
        cutlass.cute.make_layout((threads, 128), stride=(128, 1)),
        (threads, 128),
    )
    atom_C, tma_C = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
        C,
        cutlass.cute.make_layout((threads,)),
        (threads,),
    )

    kernel_quantize(
        atom_A, tma_A,
        atom_B, tma_B,
        atom_C, tma_C,
        threads,
    ).launch(
        grid=(blocks, 1, 1),
        block=(threads, 1, 1),
    )



@timed
def run(
    compiled,
    cute_input,
    cute_fp8,
    cute_scale,
):
    compiled(cute_input, cute_fp8, cute_scale)

def quantize():

    torch_input, torch_fp8, torch_scale = init()
    cute_input = cutlass.cute.runtime.from_dlpack(torch_input)
    cute_fp8 = cutlass.cute.runtime.from_dlpack(torch_fp8)
    cute_scale = cutlass.cute.runtime.from_dlpack(torch_scale)

    compiled = cutlass.cute.compile(
        host_quantize,
        cute_input,
        cute_fp8,
        cute_scale,
    )

    # warmup
    _, _ = run(
        compiled,
        cute_input,
        cute_fp8,
        cute_scale,
    )

    time, _ = run(
        compiled,
        cute_input,
        cute_fp8,
        cute_scale,
    )

    return time, (cute_fp8, cute_scale)


if __name__ == "__main__":

    time, _ = quantize()
    print(f"{time} ms")
