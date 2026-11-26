import cutlass
import cutlass.testing
import torch


def make_args() -> cutlass.testing.JitArguments:
    size = 1048576

    torch_A = torch.empty_strided(
        size=(size,), 
        stride=(1,),
        dtype=torch.float32,
        device="cuda"
    ).fill_(1.0)
    torch_B = torch.empty_strided(
        size=(size,),
        stride=(1,),
        dtype=torch.float32,
        device="cuda"
    ).fill_(2.0)
    torch_C = torch.empty_strided(
        size=(size,),
        stride=(1,),
        dtype=torch.float32,
        device="cuda"
    )

    # convert torch tensors to cute one
    cute_A = cutlass.cute.runtime.from_dlpack(torch_A, assumed_align=16)
    cute_B = cutlass.cute.runtime.from_dlpack(torch_B, assumed_align=16)
    cute_C = cutlass.cute.runtime.from_dlpack(torch_C, assumed_align=16)

    # JitArguments for benchmarking
    args = cutlass.testing.JitArguments(cute_A, cute_B, cute_C)

    args.add_to_scope([torch_A, torch_B, torch_C])
    return args

@cutlass.cute.kernel
def kernel_add(
    atom_A: cutlass.cute.CopyAtom,
    atom_B: cutlass.cute.CopyAtom,
    atom_C: cutlass.cute.CopyAtom,
    tma_A: cutlass.cute.Tensor,
    tma_B: cutlass.cute.Tensor,
    tma_C: cutlass.cute.Tensor
):

    # thread and block indices
    smem = cutlass.memory.SmemAllocator()
    barrier = smem.allocate_array(cutlass.Int64, 1)
    warp = cutlass.cute.arch.make_warp_uniform(cutlass.cute.arch.warp_idx())
    tidx, _, _ = cutlass.cute.arch.thread_idx()
    bidx, _, _ = cutlass.cute.arch.block_idx()

    # prefetch the copy atom descriptors
    if warp == 0:
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_A)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_B)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_C)

    # smem allocations
    smem_A = smem.allocate_tensor(cutlass.Float32, cutlass.cute.make_layout((256,16)), byte_alignment=128)
    smem_B = smem.allocate_tensor(cutlass.Float32, cutlass.cute.make_layout((256,16)), byte_alignment=128) 
    smem_C = smem.allocate_tensor(cutlass.Float32, cutlass.cute.make_layout((256,16)), byte_alignment=128)

    # barrier initialization
    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_init(barrier, 1)
    cutlass.cute.arch.mbarrier_init_fence()
    cutlass.cute.arch.sync_threads()

    gA = cutlass.cute.local_tile(tma_A, (256, 16), (0, bidx))
    gB = cutlass.cute.local_tile(tma_B, (256, 16), (0, bidx))
    gC = cutlass.cute.local_tile(tma_C, (256, 16), (0, bidx))

    tAsA, tAgA = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_A, 0, cutlass.cute.make_layout(1), 
        cutlass.cute.group_modes(smem_A, 0, 2),
        cutlass.cute.group_modes(gA, 0, 2)
    )
    tBsB, tBgB = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_B, 0, cutlass.cute.make_layout(1), 
        cutlass.cute.group_modes(smem_B, 0, 2),
        cutlass.cute.group_modes(gB, 0, 2)
    )
    tCsC, tCgC = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom_C, 0, cutlass.cute.make_layout(1), 
        cutlass.cute.group_modes(smem_C, 0, 2),
        cutlass.cute.group_modes(gC, 0, 2)
    )

    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_arrive_and_expect_tx(
                barrier, 
                (
                    cutlass.cute.size_in_bytes(cutlass.Float32, smem_A.layout) + 
                    cutlass.cute.size_in_bytes(cutlass.Float32, smem_B.layout)
                )
            )
        cutlass.cute.copy(atom_A, tAgA, tAsA, tma_bar_ptr=barrier)
        cutlass.cute.copy(atom_B, tBgB, tBsB, tma_bar_ptr=barrier)

    cutlass.cute.arch.mbarrier_wait(barrier, 0)
    
    for i in cutlass.range_constexpr(16):
        smem_C[tidx,i] = smem_A[tidx,i] + smem_B[tidx,i]

    cutlass.cute.arch.fence_proxy("async.shared", space="cta")
    cutlass.cute.arch.sync_threads()
    if tidx == 0:
        cutlass.cute.copy(atom_C, tCsC, tCgC)
        cutlass.cute.arch.cp_async_bulk_commit_group()
        cutlass.cute.arch.cp_async_bulk_wait_group(0, read=True)


@cutlass.cute.jit
def host_add(A: cutlass.cute.Tensor, B: cutlass.cute.Tensor, C: cutlass.cute.Tensor):
    A2 = cutlass.cute.make_tensor(A.iterator, cutlass.cute.make_layout((256, cutlass.cute.size(A) // 256), stride=(1, 256)))
    B2 = cutlass.cute.make_tensor(B.iterator, cutlass.cute.make_layout((256, cutlass.cute.size(B) // 256), stride=(1, 256)))
    C2 = cutlass.cute.make_tensor(C.iterator, cutlass.cute.make_layout((256, cutlass.cute.size(C) // 256), stride=(1, 256)))

    atom_A, tma_A = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        A2,
        cutlass.cute.make_layout((256, 16)),
        (256, 16),
    )
    atom_B, tma_B = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        B2,
        cutlass.cute.make_layout((256, 16)),
        (256, 16),
    )
    atom_C, tma_C = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
        C2,
        cutlass.cute.make_layout((256, 16)),
        (256, 16),
    )

    blocks, threads = cutlass.cute.size(A) // (256 * 16), 256
    kernel_add(atom_A, atom_B, atom_C, tma_A, tma_B, tma_C).launch(grid=(blocks,1,1), block=(threads,1,1))


if __name__ == "__main__":

    (compiled_add := cutlass.cute.compile(
        host_add,
        *(args := make_args()).args
    ))(*args.args)

    torch.testing.assert_close(
        args.references[2], 
        args.references[0] + args.references[1],
        atol = 0, rtol = 0,
    )

    time = cutlass.testing.benchmark(
        compiled_add, 
        workspace_generator=make_args,
        workspace_count=20,
        warmup_iterations = 10,
        iterations = 100,
        use_cupti = True,
    )

    print(f"Time: {time} us")




