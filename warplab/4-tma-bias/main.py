import cutlass
import cutlass.testing
import torch


def make_args() -> cutlass.testing.JitArguments:
    size = 4096

    torch_A = torch.empty_strided(
        size = (size, size),
        stride = (size, 1),
        dtype = torch.float32,
        device = "cuda",
    ).fill_(0)

    torch_B = torch.arange(
        size,
        out = torch.empty_strided(
            size = (size,),
            stride = (1,),
            dtype = torch.float32,
            device = "cuda",
        )
    )

    cute_A = cutlass.cute.runtime.from_dlpack(torch_A, assumed_align=16)
    cute_B = cutlass.cute.runtime.from_dlpack(torch_B, assumed_align=16)
    args = cutlass.testing.JitArguments(cute_A, cute_B)
    args.add_to_scope([torch_A, torch_B])
    return args
    


@cutlass.cute.kernel
def kernel_bias(
    atom_A : cutlass.cute.atom.CopyAtom,
    tma_A : cutlass.cute.Tensor,
    atom_B : cutlass.cute.atom.CopyAtom,
    tma_B : cutlass.cute.Tensor,
    atom_O : cutlass.cute.atom.CopyAtom,
    tma_O : cutlass.cute.Tensor,
):
    smem = cutlass.memory.SmemAllocator()
    barrier = smem.allocate_array(cutlass.Int64, 1)
    warp = cutlass.cute.arch.make_warp_uniform(cutlass.cute.arch.warp_idx())
    tidx, _, _ = cutlass.cute.arch.thread_idx()
    bidx, bidy, _ = cutlass.cute.arch.block_idx()

    if warp == 0:
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_A)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_B)
        cutlass.cute.nvgpu.cpasync.prefetch_descriptor(atom_O)

    smem_A = smem.allocate_tensor(
        element_type = cutlass.Float32,
        layout = cutlass.cute.make_layout(
            (64, 64),
            stride = (64, 1),
        ), 
        byte_alignment = 128,
    )
    smem_B = smem.allocate_tensor(
        element_type = cutlass.Float32,
        layout = cutlass.cute.make_layout(
            (64,),
            stride = (1,),
        ),
        byte_alignment = 128,
    )

    gmem_A = cutlass.cute.local_tile(
        input = tma_A,
        tiler = (64, 64),
        coord=(bidx, bidy),
    )
    gmem_B = cutlass.cute.local_tile(
        input = tma_B,
        tiler = (64,),
        coord=(bidy,),
    )
    gmem_O = cutlass.cute.local_tile(
        input = tma_O,
        tiler = (64, 64),
        coord=(bidx, bidy),
    )

    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_init(barrier, 1)
    cutlass.cute.arch.mbarrier_init_fence()
    cutlass.cute.arch.sync_threads()

    tAsA, tAgA = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom = atom_A, 
        cta_coord = 0, 
        cta_layout = cutlass.cute.make_layout(1),
        smem_tensor = cutlass.cute.group_modes(smem_A, 0, 2),
        gmem_tensor = cutlass.cute.group_modes(gmem_A, 0, 2),
    )
    tBsB, tBgB = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom = atom_B,
        cta_coord = 0,
        cta_layout = cutlass.cute.make_layout(1),
        smem_tensor = cutlass.cute.group_modes(smem_B, 0, 1),
        gmem_tensor = cutlass.cute.group_modes(gmem_B, 0, 1),
    )
    tOsA, tOgO = cutlass.cute.nvgpu.cpasync.tma_partition(
        atom = atom_O,
        cta_coord = 0,
        cta_layout = cutlass.cute.make_layout(1),
        smem_tensor = cutlass.cute.group_modes(smem_A, 0, 2),
        gmem_tensor = cutlass.cute.group_modes(gmem_O, 0, 2),
    )

    if warp == 0:
        with cutlass.cute.arch.elect_one():
            cutlass.cute.arch.mbarrier_arrive_and_expect_tx(
                barrier,
                cutlass.cute.size_in_bytes(cutlass.Float32, smem_A.layout)
                + cutlass.cute.size_in_bytes(cutlass.Float32, smem_B.layout),
            )
        cutlass.cute.copy(atom_A, tAgA, tAsA, tma_bar_ptr=barrier)
        cutlass.cute.copy(atom_B, tBgB, tBsB, tma_bar_ptr=barrier)

    cutlass.cute.arch.mbarrier_wait(barrier, 0)
    for i in cutlass.range_constexpr(64):
        smem_A[tidx, i] += smem_B[i]

    cutlass.cute.arch.fence_proxy("async.shared", space="cta")
    cutlass.cute.arch.sync_threads()
    if tidx == 0:
        cutlass.cute.copy(atom_O, tOsA, tOgO)
        cutlass.cute.arch.cp_async_bulk_commit_group()
        cutlass.cute.arch.cp_async_bulk_wait_group(0, read=True)

@cutlass.cute.jit
def host_bias(A, B):
    atom_A, tma_A = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        op = cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        gmem_tensor = A,
        smem_layout_ = cutlass.cute.make_layout(
            (64, 64),
            stride = (64, 1),
        ),
        cta_tiler = (64, 64),
    )
    atom_B, tma_B = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        op = cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        gmem_tensor = B,
        smem_layout_ = cutlass.cute.make_layout(
            (64,),
            stride=(1,),
        ),
        cta_tiler = (64,)
    )
    atom_O, tma_O = cutlass.cute.nvgpu.cpasync.make_tiled_tma_atom(
        op = cutlass.cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(),
        gmem_tensor = A,
        smem_layout_ = cutlass.cute.make_layout(
            (64, 64),
            stride = (64, 1),
        ),
        cta_tiler = (64, 64),
    )
    
    threads = (64, 1)
    blocks = (cutlass.cute.size(A, mode=[0]) // 64, cutlass.cute.size(A, mode=[1]) // 64)
    kernel_bias(atom_A, tma_A, atom_B, tma_B, atom_O, tma_O).launch(
        grid=(*blocks, 1),
        block=(*threads, 1),
    )
    


if __name__ == "__main__":
    cutlass.cute.compile(
        host_bias,
        *(args := make_args()).args,
    )(*args.args)

    torch_A, torch_B = args.references
    torch.testing.assert_close(torch_A, torch_B.expand_as(torch_A), atol=0, rtol=0)
    print(torch_A[:4, :8])

