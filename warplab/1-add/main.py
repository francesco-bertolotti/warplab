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
    cute_A = cutlass.cute.runtime.from_dlpack(torch_A)
    cute_B = cutlass.cute.runtime.from_dlpack(torch_B)
    cute_C = cutlass.cute.runtime.from_dlpack(torch_C)
    args = cutlass.testing.JitArguments(cute_A, cute_B, cute_C)
    args.add_to_scope([torch_A, torch_B, torch_C])
    return args

@cutlass.cute.kernel
def kernel_add(A: cutlass.cute.Tensor, B: cutlass.cute.Tensor, C: cutlass.cute.Tensor):
    tidx, _, _ = cutlass.cute.arch.thread_idx()
    bidx, _, _ = cutlass.cute.arch.block_idx()
    bdx , _, _ = cutlass.cute.arch.block_dim()

    idx = bidx * bdx + tidx
    if idx < cutlass.cute.size(A):
        C[idx] = A[idx] + B[idx]

@cutlass.cute.jit
def host_add(A: cutlass.cute.Tensor, B: cutlass.cute.Tensor, C: cutlass.cute.Tensor):
    blocks = cutlass.cute.ceil_div(cutlass.cute.size(A), threads:=256)
    kernel_add(A, B, C).launch(grid=(blocks,1,1), block=(threads,1,1))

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



