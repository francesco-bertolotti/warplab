import torch

def init():
    size = 2**30
    
    torch_input = torch.empty_strided(
        size = (size,),
        stride = (1,),
        dtype = torch.float32,
        device = "cuda",
    )

    torch_fp8 = torch.empty_strided(
        size = (size,),
        stride = (1,),
        dtype = torch.float8_e4m3fn,
        device = "cuda",
    )

    torch_scale = torch.empty_strided(
        size = (size//128,),
        stride = (1,),
        dtype = torch.float32,
        device = "cuda",
    )

    return torch_input, torch_fp8, torch_scale
