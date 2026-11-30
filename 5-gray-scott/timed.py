import torch

def timed(f):
    def wrapper(*args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end   = torch.cuda.Event(enable_timing=True)
        start.record()
        result = f(*args, **kwargs)
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end), result
    return wrapper

