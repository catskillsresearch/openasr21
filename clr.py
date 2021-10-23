import torch
import gc

def clr():
    torch.cuda.empty_cache()
    gc.collect()