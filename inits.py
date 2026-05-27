"""
PyTorch 初始化工具（替代原 TF 版）
"""
import torch
import numpy as np

def uniform(shape, scale=0.05, device=None):
    t = torch.empty(shape, device=device).uniform_(-scale, scale)
    return torch.nn.Parameter(t)

def glorot(shape, device=None):
    init_range = np.sqrt(6.0 / (shape[0] + shape[1]))
    t = torch.empty(shape, device=device).uniform_(-init_range, init_range)
    return torch.nn.Parameter(t)

def zeros(shape, device=None):
    return torch.nn.Parameter(torch.zeros(shape, device=device))

def ones(shape, device=None):
    return torch.nn.Parameter(torch.ones(shape, device=device))
