"""
PyTorch 版基础层（替代原 TF Layer/Dense）
"""
import torch
import torch.nn as nn

_LAYER_UIDS = {}

def get_layer_uid(layer_name=''):
    if layer_name not in _LAYER_UIDS:
        _LAYER_UIDS[layer_name] = 1
        return 1
    else:
        _LAYER_UIDS[layer_name] += 1
        return _LAYER_UIDS[layer_name]

class Dense(nn.Module):
    """Dense layer."""
    def __init__(self, input_dim, output_dim, dropout=0., act=nn.functional.relu, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.act = act
        nn.init.xavier_uniform_(self.linear.weight)
        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        x = self.dropout(x)
        out = self.linear(x)
        return self.act(out) if self.act is not None else out
