"""
PyTorch 版：仅保留 SAGEInfo（监督训练使用）。原 TF 的 Model/SampleAndAggregate 已由 supervised_models 内实现。
"""
from collections import namedtuple

SAGEInfo = namedtuple("SAGEInfo", [
    'layer_name',
    'neigh_sampler',
    'num_samples',
    'output_dim'
])
