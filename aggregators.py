"""
PyTorch 版 Aggregators（与原有功能一致）
"""
import torch
import torch.nn as nn
from layers import Dense

class MeanAggregator(nn.Module):
    def __init__(self, input_dim, output_dim, neigh_input_dim=None, dropout=0., bias=False,
                 act=nn.functional.relu, name=None, concat=False, **kwargs):
        super().__init__()
        neigh_input_dim = neigh_input_dim or input_dim
        self.dropout = nn.Dropout(dropout)
        self.concat = concat
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.neigh_weights = nn.Linear(neigh_input_dim, output_dim, bias=False)
        self.self_weights = nn.Linear(input_dim, output_dim, bias=bias)
        nn.init.xavier_uniform_(self.neigh_weights.weight)
        nn.init.xavier_uniform_(self.self_weights.weight)
        if bias:
            nn.init.zeros_(self.self_weights.bias)
        self.act = act

    def forward(self, inputs):
        self_vecs, neigh_vecs = inputs
        self_vecs = self.dropout(self_vecs)
        neigh_vecs = self.dropout(neigh_vecs)
        neigh_means = neigh_vecs.mean(dim=1)
        from_neighs = self.neigh_weights(neigh_means)
        from_self = self.self_weights(self_vecs)
        if not self.concat:
            out = from_self + from_neighs
        else:
            out = torch.cat([from_self, from_neighs], dim=1)
        return self.act(out)


class GCNAggregator(nn.Module):
    def __init__(self, input_dim, output_dim, neigh_input_dim=None, dropout=0., bias=False,
                 act=nn.functional.relu, name=None, concat=False, **kwargs):
        super().__init__()
        neigh_input_dim = neigh_input_dim or input_dim
        self.dropout = nn.Dropout(dropout)
        self.concat = concat
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weights = nn.Linear(neigh_input_dim, output_dim, bias=bias)
        nn.init.xavier_uniform_(self.weights.weight)
        if bias:
            nn.init.zeros_(self.weights.bias)
        self.act = act

    def forward(self, inputs):
        self_vecs, neigh_vecs = inputs
        self_vecs = self.dropout(self_vecs)
        neigh_vecs = self.dropout(neigh_vecs)
        means = torch.cat([neigh_vecs, self_vecs.unsqueeze(1)], dim=1).mean(dim=1)
        out = self.weights(means)
        return self.act(out)


class MaxPoolingAggregator(nn.Module):
    def __init__(self, input_dim, output_dim, model_size="small", neigh_input_dim=None,
                 dropout=0., bias=False, act=nn.functional.relu, name=None, concat=False, **kwargs):
        super().__init__()
        neigh_input_dim = neigh_input_dim or input_dim
        hidden_dim = 512 if model_size == "small" else 1024
        self.mlp = nn.Sequential(Dense(neigh_input_dim, hidden_dim, dropout=dropout, act=torch.relu))
        self.neigh_weights = nn.Linear(hidden_dim, output_dim, bias=False)
        self.self_weights = nn.Linear(input_dim, output_dim, bias=bias)
        nn.init.xavier_uniform_(self.neigh_weights.weight)
        nn.init.xavier_uniform_(self.self_weights.weight)
        if bias:
            nn.init.zeros_(self.self_weights.bias)
        self.dropout = nn.Dropout(dropout)
        self.concat = concat
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.neigh_input_dim = neigh_input_dim
        self.hidden_dim = hidden_dim
        self.act = act

    def forward(self, inputs):
        self_vecs, neigh_vecs = inputs
        B, N, _ = neigh_vecs.shape
        h = self.mlp(neigh_vecs.view(B * N, -1)).view(B, N, self.hidden_dim)
        neigh_h = h.max(dim=1)[0]
        from_neighs = self.neigh_weights(neigh_h)
        from_self = self.self_weights(self_vecs)
        out = from_self + from_neighs if not self.concat else torch.cat([from_self, from_neighs], dim=1)
        return self.act(out)


class MeanPoolingAggregator(nn.Module):
    def __init__(self, input_dim, output_dim, model_size="small", neigh_input_dim=None,
                 dropout=0., bias=False, act=nn.functional.relu, name=None, concat=False, **kwargs):
        super().__init__()
        neigh_input_dim = neigh_input_dim or input_dim
        hidden_dim = 512 if model_size == "small" else 1024
        self.mlp = nn.Sequential(Dense(neigh_input_dim, hidden_dim, dropout=dropout, act=torch.relu))
        self.neigh_weights = nn.Linear(hidden_dim, output_dim, bias=False)
        self.self_weights = nn.Linear(input_dim, output_dim, bias=bias)
        nn.init.xavier_uniform_(self.neigh_weights.weight)
        nn.init.xavier_uniform_(self.self_weights.weight)
        if bias:
            nn.init.zeros_(self.self_weights.bias)
        self.dropout = nn.Dropout(dropout)
        self.concat = concat
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.neigh_input_dim = neigh_input_dim
        self.hidden_dim = hidden_dim
        self.act = act

    def forward(self, inputs):
        self_vecs, neigh_vecs = inputs
        B, N, _ = neigh_vecs.shape
        h = self.mlp(neigh_vecs.view(B * N, -1)).view(B, N, self.hidden_dim)
        neigh_h = h.mean(dim=1)
        from_neighs = self.neigh_weights(neigh_h)
        from_self = self.self_weights(self_vecs)
        out = from_self + from_neighs if not self.concat else torch.cat([from_self, from_neighs], dim=1)
        return self.act(out)


class SeqAggregator(nn.Module):
    def __init__(self, input_dim, output_dim, model_size="small", neigh_input_dim=None,
                 dropout=0., bias=False, act=nn.functional.relu, name=None, concat=False, **kwargs):
        super().__init__()
        neigh_input_dim = neigh_input_dim or input_dim
        self.hidden_dim = 128 if model_size == "small" else 256
        self.lstm = nn.LSTM(neigh_input_dim, self.hidden_dim, batch_first=True)
        self.neigh_weights = nn.Linear(self.hidden_dim, output_dim, bias=False)
        self.self_weights = nn.Linear(input_dim, output_dim, bias=bias)
        nn.init.xavier_uniform_(self.neigh_weights.weight)
        nn.init.xavier_uniform_(self.self_weights.weight)
        if bias:
            nn.init.zeros_(self.self_weights.bias)
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.neigh_input_dim = neigh_input_dim
        self.act = act

    def forward(self, inputs):
        self_vecs, neigh_vecs = inputs
        B, N, D = neigh_vecs.shape
        length = (neigh_vecs.abs().sum(dim=2) > 1e-8).float().sum(dim=1).clamp(min=1).long()
        packed = nn.utils.rnn.pack_padded_sequence(neigh_vecs, length.cpu(), batch_first=True, enforce_sorted=False)
        out_packed, _ = self.lstm(packed)
        out_padded, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        idx = (length - 1).long().to(out_padded.device)
        neigh_h = out_padded[torch.arange(B, device=out_padded.device), idx]
        from_neighs = self.neigh_weights(neigh_h)
        from_self = self.self_weights(self_vecs)
        out = from_self + from_neighs
        return self.act(out)
