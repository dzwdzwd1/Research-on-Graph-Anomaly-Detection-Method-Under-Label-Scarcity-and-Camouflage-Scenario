"""
PyTorch 版邻居采样器（NumPy 实现，无 TF 依赖）
与原有接口一致：支持 augmentation_manager，用于图增强时的邻接覆盖。
"""
import numpy as np

# 全局配置，由 supervised_train 设置
ENABLE_AUGMENTATION = True

class UniformNeighborSampler:
    """均匀采样邻居。adj_info 为 numpy [num_nodes, max_degree]。"""
    def __init__(self, adj_info, augmentation_manager=None, relation_idx=0, **kwargs):
        self.adj_info = adj_info
        self.augmentation_manager = augmentation_manager
        self.relation_idx = relation_idx
        self.num_nodes = adj_info.shape[0] if adj_info is not None else 0

    def set_augmentation_manager(self, mgr):
        self.augmentation_manager = mgr

    def __call__(self, inputs):
        if len(inputs) == 2:
            ids, num_samples = inputs
            features, batch_size = None, len(np.asarray(ids).flatten())
        else:
            ids, num_samples, features, batch_size = inputs
        ids = np.asarray(ids).flatten()
        batch_size = batch_size or len(ids)
        adj = getattr(self, '_adj_override', None) or self.adj_info
        if adj is None:
            return np.zeros((batch_size, num_samples), dtype=np.int64)
        rows = np.asarray(adj[ids])
        if rows.size == 0:
            return np.zeros((batch_size, num_samples), dtype=np.int64)
        max_degree = rows.shape[1]
        out = np.zeros((batch_size, num_samples), dtype=np.int64)
        for i in range(batch_size):
            row = rows[i]
            valid = row < self.num_nodes
            pool = row[valid]
            if len(pool) == 0:
                pool = np.array([0], dtype=np.int64)
            if len(pool) <= num_samples:
                choice = np.random.choice(len(pool), size=num_samples, replace=True)
            else:
                choice = np.random.permutation(len(pool))[:num_samples]
            out[i] = pool[choice]
        return out


class DistanceNeighborSampler:
    """基于特征距离的邻居采样。"""
    def __init__(self, adj_info, augmentation_manager=None, relation_idx=0, **kwargs):
        self.adj_info = adj_info
        self.augmentation_manager = augmentation_manager
        self.relation_idx = relation_idx
        self.num_neighs = adj_info.shape[-1] if adj_info is not None else 0
        self.num_nodes = adj_info.shape[0] if adj_info is not None else 0

    def set_augmentation_manager(self, mgr):
        self.augmentation_manager = mgr

    def __call__(self, inputs):
        ids = np.asarray(inputs[0]).flatten()
        num_samples = inputs[1]
        features = inputs[2] if len(inputs) > 2 else None
        batch_size = inputs[3] if len(inputs) > 3 else len(ids)
        adj = getattr(self, '_adj_override', None) or self.adj_info
        if adj is None or features is None:
            u = UniformNeighborSampler(adj, self.augmentation_manager, self.relation_idx)
            return u((ids, num_samples))
        features = np.asarray(features, dtype=np.float32)
        rows = np.asarray(adj[ids])
        rows = np.clip(rows, 0, features.shape[0] - 1)
        node_feat = features[ids]
        neighbor_feat = features[rows]
        dist = np.sqrt(((node_feat[:, None, :] - neighbor_feat) ** 2).sum(axis=2))
        eps = 1e-6
        prob = np.exp(-np.clip(dist, 0, 50))
        prob = np.where(prob > 0.001, prob, 0.0)
        row_sum = prob.sum(axis=1, keepdims=True)
        row_sum = np.where(row_sum > 0, row_sum, 1.0)
        prob = prob / row_sum
        out = np.zeros((batch_size, num_samples), dtype=np.int64)
        for i in range(batch_size):
            p = prob[i]
            if p.sum() <= 0:
                p = np.ones_like(p) / len(p)
            idx = np.random.choice(self.num_neighs, size=num_samples, replace=True, p=p)
            out[i] = rows[i, idx]
        return out


class AugmentedNeighborSampler:
    """对抗性图增强用采样器，行为与 DistanceNeighborSampler 一致，便于兼容。"""
    def __init__(self, adj_info, augmentation_manager=None, relation_idx=0, **kwargs):
        self.adj_info = adj_info
        self.augmentation_manager = augmentation_manager
        self.relation_idx = relation_idx
        self.num_neighs = adj_info.shape[-1] if adj_info is not None else 0
        self.num_nodes = adj_info.shape[0] if adj_info is not None else 0

    def set_augmentation_manager(self, mgr):
        self.augmentation_manager = mgr

    def __call__(self, inputs):
        return DistanceNeighborSampler.__call__(self, inputs)
