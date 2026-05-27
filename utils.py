from __future__ import print_function

import numpy as np
import random
import json
import sys
import os
import scipy.io as sio
import scipy.sparse as sp

import networkx as nx
from networkx.readwrite import json_graph
# Support networkx 2.x (2.x uses G.nodes[n] instead of G.node[n])
try:
    parts = nx.__version__.split('.')
    major = int(parts[0]) if parts else 0
except (ValueError, AttributeError):
    major = 0
_NX2 = major >= 2


WALK_LEN=5  
N_WALKS=50


def conversion(x):
    """walk 文件里的 token 转换：优先转 int，失败则原样返回。"""
    try:
        return int(x)
    except (TypeError, ValueError):
        return x


def _pick_first_key(data, candidates):
    for k in candidates:
        if k in data:
            return k
    return None


def _infer_N_from_adj(data, relations):
    """从第一个关系邻接推断节点数 N。"""
    for r in relations:
        if r not in data:
            continue
        A = data[r]
        if hasattr(A, 'shape') and len(A.shape) == 2:
            return int(A.shape[0])
    return None


def _degree_features_from_adj(data, relations, N):
    """无显式特征时用各关系行度拼成节点特征 [N, R]。"""
    cols = []
    for r in relations:
        if r not in data:
            continue
        A = data[r]
        if hasattr(A, 'todense'):
            A = np.asarray(A.todense(), dtype=np.float64)
        else:
            A = np.asarray(A, dtype=np.float64)
        if A.ndim != 2 or A.shape[0] != N:
            continue
        deg = np.asarray(A.sum(axis=1)).reshape(-1)
        cols.append(deg)
    if not cols:
        return np.ones((N, 1), dtype=np.float32)
    return np.stack(cols, axis=1).astype(np.float32)


def _sum_adjs(adjs):
    """稳定地对多关系邻接求和，避免 np.sum 在稀疏矩阵上退化为标量/对象。"""
    if not adjs:
        raise ValueError("adjs 不能为空")
    acc = adjs[0].copy() if hasattr(adjs[0], "copy") else np.array(adjs[0], copy=True)
    for a in adjs[1:]:
        acc = acc + a
    return acc


def load_mat_full(prefix='./example_data/', file_name = 'YelpChi.mat', relations=['net_rur'], train_size=0.8):
    data = sio.loadmat(prefix + file_name)
    # 标签：兼容多种键名（不同数据集会命名不同）
    label_key = _pick_first_key(
        data,
        ['Label', 'label', 'labels', 'y', 'Y', 'ground_truth', 'gt', 'class', 'classes',
         'anomaly_label', 'Anomaly', 'target', 'targets'],
    )
    if label_key is None:
        raise KeyError(
            f"{prefix}{file_name} 中未找到标签变量，请提供 Label/label/y 等之一"
        )
    truelabels = data[label_key]

    N_guess = _infer_N_from_adj(data, relations)

    # 特征：兼容 features / Attributes / X 等；若无则用度特征兜底
    feat_key = _pick_first_key(
        data,
        ['features', 'feature', 'Attributes', 'X', 'x', 'attr', 'Attr', 'feat', 'Feat',
         'node_feat', 'NodeFeat', 'data', 'F', 'embedding', 'embeddings'],
    )
    if feat_key is not None:
        features = data[feat_key].astype(float)
    else:
        if N_guess is None:
            raise KeyError(
                f"{prefix}{file_name} 中既无特征键（features/Attributes/X/...），"
                f"也无法从关系邻接推断节点数，请检查 .mat 内容"
            )
        print(
            f"[load_mat] 警告: 未找到特征矩阵，已用各关系行度构造节点特征，形状=({N_guess}, {len(relations)})"
        )
        features = _degree_features_from_adj(data, relations, N_guess)
    # 统一标签形状：兼容 1xN / Nx1 / 稀疏 / 其他二维存储
    if hasattr(truelabels, 'todense'):
        truelabels = np.asarray(truelabels.todense())
    else:
        truelabels = np.asarray(truelabels)
    truelabels = truelabels.reshape(-1)
    # 确保标签是整数（处理浮点标签，如 0.0, 1.0）
    truelabels = [int(float(label)) for label in truelabels.tolist()]
    features = np.asarray(features.todense()) if hasattr(features, 'todense') else np.asarray(features)
    N = features.shape[0]
    if len(truelabels) != N:
        raise ValueError(
            f"标签长度({len(truelabels)})与特征行数/节点数 N={N} 不一致，请检查 {file_name} 中标签变量 {label_key!r}"
        )
    adj_mat = [data[relation] for relation in relations]

    # 使用 40% / 20% / 40% 的比例划分训练 / 验证 / 测试节点
    all_idx = np.arange(N)
    np.random.shuffle(all_idx)
    n_train = int(0.4 * N)
    n_val = int(0.2 * N)
    n_test = N - n_train - n_val
    train_idx = set(all_idx[:n_train])
    val_idx = set(all_idx[n_train:n_train + n_val])
    test_idx = set(all_idx[n_train + n_val:n_train + n_val + n_test])

    return adj_mat, features, truelabels, train_idx, val_idx, test_idx

def graph_process(graph, features, truelabels, train_idx, val_idx, test_idx):
    print('-------processing graph-------------')
    node_attr = graph.nodes if _NX2 else graph.node
    for node in graph.nodes():
        node_attr[node]['feature'] = features[node,:].tolist()[0]
        node_attr[node]['label'] = [truelabels[node]]
        if node in test_idx:
            node_attr[node]['test'] = True
            node_attr[node]['val'] = False
        elif node in val_idx:
            node_attr[node]['test'] = False
            node_attr[node]['val'] = True
        else:
            node_attr[node]['test'] = False
            node_attr[node]['val'] = False
    broken_count = 0
    for edge in graph.edges():
        graph[edge[0]][edge[1]]['train_removed'] = False
    return graph

def load_data(prefix='./example_data/', file_name = 'YelpChi.mat', relations=['net_rur'], normalize=True, load_walks=False, train_size=0.8):
    adjs, feats, truelabels, train_idx, val_idx, test_idx = load_mat_full(prefix, file_name, relations, train_size)
    gs = [nx.to_networkx_graph(adj) for adj in adjs]
    id_map = {int(i):i for i in range(len(truelabels))}
    # 确保标签值是整数（处理浮点数标签，如 0.0, 1.0）
    class_map = {int(i): int(truelabels[i]) if isinstance(truelabels[i], (float, np.floating)) else int(truelabels[i]) 
                 for i in range(len(truelabels))}
    walks = []
    adj_main = _sum_adjs(adjs)
    G = nx.to_networkx_graph(adj_main)
    gs = [graph_process(g, feats, truelabels, train_idx, val_idx, test_idx) for g in gs]
    G = graph_process(G, feats, truelabels, train_idx, val_idx, test_idx)
    if normalize and not feats is None:
        from sklearn.preprocessing import StandardScaler
        # 仅用训练节点拟合 scaler，避免数据泄漏（val/test 信息泄漏到特征分布）
        train_ids = np.array(sorted([id_map[n] for n in train_idx]), dtype=np.int64)
        train_feats = feats[train_ids]
        scaler = StandardScaler()
        scaler.fit(train_feats)
        feats = scaler.transform(feats)
    if load_walks:
        with open(prefix + "-walks.txt") as fp:
            for line in fp:
                walks.append(map(conversion, line.split()))
    return G, feats, id_map, walks, class_map, gs


def _row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    denom = np.linalg.norm(x, ord=2, axis=1, keepdims=True)
    denom = np.maximum(denom, eps)
    return x / denom


def _minmax_scale(x: np.ndarray, min_clip: float = None, max_clip: float = None, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if min_clip is not None:
        x = np.maximum(x, float(min_clip))
    if max_clip is not None:
        x = np.minimum(x, float(max_clip))
    x_min = np.min(x, axis=0, keepdims=True)
    x_max = np.max(x, axis=0, keepdims=True)
    denom = np.maximum(x_max - x_min, eps)
    return (x - x_min) / denom


def _add_self_loops_to_adj(adj, weight: float = 1.0):
    """为 (稀疏/稠密) 邻接矩阵添加自环。返回同类型的邻接。"""
    if hasattr(adj, "shape") and len(adj.shape) == 2:
        n = int(adj.shape[0])
    else:
        raise ValueError("adj 必须是二维矩阵")

    if sp.issparse(adj):
        eye = sp.eye(n, n, format=adj.format, dtype=adj.dtype) * weight
        return adj + eye
    # numpy / matrix
    a = np.asarray(adj)
    a = a.copy()
    diag_idx = np.arange(n)
    a[diag_idx, diag_idx] = a[diag_idx, diag_idx] + weight
    return a


def load_data_v2(
    prefix='./example_data/',
    file_name='YelpChi.mat',
    relations=('net_rur',),
    feature_norm: str = 'standard',
    add_self_loops: bool = False,
    self_loop_weight: float = 1.0,
    load_walks: bool = False,
    train_size: float = 0.8,
):
    """
    改进版 load_data：
    - 特征归一化可选：none/standard/minmax/l2row
    - 标准化仅用训练节点 fit，避免泄漏
    - 可选给每个关系图 + 主图加入自环
    """
    adjs, feats, truelabels, train_idx, val_idx, test_idx = load_mat_full(prefix, file_name, list(relations), train_size)

    if add_self_loops:
        adjs = [_add_self_loops_to_adj(a, weight=self_loop_weight) for a in adjs]

    gs = [nx.to_networkx_graph(adj) for adj in adjs]
    id_map = {int(i): i for i in range(len(truelabels))}
    class_map = {
        int(i): int(truelabels[i]) if isinstance(truelabels[i], (float, np.floating)) else int(truelabels[i])
        for i in range(len(truelabels))
    }

    walks = []
    # 主图：多关系求和
    adj_main = _sum_adjs(adjs)
    if add_self_loops:
        adj_main = _add_self_loops_to_adj(adj_main, weight=self_loop_weight)
    G = nx.to_networkx_graph(adj_main)

    gs = [graph_process(g, feats, truelabels, train_idx, val_idx, test_idx) for g in gs]
    G = graph_process(G, feats, truelabels, train_idx, val_idx, test_idx)

    # 特征归一化
    if feats is not None:
        feats_arr = np.asarray(feats.todense()) if hasattr(feats, 'todense') else np.asarray(feats)
        feature_norm = (feature_norm or 'none').lower()
        if feature_norm in ('none', 'no', 'false', '0'):
            feats_arr = feats_arr.astype(np.float32)
        elif feature_norm in ('standard', 'zscore', 'z', 'std'):
            from sklearn.preprocessing import StandardScaler
            train_ids = np.array(sorted([id_map[n] for n in train_idx]), dtype=np.int64)
            scaler = StandardScaler()
            scaler.fit(feats_arr[train_ids])
            feats_arr = scaler.transform(feats_arr).astype(np.float32)
        elif feature_norm in ('minmax', '0-1'):
            # 按全体节点列 min/max 缩放到 [0,1]；一般不会引入标签泄漏（无监督统计）
            feats_arr = _minmax_scale(feats_arr).astype(np.float32)
        elif feature_norm in ('l2row', 'l2', 'rowl2'):
            feats_arr = _row_l2_normalize(feats_arr).astype(np.float32)
        else:
            raise ValueError(f"未知 feature_norm={feature_norm!r}，可选: none/standard/minmax/l2row")
    else:
        feats_arr = None

    if load_walks:
        with open(prefix + "-walks.txt") as fp:
            for line in fp:
                walks.append(map(conversion, line.split()))

    return G, feats_arr, id_map, walks, class_map, gs

def run_random_walks(G, nodes, num_walks=N_WALKS):
    pairs = []
    for count, node in enumerate(nodes):
        if G.degree(node) == 0:
            continue
        for i in range(num_walks):
            curr_node = node
            for j in range(WALK_LEN):
                next_node = random.choice(G.neighbors(curr_node))
                # self co-occurrences are useless
                if curr_node != node:
                    pairs.append((node,curr_node))
                curr_node = next_node
        if count % 1000 == 0:
            print("Done walks for", count, "nodes")
    return pairs

if __name__ == "__main__":
    """ Run random walks """
    graph_file = sys.argv[1]
    out_file = sys.argv[2]
    G_data = json.load(open(graph_file))
    G = json_graph.node_link_graph(G_data)
    node_attr = G.nodes if _NX2 else G.node
    nodes = [n for n in G.nodes() if not node_attr[n]["val"] and not node_attr[n]["test"]]
    G = G.subgraph(nodes)
    pairs = run_random_walks(G, nodes)
    with open(out_file, "w") as fp:
        fp.write("\n".join([str(p[0]) + "\t" + str(p[1]) for p in pairs]))
