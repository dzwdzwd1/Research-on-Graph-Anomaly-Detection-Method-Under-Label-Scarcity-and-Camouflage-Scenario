# from __future__ import division
# from __future__ import print_function

# import numpy as np

# np.random.seed(123)

# class EdgeMinibatchIterator(object):
    
#     """ This minibatch iterator iterates over batches of sampled edges or
#     random pairs of co-occuring edges.

#     G -- networkx graph
#     id2idx -- dict mapping node ids to index in feature tensor
#     placeholders -- tensorflow placeholders object
#     context_pairs -- if not none, then a list of co-occuring node pairs (from random walks)
#     batch_size -- size of the minibatches
#     max_degree -- maximum size of the downsampled adjacency lists
#     n2v_retrain -- signals that the iterator is being used to add new embeddings to a n2v model
#     fixed_n2v -- signals that the iterator is being used to retrain n2v with only existing nodes as context
#     """
#     def __init__(self, G, id2idx, 
#             placeholders, context_pairs=None, batch_size=100, max_degree=25,
#             n2v_retrain=False, fixed_n2v=False,
#             **kwargs):

#         self.G = G
#         self.nodes = G.nodes()
#         self.id2idx = id2idx
#         self.placeholders = placeholders
#         self.batch_size = batch_size
#         self.max_degree = max_degree
#         self.batch_num = 0

#         self.nodes = np.random.permutation(G.nodes())
#         self.adj, self.deg = self.construct_adj()
#         self.test_adj = self.construct_test_adj()
#         if context_pairs is None:
#             edges = G.edges()
#         else:
#             edges = context_pairs
#         self.train_edges = self.edges = np.random.permutation(edges)
#         if not n2v_retrain:
#             self.train_edges = self._remove_isolated(self.train_edges)
#             self.val_edges = [e for e in G.edges() if G[e[0]][e[1]]['train_removed']]
#         else:
#             if fixed_n2v:
#                 self.train_edges = self.val_edges = self._n2v_prune(self.edges)
#             else:
#                 self.train_edges = self.val_edges = self.edges

#         print(len([n for n in G.nodes() if not G.node[n]['test'] and not G.node[n]['val']]), 'train nodes')
#         print(len([n for n in G.nodes() if G.node[n]['test'] or G.node[n]['val']]), 'test nodes')
#         self.val_set_size = len(self.val_edges)

#     def _n2v_prune(self, edges):
#         is_val = lambda n : _node_attr(self.G)[n]["val"] or _node_attr(self.G)[n]["test"]
#         return [e for e in edges if not is_val(e[1])]

#     def _remove_isolated(self, edge_list):
#         new_edge_list = []
#         missing = 0
#         for n1, n2 in edge_list:
#             if not n1 in _node_attr(self.G) or not n2 in _node_attr(self.G):
#                 missing += 1
#                 continue
#             if (self.deg[self.id2idx[n1]] == 0 or self.deg[self.id2idx[n2]] == 0) \
#                     and (not self.G.node[n1]['test'] or self.G.node[n1]['val']) \
#                     and (not self.G.node[n2]['test'] or self.G.node[n2]['val']):
#                 continue
#             else:
#                 new_edge_list.append((n1,n2))
#         print("Unexpected missing:", missing)
#         return new_edge_list

#     def construct_adj(self):
#         adj = len(self.id2idx)*np.ones((len(self.id2idx)+1, self.max_degree))
#         deg = np.zeros((len(self.id2idx),))

#         for nodeid in self.G.nodes():
#             if self.G.node[nodeid]['test'] or self.G.node[nodeid]['val']:
#                 continue
#             neighbors = np.array([self.id2idx[neighbor] 
#                 for neighbor in self.G.neighbors(nodeid)
#                 if (not self.G[nodeid][neighbor]['train_removed'])])
#             deg[self.id2idx[nodeid]] = len(neighbors)
#             if len(neighbors) == 0:
#                 continue
#             if len(neighbors) > self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
#             elif len(neighbors) < self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
#             adj[self.id2idx[nodeid], :] = neighbors
#         return adj, deg

#     def construct_test_adj(self):
#         adj = len(self.id2idx)*np.ones((len(self.id2idx)+1, self.max_degree))
#         for nodeid in self.G.nodes():
#             neighbors = np.array([self.id2idx[neighbor] 
#                 for neighbor in self.G.neighbors(nodeid)])
#             if len(neighbors) == 0:
#                 continue
#             if len(neighbors) > self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
#             elif len(neighbors) < self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
#             adj[self.id2idx[nodeid], :] = neighbors
#         return adj

#     def end(self):
#         return self.batch_num * self.batch_size >= len(self.train_edges)

#     def batch_feed_dict(self, batch_edges):
#         batch1 = []
#         batch2 = []
#         for node1, node2 in batch_edges:
#             batch1.append(self.id2idx[node1])
#             batch2.append(self.id2idx[node2])

#         feed_dict = dict()
#         feed_dict.update({self.placeholders['batch_size'] : len(batch_edges)})
#         feed_dict.update({self.placeholders['batch1']: batch1})
#         feed_dict.update({self.placeholders['batch2']: batch2})

#         return feed_dict

#     def next_minibatch_feed_dict(self):
#         start_idx = self.batch_num * self.batch_size
#         self.batch_num += 1
#         end_idx = min(start_idx + self.batch_size, len(self.train_edges))
#         batch_edges = self.train_edges[start_idx : end_idx]
#         return self.batch_feed_dict(batch_edges)

#     def num_training_batches(self):
#         return len(self.train_edges) // self.batch_size + 1

#     def val_feed_dict(self, size=None):
#         edge_list = self.val_edges
#         if size is None:
#             return self.batch_feed_dict(edge_list)
#         else:
#             ind = np.random.permutation(len(edge_list))
#             val_edges = [edge_list[i] for i in ind[:min(size, len(ind))]]
#             return self.batch_feed_dict(val_edges)

#     def incremental_val_feed_dict(self, size, iter_num):
#         edge_list = self.val_edges
#         val_edges = edge_list[iter_num*size:min((iter_num+1)*size, 
#             len(edge_list))]
#         return self.batch_feed_dict(val_edges), (iter_num+1)*size >= len(self.val_edges), val_edges

#     def incremental_embed_feed_dict(self, size, iter_num):
#         node_list = self.nodes
#         val_nodes = node_list[iter_num*size:min((iter_num+1)*size, 
#             len(node_list))]
#         val_edges = [(n,n) for n in val_nodes]
#         return self.batch_feed_dict(val_edges), (iter_num+1)*size >= len(node_list), val_edges

#     def label_val(self):
#         train_edges = []
#         val_edges = []
#         for n1, n2 in self.G.edges():
#             if (self.G.node[n1]['val'] or self.G.node[n1]['test'] 
#                     or self.G.node[n2]['val'] or self.G.node[n2]['test']):
#                 val_edges.append((n1,n2))
#             else:
#                 train_edges.append((n1,n2))
#         return train_edges, val_edges

#     def shuffle(self):
#         """ Re-shuffle the training set.
#             Also reset the batch number.
#         """
#         self.train_edges = np.random.permutation(self.train_edges)
#         self.nodes = np.random.permutation(self.nodes)
#         self.batch_num = 0

# class NodeMinibatchIterator(object):
    
#     """ 
#     This minibatch iterator iterates over nodes for supervised learning.

#     G -- networkx graph
#     id2idx -- dict mapping node ids to integer values indexing feature tensor
#     placeholders -- standard tensorflow placeholders object for feeding
#     label_map -- map from node ids to class values (integer or list)
#     num_classes -- number of output classes
#     batch_size -- size of the minibatches
#     max_degree -- maximum size of the downsampled adjacency lists
#     """
#     def __init__(self, G, id2idx, 
#             placeholders, label_map, num_classes, 
#             batch_size=100, max_degree=25,
#             **kwargs):

#         self.G = G
#         self.nodes = G.nodes()
#         self.id2idx = id2idx
#         self.placeholders = placeholders
#         self.batch_size = batch_size
#         self.max_degree = max_degree
#         self.batch_num = 0
#         self.label_map = label_map
#         self.num_classes = num_classes

#         self.adj, self.deg = self.construct_adj()
#         self.test_adj = self.construct_test_adj()

#         self.val_nodes = [n for n in self.G.nodes() if self.G.node[n]['val']]
#         self.test_nodes = [n for n in self.G.nodes() if self.G.node[n]['test']]

#         self.no_train_nodes_set = set(self.val_nodes + self.test_nodes)
#         self.train_nodes = set(G.nodes()).difference(self.no_train_nodes_set)
#         # don't train on nodes that only have edges to test set
#         self.train_nodes = [n for n in self.train_nodes if self.deg[id2idx[n]] > 0]

#     def _make_label_vec(self, node):
#         label = self.label_map[node]
#         if isinstance(label, list):
#             label_vec = np.array(label)
#         else:
#             label_vec = np.zeros((self.num_classes))
#             class_ind = self.label_map[node]
#             label_vec[class_ind] = 1
#         return label_vec

#     def construct_adj(self):
#         adj = len(self.id2idx)*np.ones((len(self.id2idx)+1, self.max_degree))
#         deg = np.zeros((len(self.id2idx),))

#         for nodeid in self.G.nodes():
#             if self.G.node[nodeid]['test'] or self.G.node[nodeid]['val']:
#                 continue
#             neighbors = np.array([self.id2idx[neighbor] 
#                 for neighbor in self.G.neighbors(nodeid)
#                 if (not self.G[nodeid][neighbor]['train_removed'])])
#             deg[self.id2idx[nodeid]] = len(neighbors)
#             if len(neighbors) == 0:
#                 continue
#             if len(neighbors) > self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
#             elif len(neighbors) < self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
#             adj[self.id2idx[nodeid], :] = neighbors
#         return adj, deg

#     def construct_test_adj(self):
#         adj = len(self.id2idx)*np.ones((len(self.id2idx)+1, self.max_degree))
#         for nodeid in self.G.nodes():
#             neighbors = np.array([self.id2idx[neighbor] 
#                 for neighbor in self.G.neighbors(nodeid)])
#             if len(neighbors) == 0:
#                 continue
#             if len(neighbors) > self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
#             elif len(neighbors) < self.max_degree:
#                 neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
#             adj[self.id2idx[nodeid], :] = neighbors
#         return adj

#     def end(self):
#         return self.batch_num * self.batch_size >= len(self.train_nodes)

#     def batch_feed_dict(self, batch_nodes, val=False):
#         batch1id = batch_nodes
#         batch1 = [self.id2idx[n] for n in batch1id]
              
#         labels = np.vstack([self._make_label_vec(node) for node in batch1id])
#         feed_dict = dict()
#         feed_dict.update({self.placeholders['batch_size'] : len(batch1)})
#         feed_dict.update({self.placeholders['batch']: batch1})
#         feed_dict.update({self.placeholders['labels']: labels})

#         return feed_dict, labels

#     def node_val_feed_dict(self, size=None, test=False):
#         if test:
#             val_nodes = self.test_nodes
#         else:
#             val_nodes = self.val_nodes
#         if not size is None:
#             val_nodes = np.random.choice(val_nodes, size, replace=True)
#         # add a dummy neighbor
#         ret_val = self.batch_feed_dict(val_nodes)
#         return ret_val[0], ret_val[1]

#     def incremental_node_val_feed_dict(self, size, iter_num, test=False):
#         if test:
#             val_nodes = self.test_nodes
#         else:
#             val_nodes = self.val_nodes
#         val_node_subset = val_nodes[iter_num*size:min((iter_num+1)*size, 
#             len(val_nodes))]

#         # add a dummy neighbor
#         ret_val = self.batch_feed_dict(val_node_subset)
#         return ret_val[0], ret_val[1], (iter_num+1)*size >= len(val_nodes), val_node_subset

#     def num_training_batches(self):
#         return len(self.train_nodes) // self.batch_size + 1

#     def next_minibatch_feed_dict(self):
#         start_idx = self.batch_num * self.batch_size
#         self.batch_num += 1
#         end_idx = min(start_idx + self.batch_size, len(self.train_nodes))
#         batch_nodes = self.train_nodes[start_idx : end_idx]
#         return self.batch_feed_dict(batch_nodes)

#     def incremental_embed_feed_dict(self, size, iter_num):
#         node_list = self.nodes
#         val_nodes = node_list[iter_num*size:min((iter_num+1)*size, 
#             len(node_list))]
#         return self.batch_feed_dict(val_nodes), (iter_num+1)*size >= len(node_list), val_nodes

#     def shuffle(self):
#         """ Re-shuffle the training set.
#             Also reset the batch number.
#         """
#         self.train_nodes = np.random.permutation(self.train_nodes)
#         self.batch_num = 0



from __future__ import division
from __future__ import print_function

import numpy as np
import networkx as nx

# networkx 2.x uses G.nodes, 1.x uses G.node (2.x removed G.node)
def _node_attr(G):
    if hasattr(G, 'node'):
        return G.node
    return G.nodes


def _label_map_class_index(label_map, node):
    """将 label_map 中的标签转为类别下标。类别 0 视为正常，非 0 视为异常。"""
    label = label_map[node]
    if isinstance(label, (list, np.ndarray)):
        arr = np.asarray(label, dtype=float)
        return int(np.argmax(arr))
    if isinstance(label, (float, np.floating, np.integer)):
        return int(label)
    return int(label)


np.random.seed(123)

class EdgeMinibatchIterator(object):
    
    """ This minibatch iterator iterates over batches of sampled edges or
    random pairs of co-occuring edges.

    G -- networkx graph
    id2idx -- dict mapping node ids to index in feature tensor
    placeholders -- tensorflow placeholders object
    context_pairs -- if not none, then a list of co-occuring node pairs (from random walks)
    batch_size -- size of the minibatches
    max_degree -- maximum size of the downsampled adjacency lists
    n2v_retrain -- signals that the iterator is being used to add new embeddings to a n2v model
    fixed_n2v -- signals that the iterator is being used to retrain n2v with only existing nodes as context
    """
    def __init__(self, G, id2idx, 
            placeholders, context_pairs=None, batch_size=100, max_degree=25,
            n2v_retrain=False, fixed_n2v=False, features=None,
            **kwargs):

        self.G = G
        self.nodes = G.nodes()
        self.id2idx = id2idx
        self.placeholders = placeholders
        self.batch_size = batch_size
        self.max_degree = max_degree
        self.batch_num = 0
        self.features = features  # 新增：存储节点特征

        self.nodes = np.random.permutation(G.nodes())
        self.adj, self.deg = self.construct_adj()
        self.test_adj = self.construct_test_adj()
        if context_pairs is None:
            edges = G.edges()
        else:
            edges = context_pairs
        self.train_edges = self.edges = np.random.permutation(edges)
        if not n2v_retrain:
            self.train_edges = self._remove_isolated(self.train_edges)
            self.val_edges = [e for e in G.edges() if G[e[0]][e[1]]['train_removed']]
        else:
            if fixed_n2v:
                self.train_edges = self.val_edges = self._n2v_prune(self.edges)
            else:
                self.train_edges = self.val_edges = self.edges

        print(len([n for n in G.nodes() if not _node_attr(G)[n]['test'] and not _node_attr(G)[n]['val']]), 'train nodes')
        print(len([n for n in G.nodes() if _node_attr(G)[n]['test'] or _node_attr(G)[n]['val']]), 'test nodes')
        self.val_set_size = len(self.val_edges)

        # 新增：图增强相关属性
        self.augmentation_enabled = kwargs.get('enable_augmentation', False)
        self.augmented_edges = set()

    def _n2v_prune(self, edges):
        is_val = lambda n : _node_attr(self.G)[n]["val"] or _node_attr(self.G)[n]["test"]
        return [e for e in edges if not is_val(e[1])]

    def _remove_isolated(self, edge_list):
        new_edge_list = []
        missing = 0
        for n1, n2 in edge_list:
            if not n1 in _node_attr(self.G) or not n2 in _node_attr(self.G):
                missing += 1
                continue
            if (self.deg[self.id2idx[n1]] == 0 or self.deg[self.id2idx[n2]] == 0) \
                    and (not _node_attr(self.G)[n1]['test'] or _node_attr(self.G)[n1]['val']) \
                    and (not _node_attr(self.G)[n2]['test'] or _node_attr(self.G)[n2]['val']):
                continue
            else:
                new_edge_list.append((n1,n2))
        print("Unexpected missing:", missing)
        return new_edge_list

    def construct_adj(self):
        # 用 len(self.id2idx) - 1 替换 len(self.id2idx) 作为填充值
        max_idx = len(self.id2idx) - 1  # 有效最大索引
        adj = max_idx * np.ones((len(self.id2idx) + 1, self.max_degree), dtype=np.int32)  # 修复此处
        deg = np.zeros((len(self.id2idx),), dtype=np.int32)

        for nodeid in self.G.nodes():
            if _node_attr(self.G)[nodeid]['test'] or _node_attr(self.G)[nodeid]['val']:
                continue
            neighbors = np.array([self.id2idx[neighbor] 
                for neighbor in self.G.neighbors(nodeid)
                if (not self.G[nodeid][neighbor]['train_removed'])])
            deg[self.id2idx[nodeid]] = len(neighbors)
            if len(neighbors) == 0:
                continue
            if len(neighbors) > self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
            elif len(neighbors) < self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
            adj[self.id2idx[nodeid], :] = neighbors
        return adj, deg

    def construct_test_adj(self):
        # 同样修改填充值
        max_idx = len(self.id2idx) - 1  # 有效最大索引
        adj = max_idx * np.ones((len(self.id2idx) + 1, self.max_degree), dtype=np.int32)  # 修复此处
        for nodeid in self.G.nodes():
            neighbors = np.array([self.id2idx[neighbor] 
                for neighbor in self.G.neighbors(nodeid)])
            if len(neighbors) == 0:
                continue
            if len(neighbors) > self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
            elif len(neighbors) < self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
            adj[self.id2idx[nodeid], :] = neighbors
        return adj

    def end(self):
        return self.batch_num * self.batch_size >= len(self.train_edges)

    def batch_feed_dict(self, batch_edges):
        batch1 = []
        batch2 = []
        for node1, node2 in batch_edges:
            batch1.append(self.id2idx[node1])
            batch2.append(self.id2idx[node2])

        feed_dict = dict()
        feed_dict.update({self.placeholders['batch_size'] : len(batch_edges)})
        feed_dict.update({self.placeholders['batch1']: batch1})
        feed_dict.update({self.placeholders['batch2']: batch2})

        return feed_dict

    def next_minibatch_feed_dict(self):
        start_idx = self.batch_num * self.batch_size
        self.batch_num += 1
        end_idx = min(start_idx + self.batch_size, len(self.train_edges))
        batch_edges = self.train_edges[start_idx : end_idx]
        return self.batch_feed_dict(batch_edges)

    def num_training_batches(self):
        return len(self.train_edges) // self.batch_size + 1

    def val_feed_dict(self, size=None):
        edge_list = self.val_edges
        if size is None:
            return self.batch_feed_dict(edge_list)
        else:
            ind = np.random.permutation(len(edge_list))
            val_edges = [edge_list[i] for i in ind[:min(size, len(ind))]]
            return self.batch_feed_dict(val_edges)

    def incremental_val_feed_dict(self, size, iter_num):
        edge_list = self.val_edges
        val_edges = edge_list[iter_num*size:min((iter_num+1)*size, 
            len(edge_list))]
        return self.batch_feed_dict(val_edges), (iter_num+1)*size >= len(self.val_edges), val_edges

    def incremental_embed_feed_dict(self, size, iter_num):
        node_list = self.nodes
        val_nodes = node_list[iter_num*size:min((iter_num+1)*size, 
            len(node_list))]
        val_edges = [(n,n) for n in val_nodes]
        return self.batch_feed_dict(val_edges), (iter_num+1)*size >= len(node_list), val_edges

    def label_val(self):
        train_edges = []
        val_edges = []
        for n1, n2 in self.G.edges():
            if (_node_attr(self.G)[n1]['val'] or _node_attr(self.G)[n1]['test'] 
                    or _node_attr(self.G)[n2]['val'] or _node_attr(self.G)[n2]['test']):
                val_edges.append((n1,n2))
            else:
                train_edges.append((n1,n2))
        return train_edges, val_edges

    def shuffle(self):
        """ Re-shuffle the training set.
            Also reset the batch number.
        """
        self.train_edges = np.random.permutation(self.train_edges)
        self.nodes = np.random.permutation(self.nodes)
        self.batch_num = 0

    # 新增：图增强相关方法
    def get_node_features(self, node_indices):
        """获取节点特征 - 用于增强兼容性计算"""
        if self.features is not None:
            # 将节点ID转换为特征索引
            feature_indices = []
            for node_id in node_indices:
                if node_id in self.id2idx:
                    feature_indices.append(self.id2idx[node_id])
                else:
                    # 如果节点不在id2idx中，使用0索引（通常是填充节点）
                    feature_indices.append(0)
            
            # 确保索引不越界
            feature_indices = [min(idx, self.features.shape[0]-1) for idx in feature_indices]
            
            return self.features[feature_indices]
        else:
            # 如果没有特征，返回随机特征作为后备
            return np.random.random((len(node_indices), 64))
    
    def get_node_degrees(self, node_indices):
        """获取节点度数 - 用于结构相似性计算"""
        degrees = []
        for node_id in node_indices:
            if node_id in self.id2idx:
                degrees.append(self.deg[self.id2idx[node_id]])
            else:
                degrees.append(0)
        return np.array(degrees)
    
    def get_neighbors(self, node_id):
        """获取节点的邻居列表"""
        if node_id in self.G:
            return list(self.G.neighbors(node_id))
        else:
            return []

class NodeMinibatchIterator(object):
    
    """ 
    This minibatch iterator iterates over nodes for supervised learning.

    G -- networkx graph
    id2idx -- dict mapping node ids to integer values indexing feature tensor
    placeholders -- standard tensorflow placeholders object for feeding
    label_map -- map from node ids to class values (integer or list)
    num_classes -- number of output classes
    batch_size -- size of the minibatches
    max_degree -- maximum size of the downsampled adjacency lists
    """
    def __init__(self, G, id2idx, 
            placeholders, label_map, num_classes, 
            batch_size=100, max_degree=25, features=None,
            **kwargs):

        self.G = G
        self.nodes = G.nodes()
        self.id2idx = id2idx
        self.placeholders = placeholders
        self.batch_size = batch_size
        self.max_degree = max_degree
        self.batch_num = 0
        self.label_map = label_map
        self.num_classes = num_classes
        self.features = features  # 新增：存储节点特征

        self.adj, self.deg = self.construct_adj()
        self.test_adj = self.construct_test_adj()

        self.val_nodes = [n for n in self.G.nodes() if _node_attr(self.G)[n]['val']]
        self.test_nodes = [n for n in self.G.nodes() if _node_attr(self.G)[n]['test']]

        self.no_train_nodes_set = set(self.val_nodes + self.test_nodes)
        self.train_nodes = set(G.nodes()).difference(self.no_train_nodes_set)
        # don't train on nodes that only have edges to test set
        self.train_nodes = [n for n in self.train_nodes if self.deg[id2idx[n]] > 0]

        # 仅在训练集节点中保留一小部分标签用于监督学习（其余训练节点视为无标签，但仍参与前向与无监督/一致性训练）
        self.train_label_rate = float(kwargs.get('train_label_rate', 1.0))
        # 为了可复现实验，可传入 train_label_seed；默认使用 numpy 全局随机种子
        self.train_label_seed = kwargs.get('train_label_seed', None)
        self.labeled_normal_count = kwargs.get('labeled_normal_count', None)
        self.labeled_anomaly_count = kwargs.get('labeled_anomaly_count', None)
        rng = np.random.RandomState(self.train_label_seed) if self.train_label_seed is not None else np.random
        n_train = len(self.train_nodes)

        # 优先：同时指定正常/异常有标数量（且均 >=0）时，在训练集内分层抽样；其余训练节点无标签
        # 若任一为负数，视为关闭分层，回退到全监督或按比例抽样（便于消融实验）
        if (self.labeled_normal_count is not None and self.labeled_anomaly_count is not None
                and self.labeled_normal_count >= 0 and self.labeled_anomaly_count >= 0):
            train_normal = [n for n in self.train_nodes if _label_map_class_index(label_map, n) == 0]
            train_anomaly = [n for n in self.train_nodes if _label_map_class_index(label_map, n) != 0]
            want_n = max(0, int(self.labeled_normal_count))
            want_a = max(0, int(self.labeled_anomaly_count))
            take_n = min(want_n, len(train_normal))
            take_a = min(want_a, len(train_anomaly))
            chosen = []
            if take_n > 0:
                chosen.extend(
                    rng.choice(np.asarray(train_normal, dtype=object), size=take_n, replace=False).tolist())
            if take_a > 0:
                chosen.extend(
                    rng.choice(np.asarray(train_anomaly, dtype=object), size=take_a, replace=False).tolist())
            self.labeled_train_nodes = set(chosen)
        elif self.train_label_rate >= 1.0:
            self.labeled_train_nodes = set(self.train_nodes)
        else:
            n_labeled = max(1, int(round(n_train * self.train_label_rate))) if n_train > 0 else 0
            if n_labeled <= 0:
                self.labeled_train_nodes = set()
            else:
                chosen = rng.choice(np.asarray(self.train_nodes), size=min(n_labeled, n_train), replace=False)
                self.labeled_train_nodes = set(chosen.tolist() if hasattr(chosen, 'tolist') else list(chosen))

        # 新增：图增强相关属性
        self.augmentation_enabled = kwargs.get('enable_augmentation', False)
        self.augmented_edges = set()
        self.edge_drop_mask = {}  # 边丢弃掩码

        print(f"训练节点: {len(self.train_nodes)}, 验证节点: {len(self.val_nodes)}, 测试节点: {len(self.test_nodes)}")
        if (self.labeled_normal_count is not None and self.labeled_anomaly_count is not None
                and self.labeled_normal_count >= 0 and self.labeled_anomaly_count >= 0):
            print(
                f"训练集标注(分层): 目标 正常{self.labeled_normal_count}+异常{self.labeled_anomaly_count}="
                f"{self.labeled_normal_count + self.labeled_anomaly_count}, "
                f"实际标注: {len(self.labeled_train_nodes)}/{len(self.train_nodes)}"
            )
        elif self.train_label_rate >= 1.0:
            print(f"训练集标注: 全监督 (标注训练节点: {len(self.labeled_train_nodes)}/{len(self.train_nodes)})")
        else:
            print(f"训练集标注比例: {self.train_label_rate:.4f} (标注训练节点: {len(self.labeled_train_nodes)}/{len(self.train_nodes)})")
        if self.features is not None:
            print(f"特征维度: {self.features.shape}")

    def _make_label_vec(self, node):
        label = self.label_map[node]
        if isinstance(label, list):
            label_vec = np.array(label)
        else:
            label_vec = np.zeros((self.num_classes))
            class_ind = self.label_map[node]
            # 确保 class_ind 是整数（处理浮点数标签，如 0.0, 1.0）
            if isinstance(class_ind, (float, np.floating)):
                class_ind = int(class_ind)
            elif isinstance(class_ind, np.ndarray):
                class_ind = int(class_ind.item())
            else:
                class_ind = int(class_ind)
            label_vec[class_ind] = 1
        return label_vec

    def construct_adj(self):
        max_idx = len(self.id2idx) - 1  # 有效最大索引
        adj = max_idx * np.ones((len(self.id2idx) + 1, self.max_degree), dtype=np.int32)  # 修复此处
        deg = np.zeros((len(self.id2idx),), dtype=np.int32)

        for nodeid in self.G.nodes():
            if _node_attr(self.G)[nodeid]['test'] or _node_attr(self.G)[nodeid]['val']:
                continue
            neighbors = np.array([self.id2idx[neighbor] 
                for neighbor in self.G.neighbors(nodeid)
                if (not self.G[nodeid][neighbor]['train_removed'])])
            deg[self.id2idx[nodeid]] = len(neighbors)
            if len(neighbors) == 0:
                continue
            if len(neighbors) > self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
            elif len(neighbors) < self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
            adj[self.id2idx[nodeid], :] = neighbors
            # 在 NodeMinibatchIterator.construct_adj 方法末尾添加
        return adj, deg

    def construct_test_adj(self):
        max_idx = len(self.id2idx) - 1  # 有效最大索引
        adj = max_idx * np.ones((len(self.id2idx) + 1, self.max_degree), dtype=np.int32)  # 修复此处
        for nodeid in self.G.nodes():
            neighbors = np.array([self.id2idx[neighbor] 
                for neighbor in self.G.neighbors(nodeid)])
            if len(neighbors) == 0:
                continue
            if len(neighbors) > self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=False)
            elif len(neighbors) < self.max_degree:
                neighbors = np.random.choice(neighbors, self.max_degree, replace=True)
            adj[self.id2idx[nodeid], :] = neighbors
        return adj

    def end(self):
        return self.batch_num * self.batch_size >= len(self.train_nodes)

    def batch_feed_dict(self, batch_nodes, val=False):
        batch1id = batch_nodes
        batch1 = [self.id2idx[n] for n in batch1id]
              
        labels = np.vstack([self._make_label_vec(node) for node in batch1id])
        if val:
            label_mask = np.ones((len(batch1id),), dtype=np.float32)
        else:
            label_mask = np.asarray([1.0 if node in self.labeled_train_nodes else 0.0 for node in batch1id], dtype=np.float32)
        feed_dict = dict()
        feed_dict.update({self.placeholders['batch_size'] : len(batch1)})
        feed_dict.update({self.placeholders['batch']: batch1})
        feed_dict.update({self.placeholders['labels']: labels})
        # 可选：如果上层 placeholders 声明了 label_mask，则写入；否则保持兼容（调用方可直接从 feed_dict['label_mask'] 取）
        mask_key = self.placeholders.get('label_mask', 'label_mask') if isinstance(self.placeholders, dict) else 'label_mask'
        feed_dict.update({mask_key: label_mask})

        return feed_dict, labels

    def node_val_feed_dict(self, size=None, test=False):
        if test:
            val_nodes = self.test_nodes
        else:
            val_nodes = self.val_nodes
        if not size is None:
            val_nodes = np.random.choice(val_nodes, size, replace=True)
        # add a dummy neighbor
        ret_val = self.batch_feed_dict(val_nodes, val=True)
        return ret_val[0], ret_val[1]

    def incremental_node_val_feed_dict(self, size, iter_num, test=False):
        if test:
            val_nodes = self.test_nodes
        else:
            val_nodes = self.val_nodes
        val_node_subset = val_nodes[iter_num*size:min((iter_num+1)*size, 
            len(val_nodes))]

        # add a dummy neighbor
        ret_val = self.batch_feed_dict(val_node_subset, val=True)
        return ret_val[0], ret_val[1], (iter_num+1)*size >= len(val_nodes), val_node_subset

    def num_training_batches(self):
        return len(self.train_nodes) // self.batch_size + 1

    def next_minibatch_feed_dict(self):
        start_idx = self.batch_num * self.batch_size
        self.batch_num += 1
        end_idx = min(start_idx + self.batch_size, len(self.train_nodes))
        batch_nodes = self.train_nodes[start_idx : end_idx]
        return self.batch_feed_dict(batch_nodes)

    def incremental_embed_feed_dict(self, size, iter_num):
        node_list = self.nodes
        val_nodes = node_list[iter_num*size:min((iter_num+1)*size, 
            len(node_list))]
        return self.batch_feed_dict(val_nodes), (iter_num+1)*size >= len(node_list), val_nodes

    def shuffle(self):
        """ Re-shuffle the training set.
            Also reset the batch number.
        """
        self.train_nodes = np.random.permutation(self.train_nodes)
        self.batch_num = 0

    # 新增：图增强相关方法
    def get_node_features(self, node_indices):
        """获取节点特征 - 用于增强兼容性计算"""
        if self.features is not None:
            # 将节点ID转换为特征索引
            feature_indices = []
            for node_id in node_indices:
                if isinstance(node_id, (int, np.integer)) and node_id in self.id2idx:
                    feature_indices.append(self.id2idx[node_id])
                else:
                    # 如果节点不在id2idx中，使用0索引（通常是填充节点）
                    feature_indices.append(0)
            
            # 确保索引不越界
            feature_indices = [min(idx, self.features.shape[0]-1) for idx in feature_indices]
            
            return self.features[feature_indices]
        else:
            # 如果没有特征，返回随机特征作为后备
            feature_dim = 64  # 默认特征维度
            return np.random.random((len(node_indices), feature_dim))
    
    def get_node_degrees(self, node_indices):
        """获取节点度数 - 用于结构相似性计算"""
        degrees = []
        for node_id in node_indices:
            if node_id in self.id2idx:
                idx = self.id2idx[node_id]
                if idx < len(self.deg):
                    degrees.append(self.deg[idx])
                else:
                    degrees.append(0)
            else:
                degrees.append(0)
        return np.array(degrees)
    
    def get_neighbors(self, node_id):
        """获取节点的邻居列表"""
        if node_id in self.G:
            return list(self.G.neighbors(node_id))
        else:
            return []
    
    def get_graph_structure(self):
        """获取图结构信息 - 用于兼容性计算"""
        return self.G
    
    def apply_edge_drop_mask(self, node_ids, drop_probabilities):
        """应用边丢弃掩码"""
        for node_id, drop_prob in zip(node_ids, drop_probabilities):
            self.edge_drop_mask[node_id] = drop_prob
    
    def get_edge_drop_probability(self, node_id):
        """获取节点的边丢弃概率"""
        return self.edge_drop_mask.get(node_id, 0.0)
    
    def add_augmented_edge(self, node1, node2, weight=1.0):
        """添加增强边"""
        edge = (min(node1, node2), max(node1, node2))  # 标准化边表示
        self.augmented_edges.add(edge)
        return True
    
    def get_augmented_edges(self):
        """获取所有增强边"""
        return list(self.augmented_edges)
    
    def has_augmented_edge(self, node1, node2):
        """检查是否存在增强边"""
        edge = (min(node1, node2), max(node1, node2))
        return edge in self.augmented_edges
    
    def compute_feature_similarity(self, node1_indices, node2_indices):
        """计算特征相似度"""
        features1 = self.get_node_features(node1_indices)
        features2 = self.get_node_features(node2_indices)
        
        if features1.shape[1] != features2.shape[1]:
            # 特征维度不匹配，返回默认相似度
            return np.ones(len(node1_indices)) * 0.5
        
        # 计算余弦相似度
        similarities = []
        for i in range(len(node1_indices)):
            feat1 = features1[i]
            feat2 = features2[i]
            
            dot_product = np.dot(feat1, feat2)
            norm1 = np.linalg.norm(feat1)
            norm2 = np.linalg.norm(feat2)
            
            if norm1 == 0 or norm2 == 0:
                similarity = 0.0
            else:
                similarity = dot_product / (norm1 * norm2)
            
            similarities.append(max(0.0, min(1.0, similarity)))
        
        return np.array(similarities)
    
    def compute_structure_similarity(self, node1_indices, node2_indices):
        """计算结构相似度（Jaccard相似度）"""
        similarities = []
        
        for i in range(len(node1_indices)):
            node1 = node1_indices[i]
            node2 = node2_indices[i]
            
            neighbors1 = set(self.get_neighbors(node1))
            neighbors2 = set(self.get_neighbors(node2))
            
            if not neighbors1 and not neighbors2:
                similarity = 0.0
            else:
                intersection = len(neighbors1.intersection(neighbors2))
                union = len(neighbors1.union(neighbors2))
                similarity = intersection / union if union > 0 else 0.0
            
            similarities.append(similarity)
        
        return np.array(similarities)
    
    def compute_compatibility(self, node1_indices, node2_indices, weights=None):
        """计算节点兼容性"""
        if weights is None:
            weights = [0.6, 0.4]  # 默认权重：特征相似度0.6，结构相似度0.4
        
        feature_sim = self.compute_feature_similarity(node1_indices, node2_indices)
        structure_sim = self.compute_structure_similarity(node1_indices, node2_indices)
        
        compatibility = weights[0] * feature_sim + weights[1] * structure_sim
        return compatibility
    
    def get_batch_node_ids(self, batch_indices):
        """将特征索引转换回节点ID"""
        # 创建反向映射
        idx2id = {v: k for k, v in self.id2idx.items()}
        
        node_ids = []
        for idx in batch_indices:
            if idx in idx2id:
                node_ids.append(idx2id[idx])
            else:
                # 如果找不到对应节点，使用第一个训练节点作为后备
                node_ids.append(self.train_nodes[0] if self.train_nodes else 0)
        
        return node_ids
    
    def get_all_train_nodes(self):
        """获取所有训练节点"""
        return self.train_nodes
    
    def get_all_val_nodes(self):
        """获取所有验证节点"""
        return self.val_nodes
    
    def get_all_test_nodes(self):
        """获取所有测试节点"""
        return self.test_nodes
    
    def get_node_label(self, node_id):
        """获取节点标签"""
        if node_id in self.label_map:
            return self.label_map[node_id]
        else:
            return None
    
    def get_augmentation_stats(self):
        """获取增强统计信息"""
        return {
            'augmented_edges_count': len(self.augmented_edges),
            'edge_drop_mask_size': len(self.edge_drop_mask),
            'train_nodes_count': len(self.train_nodes),
            'val_nodes_count': len(self.val_nodes),
            'test_nodes_count': len(self.test_nodes)
        }
    
    def print_augmentation_stats(self):
        """打印增强统计信息"""
        stats = self.get_augmentation_stats()
        print("图增强统计:")
        print(f"  增强边数量: {stats['augmented_edges_count']}")
        print(f"  边丢弃掩码大小: {stats['edge_drop_mask_size']}")
        print(f"  训练节点: {stats['train_nodes_count']}")
        print(f"  验证节点: {stats['val_nodes_count']}")
        print(f"  测试节点: {stats['test_nodes_count']}")