"""
分析YelpChi数据集，验证关系间对比学习的假设
"""
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.preprocessing import normalize
import os

def analyze_yelpchi_dataset():
    """分析YelpChi数据集，验证正常节点和异常节点在不同关系上的相似度"""
    
    # 加载数据集
    dataset_path = '../../dataset/YelpChi.mat'
    if not os.path.exists(dataset_path):
        print(f"数据集文件不存在: {dataset_path}")
        return
    
    print("正在加载数据集...")
    data = sio.loadmat(dataset_path)
    
    # 获取标签和特征，转换为numpy array
    truelabels = np.asarray(data['label']).flatten()
    features = data['features'].astype(float)
    if sp.issparse(features):
        features = np.asarray(features.todense())
    else:
        features = np.asarray(features)
    
    # 获取三种关系
    relations = ['net_rur', 'net_rtr', 'net_rsr']
    adj_matrices = {}
    for rel in relations:
        if rel in data:
            adj = data[rel]
            # 如果是matrix类型，转换为array
            if isinstance(adj, np.matrix):
                adj = np.asarray(adj)
            adj_matrices[rel] = adj
            print(f"\n关系 {rel}:")
            print(f"  形状: {adj_matrices[rel].shape}")
            print(f"  非零元素: {adj_matrices[rel].nnz if sp.issparse(adj_matrices[rel]) else np.count_nonzero(adj_matrices[rel])}")
        else:
            print(f"警告: 关系 {rel} 不存在于数据集中")
    
    # 统计标签分布
    normal_nodes = np.where(truelabels == 0)[0]
    anomaly_nodes = np.where(truelabels == 1)[0]
    
    print(f"\n=== 数据集统计 ===")
    print(f"总节点数: {len(truelabels)}")
    print(f"正常节点数 (label=0): {len(normal_nodes)} ({len(normal_nodes)/len(truelabels)*100:.2f}%)")
    print(f"异常节点数 (label=1): {len(anomaly_nodes)} ({len(anomaly_nodes)/len(truelabels)*100:.2f}%)")
    print(f"特征维度: {features.shape[1]}")
    
    # 分析节点在不同关系上的度分布
    print(f"\n=== 节点度分布分析 ===")
    for rel_name, adj in adj_matrices.items():
        if sp.issparse(adj):
            degrees = np.asarray(adj.sum(axis=1)).flatten()
        else:
            degrees = np.asarray(adj.sum(axis=1)).flatten()
        
        normal_degrees = degrees[normal_nodes]
        anomaly_degrees = degrees[anomaly_nodes]
        
        print(f"\n关系 {rel_name}:")
        print(f"  正常节点平均度: {normal_degrees.mean():.2f} (中位数: {np.median(normal_degrees):.2f})")
        print(f"  异常节点平均度: {anomaly_degrees.mean():.2f} (中位数: {np.median(anomaly_degrees):.2f})")
    
    # 计算节点在不同关系上的表示相似度
    print(f"\n=== 关系间相似度分析 ===")
    
    # 方法1: 基于邻接矩阵的Jaccard相似度
    def compute_relation_similarity(adj1, adj2, node_indices):
        """计算节点在不同关系上的Jaccard相似度"""
        similarities = []
        for node_idx in node_indices:
            if sp.issparse(adj1):
                neighbors1 = set(adj1[node_idx].indices)
                neighbors2 = set(adj2[node_idx].indices)
            else:
                neighbors1 = set(np.where(adj1[node_idx] > 0)[0])
                neighbors2 = set(np.where(adj2[node_idx] > 0)[0])
            
            if len(neighbors1) == 0 and len(neighbors2) == 0:
                similarity = 1.0  # 都是孤立节点
            elif len(neighbors1) == 0 or len(neighbors2) == 0:
                similarity = 0.0  # 一个是孤立节点
            else:
                intersection = len(neighbors1 & neighbors2)
                union = len(neighbors1 | neighbors2)
                similarity = intersection / union if union > 0 else 0.0
            similarities.append(similarity)
        return np.asarray(similarities)
    
    # 方法2: 基于特征和邻接矩阵的嵌入相似度（简化版）
    def compute_embedding_similarity(adj, features, node_indices, normalize_features=True):
        """计算节点在某个关系上的嵌入表示"""
        if normalize_features:
            feat_norm = normalize(features, axis=1, norm='l2')
        else:
            feat_norm = features
        
        embeddings = []
        for node_idx in node_indices:
            if sp.issparse(adj):
                neighbors = adj[node_idx].indices
            else:
                neighbors = np.where(adj[node_idx] > 0)[0]
            
            if len(neighbors) > 0:
                # 聚合邻居特征
                neighbor_feats = feat_norm[neighbors]
                node_embedding = np.asarray(np.mean(neighbor_feats, axis=0)).flatten()
            else:
                # 孤立节点，使用自身特征
                node_embedding = np.asarray(feat_norm[node_idx]).flatten()
            
            embeddings.append(node_embedding)
        return np.asarray(embeddings)
    
    # 计算三种关系的嵌入表示
    relation_embeddings = {}
    sample_size = min(1000, len(truelabels))  # 采样分析，避免内存过大
    sample_normal = np.random.choice(normal_nodes, min(sample_size, len(normal_nodes)), replace=False)
    sample_anomaly = np.random.choice(anomaly_nodes, min(sample_size, len(anomaly_nodes)), replace=False)
    
    print(f"\n采样分析: 正常节点 {len(sample_normal)} 个, 异常节点 {len(sample_anomaly)} 个")
    
    for rel_name, adj in adj_matrices.items():
        relation_embeddings[rel_name] = {
            'normal': compute_embedding_similarity(adj, features, sample_normal),
            'anomaly': compute_embedding_similarity(adj, features, sample_anomaly)
        }
    
    # 计算关系间的余弦相似度
    relation_names = list(adj_matrices.keys())
    if len(relation_names) >= 2:
        print(f"\n=== 关系间嵌入相似度统计 ===")
        
        from sklearn.metrics.pairwise import cosine_similarity
        
        for i, rel1 in enumerate(relation_names):
            for j, rel2 in enumerate(relation_names):
                if i < j:  # 只计算上三角
                    # 正常节点
                    emb1_normal = np.asarray(relation_embeddings[rel1]['normal'])
                    emb2_normal = np.asarray(relation_embeddings[rel2]['normal'])
                    sim_normal = cosine_similarity(emb1_normal, emb2_normal)
                    # 取对角线（同一节点在不同关系上的相似度）
                    sim_normal_diag = np.asarray(np.diag(sim_normal))
                    
                    # 异常节点
                    emb1_anomaly = np.asarray(relation_embeddings[rel1]['anomaly'])
                    emb2_anomaly = np.asarray(relation_embeddings[rel2]['anomaly'])
                    sim_anomaly = cosine_similarity(emb1_anomaly, emb2_anomaly)
                    sim_anomaly_diag = np.asarray(np.diag(sim_anomaly))
                    
                    print(f"\n{rel1} vs {rel2}:")
                    print(f"  正常节点平均相似度: {sim_normal_diag.mean():.4f} (std: {sim_normal_diag.std():.4f})")
                    print(f"  异常节点平均相似度: {sim_anomaly_diag.mean():.4f} (std: {sim_anomaly_diag.std():.4f})")
                    print(f"  差异 (异常-正常): {sim_anomaly_diag.mean() - sim_normal_diag.mean():.4f}")
        
        # 计算Jaccard相似度
        print(f"\n=== 关系间Jaccard相似度统计 ===")
        for i, rel1 in enumerate(relation_names):
            for j, rel2 in enumerate(relation_names):
                if i < j:
                    adj1 = adj_matrices[rel1]
                    adj2 = adj_matrices[rel2]
                    
                    jaccard_normal = compute_relation_similarity(adj1, adj2, sample_normal)
                    jaccard_anomaly = compute_relation_similarity(adj1, adj2, sample_anomaly)
                    
                    print(f"\n{rel1} vs {rel2} (Jaccard):")
                    print(f"  正常节点平均相似度: {jaccard_normal.mean():.4f} (std: {jaccard_normal.std():.4f})")
                    print(f"  异常节点平均相似度: {jaccard_anomaly.mean():.4f} (std: {jaccard_anomaly.std():.4f})")
                    print(f"  差异 (异常-正常): {jaccard_anomaly.mean() - jaccard_normal.mean():.4f}")
    
    print(f"\n=== 分析完成 ===")
    print("\n结论:")
    print("如果异常节点在不同关系间的相似度显著高于正常节点，")
    print("则说明代码中鼓励异常节点跨关系相似度高的设计是合理的。")

if __name__ == '__main__':
    analyze_yelpchi_dataset()

