"""
图增强管理器 - PyTorch 版（NumPy 状态，与原有功能一致）
"""
import numpy as np

# 配置由 supervised_train 通过 set_flags 注入
_FLAGS = None

def set_flags(flags):
    global _FLAGS
    _FLAGS = flags

def _get_flag(name, default):
    if _FLAGS is None:
        return default
    return getattr(_FLAGS, name, default)

class GraphAugmentationManager:
    def __init__(self, num_nodes, max_degree, num_relations, features=None, adj_info_list=None):
        self.num_nodes = num_nodes
        self.max_degree = max_degree
        self.num_relations = num_relations
        self.features = np.asarray(features, dtype=np.float32) if features is not None else None
        self.adj_info_list = adj_info_list

        self.node_confidence = np.zeros(num_nodes, dtype=np.float32)
        self.anchor_normal = np.zeros(num_nodes, dtype=bool)
        self.anchor_anomaly = np.zeros(num_nodes, dtype=bool)
        self.suspected_nodes = np.zeros(num_nodes, dtype=bool)
        self.epoch_counter = 0
        self.theta_high = 0.8
        self.theta_suspected = 0.6
        self.perturb_probs = np.ones((num_nodes, num_relations), dtype=np.float32) / num_relations
        # 语义重要性；训练时由 SupervisedGraphconsis 的 softmax(importance_attn_logits) 覆盖（可学习）
        self.importance_attention = np.ones(num_relations, dtype=np.float32) / num_relations
        self.edge_drop_masks = [np.ones((num_nodes, max_degree), dtype=np.float32) * 0.1 for _ in range(num_relations)]
        self.augmented_adjs = [np.ones((num_nodes, max_degree), dtype=np.int64) * (num_nodes - 1) for _ in range(num_relations)]
        self._gradient_sensitivity_cache = np.zeros((num_nodes, num_relations), dtype=np.float32)
        # 训练期统计：用于区分“全标签” vs “半监督”
        # 仅在“全标签且 suspected 为空”时启用对抗混淆回退（不影响半监督逻辑）
        self._epoch_track = -1
        self._seen_any_labels = False
        self._seen_any_unlabeled = False

    def set_adj_info_list(self, adj_info_list):
        self.adj_info_list = adj_info_list

    def set_gradient_sensitivity_batch(self, batch_nodes, gradient_sensitivity_batch):
        batch_nodes = np.asarray(batch_nodes).flatten()
        if gradient_sensitivity_batch is not None and len(batch_nodes) == gradient_sensitivity_batch.shape[0]:
            self._gradient_sensitivity_cache[batch_nodes] = np.asarray(gradient_sensitivity_batch, dtype=np.float32)

    def _compute_importance_base_count_frequency(self, adj_list_numpy):
        """
        2.1.1: importance_base(P) = count(P) / sum_{P' in MP} count(P').
        此处每个关系 r 对应一条元路径视图；count(r) 为该视图下有效边（邻接槽位）总数。
        """
        counts = np.zeros(self.num_relations, dtype=np.float64)
        for r in range(self.num_relations):
            if r >= len(adj_list_numpy) or adj_list_numpy[r] is None:
                counts[r] = 0.0
                continue
            arr = np.asarray(adj_list_numpy[r])
            if arr.size == 0:
                continue
            n_row = min(int(arr.shape[0]), self.num_nodes)
            valid = arr[:n_row] < self.num_nodes
            counts[r] = float(np.sum(valid))
        total = float(counts.sum())
        if total > 1e-10:
            return (counts / total).astype(np.float32)
        return np.ones(self.num_relations, dtype=np.float32) / max(self.num_relations, 1)

    def _compute_importance_base_neighbor_type(self, adj_list_numpy, suspected_indices):
        """
        旧版：基于 suspected 节点在各关系下的邻居类型分布（normal/anomaly/suspected）打分，再平方放大并归一化。
        """
        importance_base = np.zeros(self.num_relations, dtype=np.float32)
        for r in range(self.num_relations):
            if r >= len(adj_list_numpy) or adj_list_numpy[r] is None:
                continue
            arr_r = np.asarray(adj_list_numpy[r])
            safe_idx = suspected_indices[suspected_indices < arr_r.shape[0]]
            if len(safe_idx) == 0:
                continue
            arr_sus = arr_r[safe_idx]
            valid = arr_sus < self.num_nodes
            neigh = np.clip(arr_sus, 0, self.num_nodes - 1).astype(np.int64)

            c_normal = (valid & self.anchor_normal[neigh]).sum(axis=1).astype(np.float32)
            c_anomaly = (valid & self.anchor_anomaly[neigh]).sum(axis=1).astype(np.float32)
            c_suspected = (valid & self.suspected_nodes[neigh]).sum(axis=1).astype(np.float32)

            denom = valid.sum(axis=1).astype(np.float32) + 1e-10
            p_normal = c_normal / denom
            p_anomaly = c_anomaly / denom
            p_suspected = c_suspected / denom

            score = 0.7 * np.abs(p_anomaly - p_normal) + 0.3 * p_suspected
            importance_base[r] = float(score.mean())

        importance_base = np.power(importance_base + 1e-12, 2.0).astype(np.float32)
        total = float(importance_base.sum())
        if total > 0:
            importance_base = importance_base / (total + 1e-10)
        else:
            importance_base = np.ones(self.num_relations, dtype=np.float32) / self.num_relations
        return importance_base

    def initialize_perturb_probs_from_adj(self, adj_list_numpy):
        if adj_list_numpy is None or len(adj_list_numpy) == 0:
            return
        if len(adj_list_numpy) != self.num_relations:
            print(f"警告：邻接矩阵数量 {len(adj_list_numpy)} 与关系数量 {self.num_relations} 不匹配")
            return
        for node_idx in range(self.num_nodes):
            degrees = []
            for r in range(self.num_relations):
                if node_idx < adj_list_numpy[r].shape[0]:
                    valid = np.sum(adj_list_numpy[r][node_idx] < self.num_nodes)
                    degrees.append(valid)
                else:
                    degrees.append(0)
            degrees = np.array(degrees, dtype=np.float32)
            if degrees.sum() > 0:
                anomaly_scores = 1.0 / (degrees + 1.0)
                self.perturb_probs[node_idx] = 0.7 * (anomaly_scores / anomaly_scores.sum()) + 0.3 / self.num_relations

    def _adjustment_factor(self, node_i_normal, node_i_anomaly, node_i_suspected,
                           neighbor_normal, neighbor_anomaly, neighbor_suspected):
        use_adv = _get_flag('adversarial_augmentation', True)
        str_adv = _get_flag('adversarial_strength', 0.5)
        adj_n = _get_flag('drop_adjust_normal', 0.1)
        adj_a = _get_flag('drop_adjust_anomaly', 1.5)
        adj_s = _get_flag('drop_adjust_suspected', 1.2)
        out = np.ones_like(neighbor_normal, dtype=np.float32)
        if use_adv:
            out += np.where(node_i_normal & neighbor_normal, adj_n - 1.0, 0.0)
            out += np.where(node_i_anomaly & neighbor_anomaly, adj_a - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_anomaly, (1.0 + str_adv * 0.5) - 1.0, 0.0)
            out += np.where(node_i_anomaly & neighbor_suspected, (1.0 + str_adv * 0.5) - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_suspected, (1.0 + str_adv * 0.2) - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_normal, (0.1 + str_adv * 0.2) - 1.0, 0.0)
            out += np.where(node_i_normal & neighbor_suspected, (0.1 + str_adv * 0.2) - 1.0, 0.0)
        else:
            out += np.where(node_i_normal & neighbor_normal, adj_n - 1.0, 0.0)
            out += np.where(node_i_anomaly & neighbor_anomaly, adj_a - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_anomaly, adj_a - 1.0, 0.0)
            out += np.where(node_i_anomaly & neighbor_suspected, adj_a - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_suspected, adj_s - 1.0, 0.0)
            out += np.where(node_i_suspected & neighbor_normal, adj_n - 1.0, 0.0)
            out += np.where(node_i_normal & neighbor_suspected, adj_n - 1.0, 0.0)
        return np.clip(out, 0.1, 2.0)

    def apply_edge_dropout(self, adj, batch_nodes, relation_idx, return_stats: bool = False):
        if relation_idx >= len(self.edge_drop_masks):
            dropped = np.array(adj, copy=True)
            if return_stats:
                return dropped, {'valid_slots': 0, 'dropped_valid_slots': 0, 'drop_ratio': 0.0}
            return dropped
        adj = np.asarray(adj)
        batch_nodes = np.asarray(batch_nodes).flatten()
        batch_size = len(batch_nodes)
        dropped = np.array(adj, copy=True)
        batch_adj = adj[batch_nodes]
        neighbor_flat = batch_adj.ravel()
        neighbor_flat = np.clip(neighbor_flat, 0, self.num_nodes - 1)
        valid_mask = (batch_adj < self.num_nodes).astype(np.float32)
        batch_normal = self.anchor_normal[batch_nodes]
        batch_anomaly = self.anchor_anomaly[batch_nodes]
        batch_suspected = self.suspected_nodes[batch_nodes]
        neighbor_normal = self.anchor_normal[neighbor_flat].reshape(batch_size, self.max_degree)
        neighbor_anomaly = self.anchor_anomaly[neighbor_flat].reshape(batch_size, self.max_degree)
        neighbor_suspected = self.suspected_nodes[neighbor_flat].reshape(batch_size, self.max_degree)
        node_i_normal = batch_normal[:, None]
        node_i_anomaly = batch_anomaly[:, None]
        node_i_suspected = batch_suspected[:, None]
        base_mask = self.edge_drop_masks[relation_idx][batch_nodes]
        perturb_r = self.perturb_probs[batch_nodes, relation_idx:relation_idx+1]
        # 消融：均匀随机删边（不按锚点类型 adjustment）
        if _get_flag('ablation_random_edge_dropout', False):
            uniform_p = float(_get_flag('random_dropout_uniform_rate', 0.15))
            uniform_p = float(np.clip(uniform_p, 0.0, 1.0))
            final_drop = np.full((batch_size, self.max_degree), uniform_p, dtype=np.float32) * valid_mask
        else:
            adjustment = self._adjustment_factor(
                node_i_normal, node_i_anomaly, node_i_suspected,
                neighbor_normal, neighbor_anomaly, neighbor_suspected
            )
            final_drop = np.clip(perturb_r * base_mask * adjustment * valid_mask, 0, 1)
        keep = np.random.random((batch_size, self.max_degree)) > final_drop
        invalid = np.ones_like(batch_adj, dtype=np.int64) * self.num_nodes
        dropped_batch = np.where(keep, batch_adj, invalid)
        dropped[batch_nodes] = dropped_batch
        if return_stats:
            valid_slots = int((valid_mask > 0).sum())
            dropped_valid_slots = int((~keep & (valid_mask > 0)).sum())
            drop_ratio = (dropped_valid_slots / valid_slots) if valid_slots > 0 else 0.0
            stats = {
                'valid_slots': valid_slots,
                'dropped_valid_slots': dropped_valid_slots,
                'drop_ratio': float(drop_ratio),
            }
            return dropped, stats
        return dropped

    def merge_augmented_edges(self, original_adj, batch_nodes, relation_idx):
        if relation_idx >= len(self.augmented_adjs):
            return np.array(original_adj, copy=True)
        original_adj = np.asarray(original_adj)
        batch_nodes = np.asarray(batch_nodes).flatten()
        merged = np.array(original_adj, copy=True)
        batch_orig = original_adj[batch_nodes]
        batch_aug = self.augmented_adjs[relation_idx][batch_nodes]
        valid_aug = batch_aug < self.num_nodes
        merged_batch = np.where(valid_aug, batch_aug, batch_orig)
        merged[batch_nodes] = merged_batch
        return merged

    def get_update_operations(
        self,
        predictions,
        batch_nodes,
        current_epoch,
        total_epochs,
        max_batch_size=2000,
        labels=None,
        label_mask=None,
    ):
        print("===== 进入 get_update_operations =====")
        if predictions is None or batch_nodes is None:
            return None
        pred = np.asarray(predictions)
        if pred.ndim == 2:
            confidence_scores = pred.max(axis=1)
            pred_classes = pred.argmax(axis=1)
        else:
            confidence_scores = pred
            pred_classes = (pred > 0.5).astype(np.int64)
        batch_nodes = np.asarray(batch_nodes).flatten()
        labels_np = None
        if labels is not None:
            labels_np = np.asarray(labels)
        label_mask_np = None
        if label_mask is not None:
            label_mask_np = np.asarray(label_mask).reshape(-1)
        if len(batch_nodes) > max_batch_size:
            print(f"警告：批次大小 {len(batch_nodes)} 超过限制 {max_batch_size}，将只处理前 {max_batch_size} 个节点")
            batch_nodes = batch_nodes[:max_batch_size]
            confidence_scores = confidence_scores[:max_batch_size]
            pred_classes = pred_classes[:max_batch_size]
            if labels_np is not None and labels_np.shape[0] >= max_batch_size:
                labels_np = labels_np[:max_batch_size]
            if label_mask_np is not None and label_mask_np.shape[0] >= max_batch_size:
                label_mask_np = label_mask_np[:max_batch_size]
        self.epoch_counter = current_epoch
        # 若进入新 epoch，重置“全标签判定”统计
        if current_epoch != self._epoch_track:
            self._epoch_track = current_epoch
            self._seen_any_labels = False
            self._seen_any_unlabeled = False
        progress = current_epoch / max(total_epochs, 1)
        new_theta_high = 0.8 + (0.95 - 0.8) * progress
        self.theta_high = new_theta_high
        self.node_confidence[batch_nodes] = confidence_scores

        # ===== 用标签直接设置锚点 =====
        if labels_np is not None:
            self._seen_any_labels = True
            # label_mask==0 视为存在未标注节点（半监督）
            if label_mask_np is not None and np.any(label_mask_np <= 0):
                self._seen_any_unlabeled = True
            # label_mask==1 表示该 batch 节点在监督设置下有真实标签
            if label_mask_np is None:
                labeled_mask_bool = np.ones(len(batch_nodes), dtype=bool)
            else:
                labeled_mask_bool = label_mask_np > 0

            if labels_np.ndim == 2:
                true_classes = labels_np.argmax(axis=1)
            else:
                true_classes = labels_np.astype(np.int64)

            anchor_normal_cond = labeled_mask_bool & (true_classes == 0)
            anchor_anomaly_cond = labeled_mask_bool & (true_classes == 1)

            # suspected：仅对未标注节点，用预测置信度来决定“疑似异常候选”
            unlabeled_mask = ~labeled_mask_bool
            suspected_cond = (
                unlabeled_mask
                & (confidence_scores > self.theta_suspected)
                & (confidence_scores <= new_theta_high)
                & (pred_classes == 1)
            )

            self.anchor_normal[batch_nodes] = anchor_normal_cond
            self.anchor_anomaly[batch_nodes] = anchor_anomaly_cond
            self.suspected_nodes[batch_nodes] = suspected_cond

            print(
                "\n===== Epoch",
                current_epoch,
                "Batch Update (labels anchors) =====",
                "Batch Size:",
                len(batch_nodes),
                "Labeled Normal Anchors:",
                int(anchor_normal_cond.sum()),
                "Labeled Anomaly Anchors:",
                int(anchor_anomaly_cond.sum()),
                "Batch Suspected Nodes (unlabeled):",
                int(suspected_cond.sum()),
                "Current theta_high:",
                new_theta_high,
            )
        else:
            # 兜底：没有 labels 时保持原逻辑
            normal_cond = (confidence_scores > new_theta_high) & (pred_classes == 0)
            anomaly_cond = (confidence_scores > new_theta_high) & (pred_classes == 1)
            suspected_cond = (
                (confidence_scores > self.theta_suspected)
                & (confidence_scores <= new_theta_high)
                & (pred_classes == 1)
            )
            self.anchor_normal[batch_nodes] = normal_cond
            self.anchor_anomaly[batch_nodes] = anomaly_cond
            self.suspected_nodes[batch_nodes] = suspected_cond
            print(
                "\n===== Epoch",
                current_epoch,
                "Batch Update (pred anchors) =====",
                "Batch Size:",
                len(batch_nodes),
                "Batch Normal Anchors:",
                int(normal_cond.sum()),
                "Batch Anomaly Anchors:",
                int(anomaly_cond.sum()),
                "Batch Suspected Nodes:",
                int(suspected_cond.sum()),
                "Current theta_high:",
                new_theta_high,
            )
        return None

    def get_augmentation_update_ops(self, adj_list_numpy):
        """PyTorch 版：直接传入邻接 numpy 列表，更新掩码、增强邻接与扰动概率，并打印（与 TF 行为一致）。"""
        if adj_list_numpy is None:
            adj_list_numpy = []
            if self.adj_info_list is not None:
                for a in self.adj_info_list:
                    adj_list_numpy.append(np.asarray(a) if not hasattr(a, 'numpy') else a)
        if not adj_list_numpy:
            return None
        print(f"\n===== 增强策略更新 =====")
        print(f"全局正常锚点总数：{int(self.anchor_normal.sum())}")
        print(f"全局异常锚点总数：{int(self.anchor_anomaly.sum())}")
        print(f"全局疑似节点总数：{int(self.suspected_nodes.sum())}")
        print(f"=======================")
        normal_indices = np.where(self.anchor_normal)[0]
        anomaly_indices = np.where(self.anchor_anomaly)[0]
        suspected_indices_raw = np.where(self.suspected_nodes)[0]
        suspected_indices = suspected_indices_raw
        # 全标签场景：unlabeled_mask 全 False，suspected_indices 会是空；
        # 为继续增边与 perturb_probs 更新，把“对抗源”回退为异常锚点。
        full_supervised_epoch = bool(self._seen_any_labels) and (not bool(self._seen_any_unlabeled))
        if len(suspected_indices_raw) == 0 and full_supervised_epoch:
            suspected_indices = anomaly_indices
            if len(suspected_indices) > 0:
                print(f"  [全标签回退] suspected=0，改用异常锚点作为对抗源节点: S={len(suspected_indices)}")
        if len(suspected_indices) > 0:
            probs = self.perturb_probs[suspected_indices]  # [S, R]
            print(f"perturb_probs(source) 摘要: S={len(suspected_indices)}")
            for r in range(self.num_relations):
                pr = probs[:, r]
                q = np.percentile(pr, [0, 25, 50, 75, 100])
                print(
                    f"  rel {r}: mean={float(pr.mean()):.4f}, std={float(pr.std()):.4f}, "
                    f"min/p25/med/p75/max={q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f}/{q[3]:.4f}/{q[4]:.4f}"
                )
        use_adv = _get_flag('adversarial_augmentation', True)
        str_adv = _get_flag('adversarial_strength', 0.5)
        theta_sim = _get_flag('theta_sim', 0.5)
        theta_compat = _get_flag('theta_compat', 0.6)
        theta_weight = _get_flag('theta_weight', 0.3)
        omega1 = _get_flag('omega_feature', 0.6)
        omega2 = _get_flag('omega_structure', 0.4)
        features_np = self.features

        for rel_idx in range(self.num_relations):
            current_mask = self.edge_drop_masks[rel_idx].copy()
            # base dropout 强度的“疑似专属”调整仍只作用于 suspected_nodes（半监督不改变，全标签时 suspected 为空则自然不做这类调整）
            for idx in suspected_indices_raw:
                if idx < current_mask.shape[0]:
                    current_mask[idx] = 0.7 if np.any(self.anchor_anomaly) else 0.3
            self.edge_drop_masks[rel_idx] = current_mask

            new_adj = self.augmented_adjs[rel_idx].copy()
            relation_adj = adj_list_numpy[rel_idx] if rel_idx < len(adj_list_numpy) else None
            relation_adj = np.asarray(relation_adj) if relation_adj is not None else None
            added_edges = 0
            enable_edge_addition = _get_flag('enable_edge_addition', True)
            debug_stats = {
                'total_processed': 0,
                'passed_prob': 0,
                'skipped_prob': 0,
                'skipped_no_target': 0,
                'skipped_no_candidate': 0,
                'skipped_low_compat': 0,
                'skipped_low_weight': 0,
                'skipped_no_slot': 0,
                'success': 0,
                # 目标类型统计（仅在 target_indices 非空时计入）
                'target_normal': 0,
                'target_anomaly': 0,
                # 候选规模与兼容度分布（用于定位“卡在哪个阈值”）
                'candidate_sizes': [],
                'max_compat_fail_list': [],
                'min_compat_fail_list': [],
                'best_compat_success_list': [],
                'min_compat_success_list': [],
            }
            # 增边逻辑完整保留在下方分支内；关闭时仅用 num_nodes 占位，merge 时不覆盖原邻接（仅删边生效）
            # 保持原半监督逻辑：正常目标必须存在；但在全标签回退模式下允许正常集合为空。
            if enable_edge_addition and len(suspected_indices) > 0 and (len(normal_indices) > 0 or full_supervised_epoch):
                perturb_probs_np = self.perturb_probs
                num_to_augment = min(100, len(suspected_indices))
                selected_suspected = np.random.choice(suspected_indices, num_to_augment, replace=False)
                ablation_random_add = _get_flag('ablation_random_edge_addition', False)
                if ablation_random_add:
                    # 消融：目标端点在原“正常/异常池”与扰动抽样流程下，改为均匀随机（不再按特征/结构兼容度）
                    for sus_idx in selected_suspected:
                        debug_stats['total_processed'] += 1
                        if sus_idx >= new_adj.shape[0]:
                            continue
                        prob_select_r = perturb_probs_np[sus_idx, rel_idx]
                        if np.random.random() > prob_select_r:
                            debug_stats['skipped_prob'] += 1
                            continue
                        debug_stats['passed_prob'] += 1
                        if use_adv:
                            connect_normal_prob = 1.0 - str_adv * 0.3
                            if len(normal_indices) == 0:
                                connect_normal_prob = 0.0
                            if np.random.random() < connect_normal_prob:
                                target_indices = normal_indices
                                target_type = 'normal'
                            else:
                                target_indices = anomaly_indices
                                target_type = 'anomaly'
                        else:
                            target_indices = normal_indices
                            target_type = 'normal'
                        if len(target_indices) == 0:
                            debug_stats['skipped_no_target'] += 1
                            continue
                        if target_type == 'normal':
                            debug_stats['target_normal'] += 1
                        else:
                            debug_stats['target_anomaly'] += 1
                        existing = set()
                        if relation_adj is not None and sus_idx < relation_adj.shape[0]:
                            existing = {
                                int(n) for n in relation_adj[sus_idx].ravel().tolist()
                                if n < self.num_nodes
                            }
                        candidates_list = [
                            int(t) for t in target_indices
                            if int(t) < self.num_nodes and int(t) not in existing and int(t) != int(sus_idx)
                        ]
                        if len(candidates_list) == 0:
                            debug_stats['skipped_no_candidate'] += 1
                            continue
                        debug_stats['candidate_sizes'].append(len(candidates_list))
                        best_cand_idx = int(np.random.choice(np.array(candidates_list, dtype=np.int64)))
                        empty_slots = np.where(new_adj[sus_idx] >= self.num_nodes - 1)[0]
                        if len(empty_slots) > 0:
                            new_adj[sus_idx, empty_slots[0]] = best_cand_idx
                            added_edges += 1
                            debug_stats['success'] += 1
                        else:
                            debug_stats['skipped_no_slot'] += 1
                else:
                    for sus_idx in selected_suspected:
                        debug_stats['total_processed'] += 1
                        if sus_idx >= new_adj.shape[0]:
                            continue
                        prob_select_r = perturb_probs_np[sus_idx, rel_idx]
                        if np.random.random() > prob_select_r:
                            debug_stats['skipped_prob'] += 1
                            continue
                        debug_stats['passed_prob'] += 1
                        if use_adv:
                            connect_normal_prob = 1.0 - str_adv * 0.3
                            # 若正常目标为空，则对抗随机选择中强制走异常目标，避免 skipped_no_target。
                            if len(normal_indices) == 0:
                                connect_normal_prob = 0.0
                            if np.random.random() < connect_normal_prob:
                                target_indices = normal_indices
                                target_type = 'normal'
                            else:
                                target_indices = anomaly_indices
                                target_type = 'anomaly'
                        else:
                            target_indices = normal_indices
                            target_type = 'normal'
                        if len(target_indices) == 0:
                            debug_stats['skipped_no_target'] += 1
                            continue
                        if target_type == 'normal':
                            debug_stats['target_normal'] += 1
                        else:
                            debug_stats['target_anomaly'] += 1
                        # 兼容度阈值在对抗模式下适当放宽：
                        # - anomaly：沿用原逻辑 0.7*theta_compat（更容易通过，符合“更像脆弱目标”的直觉）
                        # - normal：你当前日志失败 max/best_compat 大多 <0.55，而 theta_compat=0.6 太硬
                        #          这里改为 0.8*theta_compat（0.48），以提升通过率
                        if use_adv:
                            compat_threshold = theta_compat * (0.7 if target_type == 'anomaly' else 0.8)
                        else:
                            compat_threshold = theta_compat
                        if features_np is not None:
                            sus_feat = features_np[sus_idx:sus_idx+1]
                            sus_feat_norm = sus_feat / (np.linalg.norm(sus_feat, axis=1, keepdims=True) + 1e-8)
                            target_feats = features_np[target_indices]
                            target_feats_norm = target_feats / (np.linalg.norm(target_feats, axis=1, keepdims=True) + 1e-8)
                            feature_sims = np.dot(sus_feat_norm, target_feats_norm.T)[0]
                            candidate_mask = feature_sims > theta_sim
                            candidate_indices = target_indices[candidate_mask]
                        else:
                            candidate_indices = target_indices
                        if len(candidate_indices) == 0:
                            debug_stats['skipped_no_candidate'] += 1
                            continue
                        debug_stats['candidate_sizes'].append(int(len(candidate_indices)))
                        compatibilities = []
                        for cand_idx in candidate_indices:
                            if features_np is not None:
                                cand_feat = features_np[cand_idx:cand_idx+1]
                                sim_feature = np.dot(sus_feat_norm, (cand_feat / (np.linalg.norm(cand_feat, axis=1, keepdims=True) + 1e-8)).T)[0, 0]
                            else:
                                sim_feature = 0.5
                            if relation_adj is not None:
                                sus_neighbors = set(relation_adj[sus_idx].ravel())
                                sus_neighbors = {n for n in sus_neighbors if n < self.num_nodes}
                                cand_neighbors = set(relation_adj[cand_idx].ravel())
                                cand_neighbors = {n for n in cand_neighbors if n < self.num_nodes}
                                inter = len(sus_neighbors & cand_neighbors)
                                union = len(sus_neighbors | cand_neighbors)
                                sim_structure = inter / union if union > 0 else 0.0
                            else:
                                sim_structure = 0.3
                            compatibilities.append(omega1 * sim_feature + omega2 * sim_structure)
                        compatibilities = np.array(compatibilities)
                        if use_adv and target_type == 'anomaly':
                            # 失败原因定位：记录 max_compat 便于看是否接近阈值
                            max_compat = float(np.max(compatibilities)) if len(compatibilities) > 0 else float('-inf')
                            valid_mask = compatibilities > compat_threshold
                            if np.any(valid_mask):
                                valid_indices = candidate_indices[valid_mask]
                                valid_compat = compatibilities[valid_mask]
                                best_idx = np.argmin(valid_compat)
                                best_cand_idx = valid_indices[best_idx]
                                best_compatibility = valid_compat[best_idx]
                            else:
                                debug_stats['skipped_low_compat'] += 1
                                # min_compat = max(theta_weight, theta_compat*0.7)
                                debug_stats['max_compat_fail_list'].append(max_compat)
                                debug_stats['min_compat_fail_list'].append(float(max(theta_weight, compat_threshold)))
                                continue
                        else:
                            max_compat = np.max(compatibilities)
                            if max_compat > compat_threshold:
                                best_idx = np.argmax(compatibilities)
                                best_cand_idx = candidate_indices[best_idx]
                                best_compatibility = compatibilities[best_idx]
                            else:
                                debug_stats['skipped_low_compat'] += 1
                                # min_compat = max(theta_weight, theta_compat)
                                debug_stats['max_compat_fail_list'].append(float(max_compat))
                                debug_stats['min_compat_fail_list'].append(float(max(theta_weight, compat_threshold)))
                                continue
                        # NOTE:
                        # 旧逻辑用 weight_new=best_compatibility*prob_select_r 与 theta_weight 比较，
                        # 会把通过率隐含依赖在 prob_select_r 上（如 prob≈0.333 时等价于 best_compatibility>0.9）。
                        # 这里把 theta_weight 解释为“最小兼容度阈值”，避免隐式要求过高。
                        min_compat = max(theta_weight, compat_threshold)
                        if best_compatibility > min_compat:
                            empty_slots = np.where(new_adj[sus_idx] >= self.num_nodes - 1)[0]
                            if len(empty_slots) > 0 and best_cand_idx < self.num_nodes:
                                new_adj[sus_idx, empty_slots[0]] = best_cand_idx
                                added_edges += 1
                                debug_stats['success'] += 1
                                debug_stats['best_compat_success_list'].append(float(best_compatibility))
                                debug_stats['min_compat_success_list'].append(float(min_compat))
                            else:
                                debug_stats['skipped_no_slot'] += 1
                        else:
                            debug_stats['skipped_low_weight'] += 1
                            debug_stats['max_compat_fail_list'].append(float(best_compatibility))
                            debug_stats['min_compat_fail_list'].append(float(min_compat))
            elif not enable_edge_addition:
                new_adj.fill(int(self.num_nodes))
            self.augmented_adjs[rel_idx] = new_adj
            mode_str = "对抗性" if use_adv else "引导性"
            add_note = "" if enable_edge_addition else "（增边已关闭，仅删边）"
            if enable_edge_addition and _get_flag('ablation_random_edge_addition', False):
                add_note += "（消融：随机增边）"
            print(f"关系 {rel_idx} ({mode_str}模式): 为 {added_edges} 个疑似节点添加了边{add_note}")
            print(f"  调试信息: 处理了 {debug_stats['total_processed']} 个疑似节点")
            if debug_stats['passed_prob'] > 0:
                avg_candidate_size = float(np.mean(debug_stats['candidate_sizes'])) if len(debug_stats['candidate_sizes']) > 0 else 0.0
            else:
                avg_candidate_size = 0.0
            def _fmt_quantiles(arr):
                if arr is None or len(arr) == 0:
                    return "n/a"
                arr_np = np.array(arr, dtype=np.float32)
                q = np.percentile(arr_np, [0, 25, 50, 75, 100])
                return f"min={q[0]:.3f},p25={q[1]:.3f},med={q[2]:.3f},p75={q[3]:.3f},max={q[4]:.3f}"
            print(f"    - 通过扰动概率(继续处理): {debug_stats['passed_prob']}")
            print(f"    - 目标类型: normal={debug_stats['target_normal']}, anomaly={debug_stats['target_anomaly']}")
            print(f"    - 平均候选规模(经theta_sim过滤后): {avg_candidate_size:.2f}")
            print(f"    - 因扰动概率跳过: {debug_stats['skipped_prob']}")
            print(f"    - 因无目标节点跳过: {debug_stats['skipped_no_target']}")
            print(f"    - 因无候选节点跳过: {debug_stats['skipped_no_candidate']}")
            print(f"    - 因兼容性不足跳过: {debug_stats['skipped_low_compat']}")
            print(f"    - 因权重不足跳过: {debug_stats['skipped_low_weight']}")
            print(f"    - 因无空位跳过: {debug_stats['skipped_no_slot']}")
            print(f"    - 成功添加边: {debug_stats['success']}")
            print(f"    - 失败时 max/best_compat 分布({_fmt_quantiles(debug_stats['max_compat_fail_list'])})")
            print(f"    - 成功时 best_compat 分布({_fmt_quantiles(debug_stats['best_compat_success_list'])})")
            print(f"  当前阈值: theta_sim={theta_sim}, theta_compat={theta_compat}, theta_weight={theta_weight}")
            if len(suspected_indices) > 0:
                print(f"  平均扰动概率: {np.mean(self.perturb_probs[suspected_indices, rel_idx]):.4f}")

        # ===== 扰动概率更新（优先让 rel 之间拉开）=====
        # 关键改动：
        # 1) 将“结构熵”从 log(deg) 改为：基于邻居类型分布(normal/anomaly/suspected)的真正熵；
        # 2) importance_base：由 FLAGS importance_base_mode 切换——count_frequency（2.1.1 实例频率）或 neighbor_type（旧版 suspected 分布打分）；
        # 3) softmax 的归一化维度改为：对每个节点在 rel 维度上 softmax，而不是先对节点/关系各自归一化再二次归一化。
        if len(suspected_indices) == 0:
            print("  （跳过）无对抗源节点（suspected/异常回退都为空），扰动概率不更新")
            return None

        beta = _get_flag('vulnerability_beta', 1.0 / 3.0)
        gamma = _get_flag('vulnerability_gamma', 1.0 / 3.0)
        delta = _get_flag('vulnerability_delta', 1.0 / 3.0)
        tau = _get_flag('perturb_temperature', 1.0)
        alpha = _get_flag('importance_alpha', 0.5)
        importance_base_mode = _get_flag('importance_base_mode', 'count_frequency')

        # ===== 仅全标签场景增强：让 rel 之间 perturb_probs 差距更明显 =====
        # full_supervised_epoch：本 epoch 内没有未标注节点（label_mask 全为 1）。
        # suspected_indices_raw 为空：说明原本 suspected 为空（全标签退化），
        # 这时用更“尖锐”的 softmax 与更偏向熵的脆弱度组合，避免三关系几乎均匀。
        full_label_mode = bool(full_supervised_epoch) and (len(suspected_indices_raw) == 0)
        if full_label_mode:
            # 稳健版全标签增强：避免过强扰动导致验证性能下降
            beta = 0.15
            gamma = 0.65
            delta = 0.20
            tau = 2.5
            alpha = 0.70
            importance_base_mode = 'neighbor_type'
            print(
                "  [全标签增强-稳健] perturb_probs 参数已调整："
                f"beta={beta}, gamma={gamma}, delta={delta}, tau={tau}, alpha={alpha}, "
                f"importance_base_mode={importance_base_mode}"
            )
        if isinstance(importance_base_mode, str):
            importance_base_mode = importance_base_mode.strip().lower()
        if importance_base_mode in ('neighbor_type', 'neighbor', 'legacy', 'suspected_neighbor'):
            # 旧版：面向 suspected 的邻居类型分布打分
            importance_base = self._compute_importance_base_neighbor_type(adj_list_numpy, suspected_indices)
        else:
            # 默认：2.1.1 count(P) / sum count(P')
            if importance_base_mode not in ('count_frequency', 'count', 'frequency', '2.1.1'):
                print(f"  警告：未知 importance_base_mode={importance_base_mode!r}，已回退为 count_frequency")
            importance_base = self._compute_importance_base_count_frequency(adj_list_numpy)

        # importance_attention：若启用 learn_importance_attention，由模型 forward 同步；否则保持初始化均匀分布
        imp_att = np.maximum(self.importance_attention, 1e-10)
        imp_att = imp_att / imp_att.sum()
        importance = alpha * importance_base + (1 - alpha) * imp_att
        importance = importance / (importance.sum() + 1e-10)

        # 2) 梯度敏感度归一化（gs_norm）
        gs = self._gradient_sensitivity_cache
        g_max, g_min = gs.max(), gs.min()
        gs_norm = (gs - g_min) / (g_max - g_min + 1e-10) if g_max > g_min else np.zeros_like(gs, dtype=np.float32)
        gs_norm_sus = gs_norm[suspected_indices]  # [S, R]

        # 3) 计算结构熵（真正的邻居类型熵）
        # 输出：entropy_norm_sus: [S, R]
        S = len(suspected_indices)
        entropy_norm_sus = np.zeros((S, self.num_relations), dtype=np.float32)
        for r in range(self.num_relations):
            if r < len(adj_list_numpy) and adj_list_numpy[r] is not None:
                arr_r = np.asarray(adj_list_numpy[r])
                safe_idx = suspected_indices[suspected_indices < arr_r.shape[0]]
                # 如果少量越界，直接填常数即可
                if len(safe_idx) != S:
                    entropy_norm_sus[:, r] = 0.5
                    continue
                arr_sus = arr_r[suspected_indices]  # [S, max_degree]
                valid = (arr_sus < self.num_nodes)
                neigh = np.clip(arr_sus, 0, self.num_nodes - 1).astype(np.int64)

                c_normal = (valid & self.anchor_normal[neigh]).sum(axis=1).astype(np.float32)
                c_anomaly = (valid & self.anchor_anomaly[neigh]).sum(axis=1).astype(np.float32)
                c_suspected = (valid & self.suspected_nodes[neigh]).sum(axis=1).astype(np.float32)

                denom = valid.sum(axis=1).astype(np.float32) + 1e-10
                p_normal = c_normal / denom
                p_anomaly = c_anomaly / denom
                p_suspected = c_suspected / denom

                p = np.stack([p_normal, p_anomaly, p_suspected], axis=1)  # [S,3]
                entropy_r = -(p * np.log(p + 1e-10)).sum(axis=1)  # [S]

                e_max, e_min = float(entropy_r.max()), float(entropy_r.min())
                if e_max > e_min:
                    entropy_norm_sus[:, r] = (entropy_r - e_min) / (e_max - e_min + 1e-10)
                else:
                    entropy_norm_sus[:, r] = 0.5
            else:
                entropy_norm_sus[:, r] = 0.5

        # 4) 用脆弱性 vuln 计算 suspected 节点的 rel 分布（rel 维度 softmax）
        vuln_sus = beta * importance.reshape(1, -1) + gamma * entropy_norm_sus + delta * gs_norm_sus  # [S,R]
        vuln_sus = tau * vuln_sus

        # softmax over rel for each node
        exp_v = np.exp(vuln_sus - vuln_sus.max(axis=1, keepdims=True))
        probs_sus = exp_v / (exp_v.sum(axis=1, keepdims=True) + 1e-10)
        self.perturb_probs[suspected_indices] = probs_sus.astype(np.float32)

        # 打印更新前/后差异（让你确认 rel 分布是否被拉开）
        pp_sus_after = self.perturb_probs[suspected_indices]
        print(
            f"  perturb_probs vuln debug: importance_base_mode={importance_base_mode!r}, "
            f"importance_base={importance_base.tolist()}, "
            f"importance={importance.tolist()}, "
            f"gs_norm_sus mean per rel={gs_norm_sus.mean(axis=0).tolist()}"
        )
        for r in range(self.num_relations):
            ent_r = entropy_norm_sus[:, r]
            print(
                f"    - rel {r} entropy_norm_sus: mean={float(ent_r.mean()):.6f}, std={float(ent_r.std()):.6f}"
            )
        print("  扰动概率已按元路径重要性+节点脆弱性(结构熵+梯度敏感度)更新")
        print(f"  perturb_probs(suspected) after vuln mean per rel={pp_sus_after.mean(axis=0).tolist()}")
        for r in range(self.num_relations):
            pr = pp_sus_after[:, r]
            q = np.percentile(pr, [0, 25, 50, 75, 100])
            print(
                f"    - rel {r}: mean={float(pr.mean()):.4f}, std={float(pr.std()):.4f}, "
                f"min/p25/med/p75/max={q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f}/{q[3]:.4f}/{q[4]:.4f}"
            )
        return None

    def get_augmentation_update_ops_run(self, adj_list_numpy):
        """与 get_augmentation_update_ops 相同；供 PyTorch 训练脚本在 epoch 末更新增边与扰动概率。"""
        return self.get_augmentation_update_ops(adj_list_numpy)
