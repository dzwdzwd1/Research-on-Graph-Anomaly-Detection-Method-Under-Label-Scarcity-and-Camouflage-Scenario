'''
PyTorch 版 Supervised GraphConsis（功能与 TF 版一致）
'''
import torch
import torch.nn as nn
import numpy as np
from models import SAGEInfo
from aggregators import MeanAggregator, MaxPoolingAggregator, MeanPoolingAggregator, SeqAggregator, GCNAggregator
from augmentation import GraphAugmentationManager

# 由 supervised_train 设置
FLAGS = None

def _sample_numpy(inputs, layer_infos, adj_use, features_np, batch_size):
    samples = [np.asarray(inputs).flatten()]
    support_size = 1
    support_sizes = [support_size]
    for k in range(len(layer_infos)):
        t = len(layer_infos) - k - 1
        num_samples = layer_infos[t].num_samples
        support_size *= num_samples
        batch_sample_size = support_sizes[k] * batch_size
        sampler = layer_infos[t].neigh_sampler
        ids = samples[k]
        orig_adj = getattr(sampler, 'adj_info', None)
        sampler.adj_info = adj_use
        try:
            out = sampler((ids, num_samples, features_np, batch_sample_size))
        finally:
            sampler.adj_info = orig_adj
        if isinstance(out, np.ndarray) and out.ndim == 2:
            out = out.flatten()
        samples.append(np.asarray(out).flatten())
        support_sizes.append(support_size)
    return samples, support_sizes


class SupervisedGraphconsis(nn.Module):
    def __init__(self, num_classes, placeholders, features, adj, degrees, layer_infos, concat=True,
                 aggregator_type="mean", model_size="small", sigmoid_loss=False, identity_dim=0, num_re=3,
                 **kwargs):
        super().__init__()
        self.placeholders = placeholders
        self.num_classes = num_classes
        self.concat = concat
        self.model_size = model_size
        self.sigmoid_loss = sigmoid_loss
        self.num_relations = num_re
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        learning_rate = kwargs.get('learning_rate', 0.01)
        max_degree = kwargs.get('max_degree', 128)
        enable_augmentation = kwargs.get('enable_augmentation', True)
        if enable_augmentation is None:
            enable_augmentation = getattr(FLAGS, 'enable_augmentation', True) if FLAGS else True

        features_np = np.asarray(features, dtype=np.float32) if features is not None else None
        if identity_dim > 0 and features_np is not None:
            self.embeds_context = nn.Parameter(torch.tensor(
                np.random.randn(features_np.shape[0], identity_dim).astype(np.float32) * 0.05, device=self.device))
        else:
            self.embeds_context = None
        if features_np is not None:
            self.register_buffer('features_buf', torch.tensor(features_np, device=self.device))
            feat_dim = features_np.shape[1] + (identity_dim if identity_dim else 0)
        else:
            feat_dim = identity_dim
        self.dims = [feat_dim]
        self.dims.extend([layer_infos[0][i].output_dim for i in range(len(layer_infos[0]))])
        dim_mult = 2 if concat else 1
        self.batch_size = None
        self.degrees = degrees
        self.max_degree = max_degree
        num_nodes = features_np.shape[0] if features_np is not None else 0
        if isinstance(adj, (list, tuple)) and len(adj) > 0:
            self.adj_list = [np.asarray(a) for a in adj]
        elif adj is not None and hasattr(adj, 'shape') and len(adj.shape) > 1:
            self.adj_list = [np.asarray(adj)] * num_re
        else:
            self.adj_list = [np.asarray(adj)] * num_re if adj is not None else []

        agg_map = {'mean': MeanAggregator, 'seq': SeqAggregator, 'meanpool': MeanPoolingAggregator,
                   'maxpool': MaxPoolingAggregator, 'gcn': GCNAggregator}
        self.aggregator_cls = agg_map.get(aggregator_type, MeanAggregator)
        self.augmentation_manager = None
        if enable_augmentation and num_nodes > 0:
            self.augmentation_manager = GraphAugmentationManager(
                num_nodes=num_nodes, max_degree=max_degree, num_relations=num_re,
                features=features_np, adj_info_list=self.adj_list
            )
            for rel_layers in layer_infos:
                for layer in rel_layers:
                    if hasattr(layer.neigh_sampler, 'set_augmentation_manager'):
                        layer.neigh_sampler.set_augmentation_manager(self.augmentation_manager)
                    else:
                        layer.neigh_sampler.augmentation_manager = self.augmentation_manager
        self.layer_infos = layer_infos

        self.relation_vectors = nn.Parameter(torch.randn(num_re, self.dims[-1] * dim_mult, device=self.device) * 0.1)
        self.attention_vec = nn.Parameter(torch.randn(self.dims[-1] * dim_mult * 2, 1, device=self.device) * 0.1)
        # 可学习语义重要性 importance_attention(P)：softmax(logits)，与 augmentation 中 α 混合项对应；梯度经多关系加权融合回传
        self.importance_attn_logits = nn.Parameter(torch.zeros(num_re, device=self.device))
        num_samples = [li.num_samples for li in layer_infos[0]]
        self.aggregators = nn.ModuleList()
        for layer in range(len(num_samples)):
            dim_mult_agg = 2 if concat and layer != 0 else 1
            in_d = dim_mult_agg * self.dims[layer]
            out_d = self.dims[layer + 1]
            last_layer = (layer == len(num_samples) - 1)
            act = (lambda x: x) if last_layer else torch.relu
            kwargs_agg = dict(dropout=0., act=act, concat=concat)
            if self.aggregator_cls in (MaxPoolingAggregator, MeanPoolingAggregator, SeqAggregator):
                kwargs_agg['model_size'] = model_size
            agg = self.aggregator_cls(in_d, out_d, **kwargs_agg)
            self.aggregators.append(agg)
        self.dropout_layer = nn.Dropout(0.0)
        # each relation view is concat(out, rel_vec) -> dims[-1]*dim_mult*2; sum over relations keeps same dim
        self.node_pred = nn.Linear(self.dims[-1] * dim_mult * 2, num_classes, device=self.device)
        nn.init.xavier_uniform_(self.node_pred.weight)
        nn.init.zeros_(self.node_pred.bias)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    @property
    def features(self):
        if self.embeds_context is not None and getattr(self, 'features_buf', None) is not None:
            return torch.cat([self.embeds_context, self.features_buf], dim=1)
        if getattr(self, 'features_buf', None) is not None:
            return self.features_buf
        return self.embeds_context

    def _encode_relation_views(self, samples_list, support_sizes_list):
        num_samples = [li.num_samples for li in self.layer_infos[0]]
        outputs_list = []
        for r_idx in range(self.num_relations):
            hidden = []
            for s in samples_list[r_idx]:
                idx = torch.tensor(s, dtype=torch.long, device=self.device)
                hidden.append(self.features[idx])
            batch_size = samples_list[r_idx][0].shape[0]
            support_sizes = support_sizes_list[r_idx]
            for layer in range(len(num_samples)):
                next_hidden = []
                for hop in range(len(num_samples) - layer):
                    self_vecs = hidden[hop]
                    neigh_vecs = hidden[hop + 1]
                    # Sampling order is inner-to-outer: support_sizes [1, S_inner, S_inner*S_outer], so hop 0 has S_inner neighbors
                    N_neigh = num_samples[len(num_samples) - 1 - hop]
                    batch_dim = batch_size * support_sizes[hop]
                    neigh_vecs = neigh_vecs.view(batch_dim, N_neigh, -1)
                    h = self.aggregators[layer]((self_vecs, neigh_vecs))
                    next_hidden.append(h)
                hidden = next_hidden
            out = hidden[0]
            rel_vec = self.relation_vectors[r_idx].unsqueeze(0).expand(out.size(0), -1)
            out = torch.cat([out, rel_vec], dim=1)
            att = (out @ self.attention_vec).expand_as(out)
            out = out * att
            outputs_list.append(out)
        return outputs_list

    def _compute_intra_relation_contrast(self, relation_embs_original, relation_embs_augmented):
        if not relation_embs_original or self.num_relations == 0:
            return torch.tensor(0.0, device=self.device)
        temperature = getattr(FLAGS, 'contrast_temperature', 0.07)
        temperature = torch.tensor(temperature, dtype=torch.float32, device=self.device)
        losses = []
        for r_idx in range(self.num_relations):
            orig = nn.functional.normalize(relation_embs_original[r_idx], p=2, dim=1)
            aug = nn.functional.normalize(relation_embs_augmented[r_idx], p=2, dim=1)
            batch_size = orig.size(0)
            logits_fwd = torch.mm(orig, aug.t()) / temperature
            logits_bwd = torch.mm(aug, orig.t()) / temperature
            labels = torch.arange(batch_size, device=self.device, dtype=torch.long)
            loss_fwd = nn.functional.cross_entropy(logits_fwd, labels)
            loss_bwd = nn.functional.cross_entropy(logits_bwd, labels)
            losses.append(0.5 * (loss_fwd + loss_bwd))
        return sum(losses) / len(losses)

    def _compute_inter_relation_contrast(self, relation_embs_original, labels_tensor):
        if not relation_embs_original or self.num_relations < 2:
            return torch.tensor(0.0, device=self.device)
        eps = 1e-8
        normalized = [nn.functional.normalize(relation_embs_original[r], p=2, dim=1) for r in range(self.num_relations)]
        relation_stack = torch.stack(normalized, dim=1)
        sim_matrix = torch.einsum('brd,bsd->brs', relation_stack, relation_stack)
        off_diag = 1.0 - torch.eye(self.num_relations, device=self.device)
        off_diag = off_diag.unsqueeze(0)
        sim_matrix = sim_matrix * off_diag
        dist_matrix = 1.0 - sim_matrix
        node_labels = labels_tensor.argmax(dim=1)
        normal_nodes = (node_labels == 0).float()
        anomaly_nodes = (node_labels == 1).float()
        normal_mask = normal_nodes.view(-1, 1, 1)
        anomaly_mask = anomaly_nodes.view(-1, 1, 1)
        phi_normal = getattr(FLAGS, 'phi_normal', 0.1)
        phi_anomaly = getattr(FLAGS, 'phi_anomaly', 0.15)
        phi_normal = torch.tensor(phi_normal, device=self.device)
        phi_anomaly = torch.tensor(phi_anomaly, device=self.device)
        if self.num_relations == 3:
            weight_matrix = torch.tensor([[0.0, 1.0, 1.0], [1.0, 0.0, 0.1], [1.0, 0.1, 0.0]], device=self.device, dtype=torch.float32)
            relation_pair_weights = weight_matrix.unsqueeze(0)
        else:
            relation_pair_weights = torch.ones_like(dist_matrix)
        use_relative = getattr(FLAGS, 'use_relative_inter_loss', False)
        if use_relative:
            total_weight = 2.1 if self.num_relations == 3 else float(self.num_relations * (self.num_relations - 1) / 2)
            normal_weighted_dist = (dist_matrix * relation_pair_weights * normal_mask).sum(dim=(1, 2))
            anomaly_weighted_dist = (dist_matrix * relation_pair_weights * anomaly_mask).sum(dim=(1, 2))
            normal_mean_dist = (normal_weighted_dist.sum() / (normal_nodes.sum() * total_weight + eps)).clamp(min=1e-8)
            anomaly_mean_dist = (anomaly_weighted_dist.sum() / (anomaly_nodes.sum() * total_weight + eps)).clamp(min=1e-8)
            normal_violation = nn.functional.relu(dist_matrix - anomaly_mean_dist) * relation_pair_weights
            anomaly_violation = nn.functional.relu(normal_mean_dist - dist_matrix) * relation_pair_weights
        else:
            normal_violation = nn.functional.relu(dist_matrix - phi_normal) * relation_pair_weights
            anomaly_violation = nn.functional.relu(phi_anomaly - dist_matrix) * relation_pair_weights
        total_weight = 2.1 if self.num_relations == 3 else float(self.num_relations * (self.num_relations - 1) / 2)
        weighted_normal = normal_mask * normal_violation
        weighted_anomaly = anomaly_mask * anomaly_violation
        normal_loss_per_node = weighted_normal.sum(dim=(1, 2)) / total_weight
        anomaly_loss_per_node = weighted_anomaly.sum(dim=(1, 2)) / total_weight
        normal_count = normal_nodes.sum() + eps
        anomaly_count = anomaly_nodes.sum() + eps
        normal_loss = (normal_loss_per_node * normal_nodes).sum() / normal_count
        anomaly_loss = (anomaly_loss_per_node * anomaly_nodes).sum() / anomaly_count
        if getattr(FLAGS, 'lambda_variance', 0.0) > 0:
            sim_variance = (sim_matrix - sim_matrix.mean(dim=(1, 2), keepdim=True)).pow(2).mean(dim=(1, 2)).view(-1, 1, 1)
            var_normal = (sim_variance * normal_mask).sum() / normal_count
            var_anomaly = (sim_variance * anomaly_mask).sum() / anomaly_count
            return normal_loss + anomaly_loss + FLAGS.lambda_variance * (var_normal - var_anomaly)
        return normal_loss + anomaly_loss

    def forward(self, batch_nodes, labels=None, label_mask=None, dropout=0.0, adj_list_override=None):
        if isinstance(batch_nodes, np.ndarray):
            batch_nodes = batch_nodes.flatten()
        else:
            batch_nodes = np.asarray(batch_nodes.cpu().numpy()).flatten()
        batch_size = len(batch_nodes)
        self.batch_size = batch_size
        features_np = self.features.detach().cpu().numpy()
        adj_list_use = adj_list_override if adj_list_override is not None else self.adj_list
        original_samples_list, original_support_sizes = [], []
        augmented_samples_list, augmented_support_sizes = [], []
        for r_idx in range(self.num_relations):
            adj_r = adj_list_use[r_idx] if r_idx < len(adj_list_use) else self.adj_list[r_idx]
            # 只在训练阶段对邻接做增强；并且当上层已经传入了 `adj_list_override`（训练循环已做过增强）
            # 时，forward 内不要再重复 apply_edge_dropout/merge_augmented_edges，避免“增强两次”影响泛化。
            apply_aug = (self.augmentation_manager is not None) and self.training and (adj_list_override is None)
            if apply_aug:
                adj_r = self.augmentation_manager.apply_edge_dropout(adj_r, batch_nodes, r_idx)
                adj_r = self.augmentation_manager.merge_augmented_edges(adj_r, batch_nodes, r_idx)

            orig_s, orig_ss = _sample_numpy(batch_nodes, self.layer_infos[r_idx], adj_r, features_np, batch_size)
            original_samples_list.append(orig_s)
            original_support_sizes.append(orig_ss)
            aug_s, aug_ss = _sample_numpy(batch_nodes, self.layer_infos[r_idx], adj_r, features_np, batch_size)
            augmented_samples_list.append(aug_s)
            augmented_support_sizes.append(aug_ss)

        relation_embs_original = self._encode_relation_views(original_samples_list, original_support_sizes)
        relation_embs_augmented = self._encode_relation_views(augmented_samples_list, augmented_support_sizes)
        out_stack = torch.stack(relation_embs_augmented, dim=1)
        # 学习的 importance_attention：与监督损失相连，否则 logits 无梯度
        learn_ia = getattr(FLAGS, 'learn_importance_attention', True)
        if learn_ia:
            importance_att = torch.softmax(self.importance_attn_logits, dim=0)
            out_sum = (out_stack * importance_att.view(1, -1, 1)).sum(dim=1)
            if self.augmentation_manager is not None:
                self.augmentation_manager.importance_attention = importance_att.detach().cpu().numpy().astype(np.float32)
        else:
            out_sum = out_stack.sum(dim=1)
        out_sum = nn.functional.normalize(out_sum, p=2, dim=1)
        # NOTE: dropout is controlled by training script flag `--dropout`
        p = float(dropout) if dropout is not None else 0.0
        if p < 0.0:
            p = 0.0
        if p > 1.0:
            p = 1.0
        drop_out = nn.functional.dropout(out_sum, p=p, training=self.training)
        node_preds = self.node_pred(drop_out)

        if self.sigmoid_loss:
            preds = torch.sigmoid(node_preds)
        else:
            preds = torch.softmax(node_preds, dim=1)

        # loss：支持“仅1%训练节点有标签”的半监督设置
        # - 不依赖标签的 intra-consistency 对所有训练节点都计算
        # - 监督 CE / inter-relation contrast 仅对 label_mask==1 的样本计算
        loss = torch.tensor(0.0, device=self.device)

        if getattr(FLAGS, 'lambda_intra', 0.1) > 0:
            loss = loss + FLAGS.lambda_intra * self._compute_intra_relation_contrast(
                relation_embs_original, relation_embs_augmented
            )

        labeled_idx = None
        labels_pt = None
        if labels is not None:
            labels_pt = torch.tensor(labels, dtype=torch.float32, device=self.device)
            if label_mask is not None:
                mask_pt = torch.tensor(label_mask, dtype=torch.float32, device=self.device).view(-1)
                labeled_idx = torch.nonzero(mask_pt > 0.0, as_tuple=False).view(-1)
            else:
                labeled_idx = torch.arange(labels_pt.size(0), device=self.device, dtype=torch.long)

            if labeled_idx.numel() > 0:
                if self.sigmoid_loss:
                    sup = nn.functional.binary_cross_entropy(
                        preds[labeled_idx], labels_pt[labeled_idx], reduction='mean'
                    )
                else:
                    sup = nn.functional.cross_entropy(
                        node_preds[labeled_idx], labels_pt[labeled_idx].argmax(dim=1), reduction='mean'
                    )
                loss = loss + sup

                if getattr(FLAGS, 'lambda_inter', 0.1) > 0:
                    rel_embs_labeled = [re[labeled_idx] for re in relation_embs_original]
                    loss = loss + FLAGS.lambda_inter * self._compute_inter_relation_contrast(
                        rel_embs_labeled, labels_pt[labeled_idx]
                    )

        if getattr(FLAGS, 'weight_decay', 0.0) > 0:
            for name, param in self.named_parameters():
                if 'weight' in name or 'weights' in name:
                    loss = loss + FLAGS.weight_decay * param.pow(2).sum() * 0.5

        # 无可反传项时（例如 lambda_intra=0、本 batch 无 label_mask 内样本、weight_decay=0）
        # loss 仍为 torch.tensor(0.)，无 grad_fn，backward 会报错；此时视为无损失步并跳过更新
        if isinstance(loss, torch.Tensor) and not loss.requires_grad:
            loss = None

        gradient_sensitivity_list = None
        if loss is not None and loss.requires_grad:
            try:
                gradient_sensitivity_list = []
                for r in range(self.num_relations):
                    if relation_embs_original[r].requires_grad:
                        g = torch.autograd.grad(loss, relation_embs_original[r], retain_graph=True, create_graph=False)[0]
                        gradient_sensitivity_list.append(torch.norm(g, dim=1))
                    else:
                        gradient_sensitivity_list.append(torch.zeros(batch_size, device=self.device))
            except Exception:
                gradient_sensitivity_list = [torch.zeros(batch_size, device=self.device) for _ in range(self.num_relations)]

        self.preds = preds
        self.loss = loss
        self.relation_embs_original = relation_embs_original
        return loss, preds, gradient_sensitivity_list

    def predict(self):
        return self.preds

    def save(self, sess, save_path):
        torch.save(self.state_dict(), save_path)
        print(f"模型已保存至 {save_path}")

    def restore(self, sess, save_path):
        self.load_state_dict(torch.load(save_path, map_location=self.device))
        print(f"已从 {save_path} 恢复模型")
