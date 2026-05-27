"""
PyTorch 版监督训练入口（无 TensorFlow，功能与 TF 版一致）
"""
from supervised_models import SupervisedGraphconsis
from models import SAGEInfo
from minibatch import NodeMinibatchIterator
from neigh_samplers import DistanceNeighborSampler
from augmentation import GraphAugmentationManager, set_flags as augmentation_set_flags
import supervised_models
import os
import sys
import time
import argparse
import numpy as np
from sklearn import metrics
import re
import glob
import torch
import scipy.io as sio
from utils import load_data_v2

def _set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def _auto_detect_relations(train_prefix: str, file_name: str):
    """从 .mat 自动识别关系矩阵键（方阵且不在保留字段里）。"""
    mat_path = os.path.join(train_prefix, file_name)
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f"未找到数据文件: {mat_path}")
    data = sio.loadmat(mat_path)
    exclude_keys = {
        '__header__', '__version__', '__globals__',
        'label', 'Label', 'features', 'Attributes'
    }
    relation_keys = []
    for k, v in data.items():
        if k in exclude_keys:
            continue
        shape = getattr(v, 'shape', None)
        if shape is None or len(shape) != 2:
            continue
        if shape[0] != shape[1]:
            continue
        relation_keys.append(k)

    # 常见数据集优先使用约定关系名
    if 'Network' in relation_keys:
        return ['Network']
    if all(x in relation_keys for x in ['net_rur', 'net_rtr', 'net_rsr']):
        return ['net_rur', 'net_rtr', 'net_rsr']
    if all(x in relation_keys for x in ['net_upu', 'net_usu', 'net_uvu']):
        return ['net_upu', 'net_usu', 'net_uvu']

    if not relation_keys:
        raise ValueError(f"在 {mat_path} 中未检测到可用关系矩阵键")
    return sorted(relation_keys)

def _parse_args():
    p = argparse.ArgumentParser()
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', '1'):
            return True
        if v.lower() in ('no', 'false', '0'):
            return False
        raise argparse.ArgumentTypeError('Boolean value expected.')
    p.add_argument('--model', type=str, default='graphsage_mean')
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--learning_rate', type=float, default=0.01)
    p.add_argument('--model_size', type=str, default='small')
    p.add_argument('--train_prefix', type=str, default='../../dataset/')
    p.add_argument('--file_name', type=str, default='YelpChi.mat')
    p.add_argument('--dataset', type=str, default='auto')
    p.add_argument('--train_perc', type=float, default=1.0)
    # 预处理
    p.add_argument(
        '--feature_norm',
        type=str,
        default='standard',
        choices=['none', 'standard', 'minmax', 'l2row'],
        help='特征归一化方式：none/standard/minmax/l2row（默认 standard；standard 仅用训练节点拟合，避免泄漏）',
    )
    p.add_argument(
        '--add_self_loops',
        type=str2bool,
        default=True,
        help='是否对每个关系图以及主图加入自环（i,i），可提升连通性/保留自身信息',
    )
    p.add_argument(
        '--self_loop_weight',
        type=float,
        default=1.0,
        help='自环权重（加到邻接对角线上的值）',
    )
    # 训练集内部标注：若同时指定 labeled_train_normal 与 labeled_anomaly，则在训练集内分层固定数量，其余训练节点无标签
    p.add_argument('--labeled_train_normal', type=int, default=80, help='训练集中有标签的正常节点数（类别 0）；默认 80')
    p.add_argument('--labeled_train_anomaly', type=int, default=20, help='训练集中有标签的异常节点数（非 0 类）；默认 20')
    p.add_argument('--train_label_rate', type=float, default=0.01,
                   help='未同时指定正常/异常有标数量时，按该比例在训练集中随机选有标签节点；与分层模式二选一')
    p.add_argument('--train_label_seed', type=int, default=123)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--max_degree', type=int, default=128)
    p.add_argument('--samples_1', type=int, default=25)
    p.add_argument('--samples_2', type=int, default=10)
    p.add_argument('--samples_3', type=int, default=0)
    p.add_argument('--dim_1', type=int, default=128)
    p.add_argument('--dim_2', type=int, default=128)
    p.add_argument('--random_context', type=str2bool, default=True)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--sigmoid', type=str2bool, default=False)
    p.add_argument('--context_dim', type=int, default=0)
    p.add_argument('--base_log_dir', type=str, default='.')
    p.add_argument('--validate_iter', type=int, default=5000)
    p.add_argument('--validate_batch_size', type=int, default=256)
    p.add_argument('--select_metric', type=str, default='auprc', choices=['auprc', 'auroc', 'macro_f1'])
    # 若为 True，会按代码内置的实验列表自动跑多组超参数并汇总最优
    p.add_argument('--run_experiments', type=str2bool, default=False)
    # 选择内置预设（也可在实验列表里用）
    # 默认不设 preset：否则会覆盖命令行上的 --dataset/--file_name 等（如 yelpchi_strong 含 dataset=yelpchi）
    # 需要旧版「一键强预设」时请显式传 --preset yelpchi_strong；无参自动实验仍用 DEFAULT_EXPERIMENTS 里的 preset
    p.add_argument('--preset', type=str, default='')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--print_every', type=int, default=1)
    p.add_argument('--max_total_steps', type=int, default=10**10)
    p.add_argument(
        '--lr_sweep',
        type=str2bool,
        default=False,
        help='依次扫描学习率 {1e-4,3e-4,1e-3,3e-3,5e-3,1e-2}，每次完整训练后在末尾汇总输出全部测试结果',
    )
    p.add_argument(
        '--lambda_intra_sweep',
        type=str2bool,
        default=False,
        help='固定 lambda_inter（由当前命令行/预设决定），依次扫描 lambda_intra {0,0.01,0.05,0.1,0.2,0.5}，最后汇总测试集指标；与 --lr_sweep 同时开启时优先执行学习率扫描',
    )
    p.add_argument(
        '--lambda_inter_sweep',
        type=str2bool,
        default=False,
        help='固定 lambda_intra（由当前命令行/预设决定），依次扫描 lambda_inter {0,0.01,0.05,0.1,0.2,0.5}，最后汇总测试集指标；优先级低于 --lr_sweep、--lambda_intra_sweep',
    )
    p.add_argument(
        '--hidden_dim_sweep',
        type=str2bool,
        default=False,
        help='固定其它参数，扫描隐藏层维度（dim_1=dim_2），最后汇总测试集指标；优先级低于 --lr_sweep/--lambda_intra_sweep/--lambda_inter_sweep',
    )
    p.add_argument(
        '--hidden_dim_sweep_values',
        type=str,
        default='32,64,96,128,192,256',
        help='隐藏层维度扫描列表（逗号分隔整数），例如 "32,64,96,128,192,256"',
    )
    p.add_argument('--enable_augmentation', type=str2bool, default=True)
    p.add_argument(
        '--enable_edge_addition',
        type=str2bool,
        default=True,
        help='是否执行疑似节点的增边（merge_augmented_edges）；False 时仅删边（apply_edge_dropout），增边代码仍保留在 augmentation 内',
    )
    p.add_argument(
        '--ablation_random_edge_addition',
        type=str2bool,
        default=False,
        help='消融：增边改为在目标集合中均匀随机选端点（保持原对抗/引导性的目标划分与扰动概率抽样，仅用随机连边替代兼容度选边）',
    )
    p.add_argument(
        '--ablation_random_edge_dropout',
        type=str2bool,
        default=False,
        help='消融：删边改为对每条有效邻接槽位独立均匀随机丢弃（概率由 random_dropout_uniform_rate），不再按邻居类型 adjustment',
    )
    p.add_argument(
        '--random_dropout_uniform_rate',
        type=float,
        default=0.15,
        help='配合 ablation_random_edge_dropout：每条有效邻接位的独立丢弃概率，范围建议 0~1',
    )
    p.add_argument('--log_dir_suffix', type=str, default='')
    p.add_argument('--log_to_file', type=str2bool, default=True)
    p.add_argument('--log_filename', type=str, default='training.log')
    p.add_argument('--aug_adj_update_freq', type=int, default=5)
    p.add_argument('--aug_state_update_freq', type=int, default=3)
    p.add_argument('--aug_max_batch_size', type=int, default=2000)
    p.add_argument('--lambda_intra', type=float, default=0.1)
    p.add_argument('--lambda_inter', type=float, default=0.1)
    p.add_argument('--contrast_temperature', type=float, default=0.07)
    p.add_argument('--phi_normal', type=float, default=0.1)
    p.add_argument('--phi_anomaly', type=float, default=0.15)
    p.add_argument('--lambda_variance', type=float, default=0.0)
    p.add_argument('--debug_inter_contrast', type=str2bool, default=False)
    p.add_argument('--use_relative_inter_loss', type=str2bool, default=False)
    p.add_argument('--omega_feature', type=float, default=0.6)
    p.add_argument('--omega_structure', type=float, default=0.4)
    p.add_argument('--theta_sim', type=float, default=0.5)
    p.add_argument('--theta_compat', type=float, default=0.6)
    p.add_argument('--theta_weight', type=float, default=0.3)
    p.add_argument('--edge_importance_alpha', type=float, default=0.5)
    p.add_argument('--drop_adjust_normal', type=float, default=0.1)
    p.add_argument('--drop_adjust_anomaly', type=float, default=1.5)
    p.add_argument('--drop_adjust_suspected', type=float, default=1.2)
    p.add_argument('--adversarial_augmentation', type=str2bool, default=True)
    p.add_argument('--adversarial_strength', type=float, default=0.5)
    p.add_argument('--importance_alpha', type=float, default=0.5)
    p.add_argument(
        '--learn_importance_attention',
        type=str2bool,
        default=True,
        help='True: 可学习 importance_attention=softmax(logits)，多关系表征加权融合并同步到图增强管理器；False: 均匀求和、保持均匀 importance_attention',
    )
    p.add_argument(
        '--importance_base_mode',
        type=str,
        default='count_frequency',
        choices=['count_frequency', 'neighbor_type'],
        help='importance_base: count_frequency=2.1.1 的 count(P)/sum(count); neighbor_type=旧版 suspected 邻居类型分布打分',
    )
    p.add_argument('--vulnerability_beta', type=float, default=1.0/3.0)
    p.add_argument('--vulnerability_gamma', type=float, default=1.0/3.0)
    p.add_argument('--vulnerability_delta', type=float, default=1.0/3.0)
    p.add_argument('--perturb_temperature', type=float, default=1.0)
    p.add_argument(
        '--export_node_scores',
        type=str2bool,
        default=False,
        help='训练结束后导出全节点异常分数 .npy（可供 umap.py --score_file 使用）',
    )
    p.add_argument(
        '--node_scores_filename',
        type=str,
        default='node_anomaly_scores.npy',
        help='导出的节点异常分数文件名（保存在 log_dir 下）',
    )
    return p.parse_args()

FLAGS = None

# 学习率敏感性扫描取值（与 --lr_sweep 配套）
LR_SWEEP_VALUES = [1e-4, 3e-4, 1e-3, 3e-3, 5e-3, 1e-2]

# lambda_intra 扫描（固定 lambda_inter，与 --lambda_intra_sweep 配套）
LAMBDA_INTRA_SWEEP_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]

# lambda_inter 扫描（固定 lambda_intra，与 --lambda_inter_sweep 配套）
LAMBDA_INTER_SWEEP_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]

# 隐藏层维度扫描默认取值（与 --hidden_dim_sweep 配套；实际以 --hidden_dim_sweep_values 为准）
HIDDEN_DIM_SWEEP_VALUES = [32, 64, 96, 128, 192, 256]


def _parse_int_csv(values_str: str, fallback_values):
    if not isinstance(values_str, str):
        return list(fallback_values)
    parsed = []
    for part in values_str.split(','):
        token = part.strip()
        if not token:
            continue
        try:
            v = int(token)
        except ValueError:
            continue
        if v > 0:
            parsed.append(v)
    return parsed if parsed else list(fallback_values)

# ========== 内置预设/实验（按需改这里即可） ==========
# 说明：
# - 你只输入 `python supervised_train.py` 时，会默认跑 `DEFAULT_EXPERIMENTS`
# - 每个 experiment 只写“需要覆盖默认值的参数”
PRESETS = {
    # 一个较强且稳定的默认（适合作为起点）
    'yelpchi_strong': dict(
        dataset='yelpchi',
        learning_rate=0.005,
        weight_decay=0.0001,
        dropout=0.5,
        dim_1=128,
        dim_2=128,
        samples_1=25,
        samples_2=10,
        lambda_intra=0.1,
        lambda_inter=0.1,
        contrast_temperature=0.07,
        enable_augmentation=True,
        adversarial_augmentation=True,
        adversarial_strength=0.5,
        select_metric='auprc',
        epochs=10,
        seed=123,
    ),
}

# 省预算：你可以把这里替换为我之前给你的阶段 A~E 列表
DEFAULT_EXPERIMENTS = [
    dict(name='preset', preset='yelpchi_strong'),
]


def _apply_overrides(flags, overrides: dict):
    for k, v in (overrides or {}).items():
        if k == 'name':
            continue
        setattr(flags, k, v)
    return flags

def _resolve_preset_overrides(flags):
    preset_name = getattr(flags, 'preset', None)
    if preset_name and preset_name in PRESETS:
        _apply_overrides(flags, PRESETS[preset_name])
    return flags


def calc_f1(y_true, y_pred):
    if not FLAGS.sigmoid:
        y_true = np.argmax(y_true, axis=1)
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred = (y_pred > 0.5).astype(np.int64)
    return metrics.f1_score(y_true, y_pred, average="micro"), metrics.f1_score(y_true, y_pred, average="macro")

def calc_auc(y_true, y_pred):
    if not FLAGS.sigmoid:
        y_pred_proba = y_pred[:, 1] if y_pred.shape[1] > 1 else y_pred.flatten()
        y_true_binary = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
    else:
        y_pred_proba = y_pred.flatten()
        y_true_binary = y_true.flatten()
    return metrics.roc_auc_score(y_true_binary, y_pred_proba)

def calc_auprc(y_true, y_pred):
    if not FLAGS.sigmoid:
        y_pred_proba = y_pred[:, 1] if y_pred.shape[1] > 1 else y_pred.flatten()
        y_true_binary = np.argmax(y_true, axis=1) if y_true.ndim > 1 else y_true
    else:
        y_pred_proba = y_pred.flatten()
        y_true_binary = y_true.flatten()
    precision, recall, _ = metrics.precision_recall_curve(y_true_binary, y_pred_proba)
    return metrics.auc(recall, precision)

def _get_dataset_display_name():
    """Return display name for dataset (e.g. YelpChi, Amazon, TFinance, Reddit)."""
    d = FLAGS.dataset.lower()
    if d == 'amazon':
        return 'Amazon'
    if d == 'yelpchi':
        return 'YelpChi'
    if d == 'tfinance':
        return 'TFinance'
    if d == 'reddit':
        return 'Reddit'
    f = FLAGS.file_name.lower()
    if 'amazon' in f:
        return 'Amazon'
    if 'yelpchi' in f or 'yelp' in f:
        return 'YelpChi'
    if 'tfinance' in f:
        return 'TFinance'
    if 'reddit' in f:
        return 'Reddit'
    return FLAGS.dataset or 'Unknown'

def log_dir():
    base_path = os.path.join(FLAGS.base_log_dir, "sup-" + FLAGS.train_prefix.rstrip("/").split("/")[-1])
    if FLAGS.log_dir_suffix:
        log_dir_path = os.path.join(base_path, f"{FLAGS.model}_{FLAGS.model_size}_{FLAGS.learning_rate:.4f}_{FLAGS.log_dir_suffix}/")
    else:
        base_pattern = f"{FLAGS.model}_{FLAGS.model_size}_{FLAGS.learning_rate:.4f}_"
        pattern = os.path.join(base_path, base_pattern + "run*/")
        existing_dirs = glob.glob(pattern)
        run_numbers = []
        for dir_path in existing_dirs:
            dir_name = os.path.basename(dir_path.rstrip(os.sep))
            match = re.search(r'run(\d+)$', dir_name)
            if match:
                run_numbers.append(int(match.group(1)))
        next_run = max(run_numbers) + 1 if run_numbers else 1
        log_dir_path = os.path.join(base_path, f"{FLAGS.model}_{FLAGS.model_size}_{FLAGS.learning_rate:.4f}_run{next_run}/")
    os.makedirs(log_dir_path, exist_ok=True)
    return log_dir_path

class TeeOutput:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file
    def write(self, data):
        self.stream.write(data)
        if self.log_file and not self.log_file.closed:
            try:
                self.log_file.write(data)
                self.log_file.flush()
            except (OSError, ValueError):
                pass
    def flush(self):
        self.stream.flush()
        if self.log_file and not self.log_file.closed:
            try:
                self.log_file.flush()
            except (OSError, ValueError):
                pass
    def writable(self):
        return True

def construct_placeholders(num_classes):
    return {
        'labels': 'labels',
        'batch': 'batch',
        'dropout': 'dropout',
        'batch_size': 'batch_size',
        'label_mask': 'label_mask',
    }

def incremental_evaluate(model, minibatch_iter, size, device, test=False):
    t_test = time.time()
    val_losses = []
    val_preds = []
    labels_list = []
    iter_num = 0
    finished = False
    placeholders = minibatch_iter.placeholders
    model.eval()
    with torch.no_grad():
        while not finished:
            feed_dict, batch_labels, finished, _ = minibatch_iter.incremental_node_val_feed_dict(size, iter_num, test=test)
            batch_nodes = np.asarray(feed_dict[placeholders['batch']])
            dropout = feed_dict.get(placeholders['dropout'], 0.0)
            # 验证/测试：默认所有节点都有标签，label_mask 会在 iterator 内置为全 1
            label_mask = feed_dict.get(placeholders.get('label_mask', 'label_mask'), None)
            loss, preds, _ = model(batch_nodes, batch_labels, label_mask=label_mask, dropout=dropout, adj_list_override=None)
            if loss is not None:
                val_losses.append(loss.item())
            val_preds.append(preds.cpu().numpy())
            labels_list.append(batch_labels)
            iter_num += 1
    model.train()
    val_preds = np.vstack(val_preds)
    labels = np.vstack(labels_list)
    f1_scores = calc_f1(labels, val_preds)
    auroc_score = calc_auc(labels, val_preds)
    auprc_score = calc_auprc(labels, val_preds)
    return (np.mean(val_losses) if val_losses else 0.0), f1_scores[0], f1_scores[1], auroc_score, auprc_score, (time.time() - t_test)


def export_all_node_scores(model, minibatch_iter, size, device, out_path):
    """
    导出全节点异常分数（长度=N）：
    - 多分类/softmax：取 preds[:,1]
    - sigmoid：取 preds[:,0]（或展平）
    """
    model.eval()
    placeholders = minibatch_iter.placeholders
    n = len(minibatch_iter.id2idx)
    score_full = np.zeros((n,), dtype=np.float32)
    node_list = list(minibatch_iter.nodes)
    total = len(node_list)
    if total == 0:
        np.save(out_path, score_full)
        print(f"已导出全节点异常分数: {out_path} (shape={score_full.shape}, empty nodes)")
        return

    iter_num = 0
    with torch.no_grad():
        while iter_num * size < total:
            start = iter_num * size
            end = min((iter_num + 1) * size, total)
            batch_node_ids = node_list[start:end]
            feed_dict, labels = minibatch_iter.batch_feed_dict(batch_node_ids, val=True)
            batch_nodes = np.asarray(feed_dict[placeholders['batch']])
            label_mask = feed_dict.get(placeholders.get('label_mask', 'label_mask'), None)
            dropout = feed_dict.get(placeholders['dropout'], 0.0)
            _, preds, _ = model(batch_nodes, labels, label_mask=label_mask, dropout=dropout, adj_list_override=None)
            preds_np = preds.detach().cpu().numpy()
            if getattr(FLAGS, 'sigmoid', False):
                if preds_np.ndim == 2 and preds_np.shape[1] > 0:
                    score = preds_np[:, 0]
                else:
                    score = preds_np.reshape(-1)
            else:
                score = preds_np[:, 1] if preds_np.ndim == 2 and preds_np.shape[1] > 1 else preds_np.reshape(-1)
            # batch_nodes 是 id2idx 映射后的索引，正好可直接写入全节点数组
            score_full[batch_nodes] = score.astype(np.float32)
            iter_num += 1
    np.save(out_path, score_full)
    print(f"已导出全节点异常分数: {out_path} (shape={score_full.shape})")

def train(train_data, test_data=None):
    global FLAGS
    G = train_data[0]
    features = train_data[1]
    id_map = train_data[2]
    class_map = train_data[4]
    gs = train_data[5]
    num_relations = len(gs)
    print("===== 关系数量检查 =====")
    print(f"加载的关系数量: {num_relations}")
    if num_relations < 2:
        print("警告：关系数量 < 2，关系间对比损失将被禁用！")
    if isinstance(list(class_map.values())[0], list):
        num_classes = len(list(class_map.values())[0])
    else:
        num_classes = len(set(class_map.values()))
    if features is not None:
        features = np.vstack([features, np.zeros((features.shape[1],))])
    context_pairs = train_data[3] if FLAGS.random_context else None
    placeholders = construct_placeholders(num_classes)
    minibatch_list = [
        NodeMinibatchIterator(g, id_map, placeholders, class_map, num_classes,
                              batch_size=FLAGS.batch_size, max_degree=FLAGS.max_degree, context_pairs=context_pairs,
                              train_label_rate=FLAGS.train_label_rate, train_label_seed=FLAGS.train_label_seed,
                              labeled_normal_count=FLAGS.labeled_train_normal,
                              labeled_anomaly_count=FLAGS.labeled_train_anomaly)
        for g in gs
    ]
    minibatch_main = NodeMinibatchIterator(
        G, id_map, placeholders, class_map, num_classes,
        batch_size=FLAGS.batch_size, max_degree=FLAGS.max_degree, context_pairs=context_pairs,
        train_label_rate=FLAGS.train_label_rate, train_label_seed=FLAGS.train_label_seed,
        labeled_normal_count=FLAGS.labeled_train_normal,
        labeled_anomaly_count=FLAGS.labeled_train_anomaly
    )
    adj_list_numpy = [mb.adj for mb in minibatch_list]
    augmentation_set_flags(FLAGS)
    supervised_models.FLAGS = FLAGS

    if FLAGS.model == 'graphsage_mean':
        sampler_list = [DistanceNeighborSampler(adj) for adj in adj_list_numpy]
        if FLAGS.samples_3 != 0:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1),
                                 SAGEInfo("node", sampler, FLAGS.samples_2, FLAGS.dim_2),
                                 SAGEInfo("node", sampler, FLAGS.samples_3, FLAGS.dim_2)] for sampler in sampler_list]
        elif FLAGS.samples_2 != 0:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1),
                                 SAGEInfo("node", sampler, FLAGS.samples_2, FLAGS.dim_2)] for sampler in sampler_list]
        else:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1)] for sampler in sampler_list]
        model = SupervisedGraphconsis(
            num_classes, placeholders, features, adj_list_numpy, minibatch_main.deg,
            hete_layer_infos, model_size=FLAGS.model_size, sigmoid_loss=FLAGS.sigmoid,
            identity_dim=FLAGS.context_dim, num_re=num_relations,
            learning_rate=FLAGS.learning_rate, enable_augmentation=FLAGS.enable_augmentation, max_degree=FLAGS.max_degree
        )
    elif FLAGS.model == 'gcn':
        sampler_list = [DistanceNeighborSampler(adj) for adj in adj_list_numpy]
        if FLAGS.samples_3 != 0:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1),
                                 SAGEInfo("node", sampler, FLAGS.samples_2, FLAGS.dim_2),
                                 SAGEInfo("node", sampler, FLAGS.samples_3, FLAGS.dim_2)] for sampler in sampler_list]
        elif FLAGS.samples_2 != 0:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1),
                                 SAGEInfo("node", sampler, FLAGS.samples_2, FLAGS.dim_2)] for sampler in sampler_list]
        else:
            hete_layer_infos = [[SAGEInfo("node", sampler, FLAGS.samples_1, FLAGS.dim_1)] for sampler in sampler_list]
        model = SupervisedGraphconsis(
            num_classes, placeholders, features, adj_list_numpy, minibatch_main.deg,
            layer_infos=hete_layer_infos, aggregator_type="gcn", model_size=FLAGS.model_size, concat=False,
            sigmoid_loss=FLAGS.sigmoid, identity_dim=FLAGS.context_dim, num_re=num_relations,
            learning_rate=FLAGS.learning_rate, enable_augmentation=FLAGS.enable_augmentation, max_degree=FLAGS.max_degree
        )
    else:
        raise Exception("Model not supported: " + FLAGS.model)

    model = model.to(model.device)

    if FLAGS.enable_augmentation and model.augmentation_manager is not None:
        model.augmentation_manager.initialize_perturb_probs_from_adj(adj_list_numpy)
        print("===== 图增强管理器扰动概率初始化完成 =====")

    log_directory = log_dir()
    print(f"Logging to directory: {log_directory}")
    log_file_handle = None
    _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    if FLAGS.log_to_file:
        log_path = os.path.join(log_directory, FLAGS.log_filename)
        try:
            log_file_handle = open(log_path, 'w', encoding='utf-8')
            sys.stdout = TeeOutput(_orig_stdout, log_file_handle)
            sys.stderr = TeeOutput(_orig_stderr, log_file_handle)
            print(f"控制台输出已同时写入: {log_path}")
        except (OSError, IOError) as e:
            print(f"无法创建日志文件 {log_path}: {e}")

    dataset_display = _get_dataset_display_name()
    try:
        return _run_training_loop(model, placeholders, minibatch_main, minibatch_list,
                                  num_relations, adj_list_numpy, log_directory, test_data, dataset_display)
    finally:
        if FLAGS.log_to_file and log_file_handle is not None:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
            try:
                log_file_handle.close()
            except (OSError, ValueError):
                pass

def _run_training_loop(model, placeholders, minibatch_main, minibatch_list,
                       num_relations, adj_list_numpy, log_directory, test_data=None, dataset_display='Unknown'):
    model.train()
    augmentation_manager = model.augmentation_manager
    device = model.device
    train_losses = []
    current_step = 0
    best_score = -1.0
    best_step = 0
    time_start = time.time()
    epoch_times = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    for epoch in range(FLAGS.epochs):
        epoch_start = time.time()
        minibatch_main.shuffle()
        iter_num = 0
        print(f"\nEpoch {epoch + 1}/{FLAGS.epochs}")
        while not minibatch_main.end() and current_step <= FLAGS.max_total_steps:
            feed_dict, labels = minibatch_main.next_minibatch_feed_dict()
            batch_nodes = np.asarray(feed_dict[placeholders['batch']])
            dropout = feed_dict.get(placeholders['dropout'], FLAGS.dropout)
            label_mask = feed_dict.get(placeholders.get('label_mask', 'label_mask'), None)

            adj_list_override = None
            if FLAGS.enable_augmentation and augmentation_manager is not None:
                should_update_adj = (iter_num % FLAGS.aug_adj_update_freq == 0) or (iter_num == 0)
                if should_update_adj:
                    adj_list_override = []
                    dropout_stats_per_rel = []
                    for r in range(num_relations):
                        adj_r, drop_stats = augmentation_manager.apply_edge_dropout(
                            minibatch_list[r].adj, batch_nodes, r, return_stats=True
                        )
                        adj_r = augmentation_manager.merge_augmented_edges(adj_r, batch_nodes, r)
                        adj_list_override.append(adj_r)
                        dropout_stats_per_rel.append((r, drop_stats))

                    # 打印每个关系在本次构造邻接时实际丢弃了多少有效邻接槽位
                    print(f"  [AdjDropout] iter={iter_num}, batch_nodes={len(batch_nodes)}")
                    for r, ds in dropout_stats_per_rel:
                        print(
                            f"    rel {r}: dropped {ds['dropped_valid_slots']}/{ds['valid_slots']} "
                            f"({ds['drop_ratio']:.2%})"
                        )

            loss, preds, gradient_sensitivity_list = model(
                batch_nodes, labels, label_mask=label_mask, dropout=dropout, adj_list_override=adj_list_override
            )
            # forward 若未接上任何可训练项，loss 可能为 None 或标量常数（无 grad_fn）
            if loss is None or not isinstance(loss, torch.Tensor) or not loss.requires_grad:
                iter_num += 1
                current_step += 1
                continue
            model.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            model.optimizer.step()

            if FLAGS.enable_augmentation and augmentation_manager is not None and gradient_sensitivity_list is not None:
                grad_np = np.stack([g.detach().cpu().numpy() for g in gradient_sensitivity_list], axis=1).astype(np.float32)
                if len(batch_nodes) == grad_np.shape[0]:
                    augmentation_manager.set_gradient_sensitivity_batch(batch_nodes, grad_np)

            if iter_num % FLAGS.aug_state_update_freq == 0 and FLAGS.enable_augmentation and augmentation_manager is not None:
                augmentation_manager.get_update_operations(
                    preds.detach().cpu().numpy(),
                    batch_nodes,
                    epoch,
                    FLAGS.epochs,
                    FLAGS.aug_max_batch_size,
                    labels=labels,
                    label_mask=label_mask,
                )

            train_losses.append(loss.item())
            if iter_num % FLAGS.print_every == 0:
                preds_np = preds.detach().cpu().numpy()
                if label_mask is not None and np.sum(label_mask) > 0:
                    m = (np.asarray(label_mask).reshape(-1) > 0)
                    mic, mac = calc_f1(labels[m], preds_np[m])
                    print(f"Iter {iter_num}, Step {current_step}, Train Loss: {loss.item():.4f}, Labeled Micro F1: {mic:.4f}, Labeled Macro F1: {mac:.4f}")
                else:
                    print(f"Iter {iter_num}, Step {current_step}, Train Loss: {loss.item():.4f}, (no labeled nodes in batch)")

            if current_step > 0 and current_step % FLAGS.validate_iter == 0:
                val_loss, val_mic, val_mac, val_auroc, val_auprc, duration = incremental_evaluate(
                    model, minibatch_main, FLAGS.validate_batch_size, device
                )
                print(f"Validation: Loss {val_loss:.4f}, Micro F1 {val_mic:.4f}, Macro F1 {val_mac:.4f}, AUROC {val_auroc:.4f}, AUPRC {val_auprc:.4f} (Time: {duration:.2f}s)")
                if FLAGS.select_metric == 'auprc':
                    val_score = val_auprc
                elif FLAGS.select_metric == 'auroc':
                    val_score = val_auroc
                else:
                    val_score = val_mac
                if val_score > best_score:
                    best_score = val_score
                    best_step = current_step
                    model.save(None, os.path.join(log_directory, "best_model.ckpt"))

            iter_num += 1
            current_step += 1

        if FLAGS.enable_augmentation and augmentation_manager is not None:
            augmentation_manager.get_augmentation_update_ops(adj_list_numpy)

        epoch_val_loss, epoch_val_mic, epoch_val_mac, epoch_val_auroc, epoch_val_auprc, _ = incremental_evaluate(
            model, minibatch_main, FLAGS.validate_batch_size, device
        )
        print(f"Epoch {epoch + 1} Validation: Loss {epoch_val_loss:.4f}, Micro F1 {epoch_val_mic:.4f}, Macro F1 {epoch_val_mac:.4f}, AUROC {epoch_val_auroc:.4f}, AUPRC {epoch_val_auprc:.4f}")
        # 每个 epoch 结束时也按 select_metric 保存最佳模型，避免总步数不足 validate_iter 时从未保存
        if FLAGS.select_metric == 'auprc':
            epoch_score = epoch_val_auprc
        elif FLAGS.select_metric == 'auroc':
            epoch_score = epoch_val_auroc
        else:
            epoch_score = epoch_val_mac
        if epoch_score > best_score:
            best_score = epoch_score
            best_step = current_step
            model.save(None, os.path.join(log_directory, "best_model.ckpt"))
        epoch_times.append(time.time() - epoch_start)

    total_time = time.time() - time_start
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0

    best_ckpt_path = os.path.join(log_directory, "best_model.ckpt")
    if os.path.isfile(best_ckpt_path):
        model.restore(None, best_ckpt_path)
    else:
        print("Warning: no best_model.ckpt found (no validation save), using current model for test.")

    test_loss, test_mic, test_mac, test_auroc, test_auprc, _ = incremental_evaluate(
        model, minibatch_main, FLAGS.validate_batch_size, device, test=True
    )
    if getattr(FLAGS, 'export_node_scores', False):
        score_path = os.path.join(log_directory, str(getattr(FLAGS, 'node_scores_filename', 'node_anomaly_scores.npy')))
        export_all_node_scores(model, minibatch_main, FLAGS.validate_batch_size, device, score_path)

    # Formatted summary (PREM-style)
    model_config = {
        'lr': FLAGS.learning_rate,
        'n_hidden': FLAGS.dim_1,
        'dim_2': FLAGS.dim_2,
        'batch_size': FLAGS.batch_size,
        'epochs': FLAGS.epochs,
        'lambda_intra': getattr(FLAGS, 'lambda_intra', 0.1),
        'lambda_inter': getattr(FLAGS, 'lambda_inter', 0.1),
    }
    total_min = int(total_time // 60)
    total_sec = int(round(total_time % 60)) if total_min > 0 else int(round(total_time))
    total_time_str = f"{total_min}:{total_sec:02d}"
    avg_epoch_s = (sum(epoch_times) / len(epoch_times)) if epoch_times else 0.0

    print("")
    print("dataset:", dataset_display)
    # 为了论文/实验表格统一命名，固定显示为 'ours'
    print("model:", "ours")
    print("model config:", model_config)
    print("total time:", total_time_str)
    print("Micro F1 | Macro F1 | AUROC  | AUPRC")
    print(f"1 : {test_mic:.5f}  {test_mac:.5f}  {test_auroc:.5f}  {test_auprc:.5f}")
    if epoch_times:
        print("epoch times (s):", ", ".join(f"{t:.4f}" for t in epoch_times))
    print(f"avg epoch time (s): {avg_epoch_s:.4f}")
    print(f"avg peak GPU (MB): {peak_gpu_mb:.2f}")
    return {
        'best_score': float(best_score),
        'best_step': int(best_step),
        'select_metric': str(FLAGS.select_metric),
        'test_micro_f1': float(test_mic),
        'test_macro_f1': float(test_mac),
        'test_auroc': float(test_auroc),
        'test_auprc': float(test_auprc),
        'log_dir': str(log_directory),
    }

def main():
    global FLAGS
    # 无参数运行：自动跑内置实验（你想要的“只敲 python supervised_train.py”）
    auto_mode = (len(sys.argv) == 1)
    FLAGS = _parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(FLAGS.gpu)

    def run_one(experiment_overrides: dict):
        global FLAGS
        FLAGS = _parse_args()  # 每个实验用一份干净的 FLAGS
        _apply_overrides(FLAGS, experiment_overrides)
        _resolve_preset_overrides(FLAGS)
        _set_seed(int(getattr(FLAGS, 'seed', 123)))
        # dataset / relations 解析沿用原逻辑
        dataset_name = FLAGS.dataset.lower()
        if dataset_name == 'amazon':
            if 'amazon' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'Amazon.mat'
            relations = ['net_upu', 'net_usu', 'net_uvu']
            print("使用 Amazon 数据集，关系: net_upu, net_usu, net_uvu")
        elif dataset_name == 'yelpchi':
            if 'yelp' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'YelpChi.mat'
            relations = ['net_rur', 'net_rtr', 'net_rsr']
            print("使用 YelpChi 数据集，关系: net_rur, net_rtr, net_rsr")
        elif dataset_name == 'tfinance':
            if 'tfinance' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'TFinance.mat'
            relations = ['Network']
            print("使用 TFinance 数据集，关系: Network (单关系)")
        elif dataset_name == 'reddit':
            if 'reddit' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'Reddit.mat'
            relations = ['Network']
            print("使用 Reddit 数据集，关系: Network (单关系)")
        elif dataset_name == 'blogcatalog':
            if 'blogcatalog' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'BlogCatalog.mat'
            relations = ['Network']
            print("使用 BlogCatalog 数据集，关系: Network (单关系)")
        elif dataset_name == 'imdb5k':
            if 'imdb5k' not in FLAGS.file_name.lower():
                FLAGS.file_name = 'imdb5k_anomaly.mat'
            relations = ['adj1', 'adj2']
            print("使用 imdb5k 数据集，关系: adj1, adj2")
        else:
            f = FLAGS.file_name.lower()
            if 'amazon' in f:
                relations = ['net_upu', 'net_usu', 'net_uvu']
                print("自动检测：Amazon 数据集")
            elif 'yelpchi' in f or 'yelp' in f:
                relations = ['net_rur', 'net_rtr', 'net_rsr']
                print("自动检测：YelpChi 数据集")
            elif 'tfinance' in f:
                relations = ['Network']
                print("自动检测：TFinance 数据集 (单关系 Network)")
            elif 'reddit' in f:
                relations = ['Network']
                print("自动检测：Reddit 数据集 (单关系 Network)")
            elif 'blogcatalog' in f:
                relations = ['Network']
                print("自动检测：BlogCatalog 数据集 (单关系 Network)")
            elif 'imdb5k' in f:
                relations = ['adj1', 'adj2']
                print("自动检测：imdb5k 数据集")
            else:
                relations = _auto_detect_relations(FLAGS.train_prefix, FLAGS.file_name)
                print(f"自动检测关系: {relations}")
        train_data = load_data_v2(
            prefix=FLAGS.train_prefix,
            file_name=FLAGS.file_name,
            train_size=FLAGS.train_perc,
            relations=relations,
            feature_norm=FLAGS.feature_norm,
            add_self_loops=FLAGS.add_self_loops,
            self_loop_weight=FLAGS.self_loop_weight,
        )
        metrics_out = train(train_data)
        return metrics_out

    # 学习率扫描：同一套其它超参下依次训练，最后统一打印结果
    if getattr(FLAGS, 'lr_sweep', False):
        base = {k: v for k, v in vars(FLAGS).items()}
        base.pop('lr_sweep', None)
        base['lr_sweep'] = False
        results = []
        for lr in LR_SWEEP_VALUES:
            exp_name = f'lr_{lr}'
            o = dict(base)
            o['learning_rate'] = float(lr)
            o['name'] = exp_name
            print(f"\n===== LR sweep [{len(results) + 1}/{len(LR_SWEEP_VALUES)}]: learning_rate={lr} =====")
            out = run_one(o)
            out['exp_name'] = exp_name
            out['learning_rate'] = float(lr)
            results.append(out)
        print("\n===== 学习率扫描汇总（按扫描顺序，测试集） =====")
        for r in results:
            lr = r['learning_rate']
            print(
                f"learning_rate={lr:g} | MicroF1={r['test_micro_f1']:.5f} | MacroF1={r['test_macro_f1']:.5f} | "
                f"AUROC={r['test_auroc']:.5f} | AUPRC={r['test_auprc']:.5f} | log={r['log_dir']}"
            )
        return

    # 固定 lambda_inter，仅扫描 lambda_intra（与 lr_sweep 互斥时已先返回）
    if getattr(FLAGS, 'lambda_intra_sweep', False):
        base = {k: v for k, v in vars(FLAGS).items()}
        base.pop('lambda_intra_sweep', None)
        base['lambda_intra_sweep'] = False
        base['lr_sweep'] = False
        fixed_inter = float(base.get('lambda_inter', 0.1))
        results = []
        for li in LAMBDA_INTRA_SWEEP_VALUES:
            exp_name = f'lambda_intra_{li}'
            o = dict(base)
            o['lambda_intra'] = float(li)
            o['name'] = exp_name
            idx = len(results) + 1
            print(
                f"\n===== lambda_intra sweep [{idx}/{len(LAMBDA_INTRA_SWEEP_VALUES)}]: "
                f"lambda_intra={li}, lambda_inter={fixed_inter}（固定）====="
            )
            out = run_one(o)
            out['exp_name'] = exp_name
            out['lambda_intra'] = float(li)
            out['lambda_inter_fixed'] = fixed_inter
            results.append(out)
        print(
            f"\n===== lambda_intra 扫描汇总（lambda_inter 固定为 {fixed_inter:g}，按扫描顺序，测试集） ====="
        )
        for r in results:
            li = r['lambda_intra']
            lif = r['lambda_inter_fixed']
            print(
                f"lambda_intra={li:g} | lambda_inter={lif:g} | MicroF1={r['test_micro_f1']:.5f} | "
                f"MacroF1={r['test_macro_f1']:.5f} | AUROC={r['test_auroc']:.5f} | "
                f"AUPRC={r['test_auprc']:.5f} | log={r['log_dir']}"
            )
        return

    # 固定 lambda_intra，仅扫描 lambda_inter（与 lr_sweep / lambda_intra_sweep 互斥时已先返回）
    if getattr(FLAGS, 'lambda_inter_sweep', False):
        base = {k: v for k, v in vars(FLAGS).items()}
        base.pop('lambda_inter_sweep', None)
        base['lambda_inter_sweep'] = False
        base['lr_sweep'] = False
        base['lambda_intra_sweep'] = False
        fixed_intra = float(base.get('lambda_intra', 0.1))
        results = []
        for lf in LAMBDA_INTER_SWEEP_VALUES:
            exp_name = f'lambda_inter_{lf}'
            o = dict(base)
            o['lambda_inter'] = float(lf)
            o['name'] = exp_name
            idx = len(results) + 1
            print(
                f"\n===== lambda_inter sweep [{idx}/{len(LAMBDA_INTER_SWEEP_VALUES)}]: "
                f"lambda_inter={lf}, lambda_intra={fixed_intra}（固定）====="
            )
            out = run_one(o)
            out['exp_name'] = exp_name
            out['lambda_inter'] = float(lf)
            out['lambda_intra_fixed'] = fixed_intra
            results.append(out)
        print(
            f"\n===== lambda_inter 扫描汇总（lambda_intra 固定为 {fixed_intra:g}，按扫描顺序，测试集） ====="
        )
        for r in results:
            lf = r['lambda_inter']
            lif = r['lambda_intra_fixed']
            print(
                f"lambda_inter={lf:g} | lambda_intra={lif:g} | MicroF1={r['test_micro_f1']:.5f} | "
                f"MacroF1={r['test_macro_f1']:.5f} | AUROC={r['test_auroc']:.5f} | "
                f"AUPRC={r['test_auprc']:.5f} | log={r['log_dir']}"
            )
        return

    # 扫描隐藏层维度：设置 dim_1=dim_2=hidden_dim（与其它 sweep 互斥时已先返回）
    if getattr(FLAGS, 'hidden_dim_sweep', False):
        base = {k: v for k, v in vars(FLAGS).items()}
        base.pop('hidden_dim_sweep', None)
        base['hidden_dim_sweep'] = False
        base['lr_sweep'] = False
        base['lambda_intra_sweep'] = False
        base['lambda_inter_sweep'] = False
        dim_values = _parse_int_csv(
            str(base.get('hidden_dim_sweep_values', '')),
            HIDDEN_DIM_SWEEP_VALUES,
        )
        if not dim_values:
            dim_values = list(HIDDEN_DIM_SWEEP_VALUES)
        results = []
        for d in dim_values:
            exp_name = f'hidden_dim_{d}'
            o = dict(base)
            o['dim_1'] = int(d)
            o['dim_2'] = int(d)
            o['name'] = exp_name
            idx = len(results) + 1
            print(
                f"\n===== hidden_dim sweep [{idx}/{len(dim_values)}]: "
                f"dim_1={d}, dim_2={d}（同步）====="
            )
            out = run_one(o)
            out['exp_name'] = exp_name
            out['hidden_dim'] = int(d)
            results.append(out)
        print("\n===== 隐藏层维度扫描汇总（dim_1=dim_2，按扫描顺序，测试集） =====")
        for r in results:
            d = r['hidden_dim']
            print(
                f"hidden_dim={d} | MicroF1={r['test_micro_f1']:.5f} | MacroF1={r['test_macro_f1']:.5f} | "
                f"AUROC={r['test_auroc']:.5f} | AUPRC={r['test_auprc']:.5f} | log={r['log_dir']}"
            )
        return

    if auto_mode or getattr(FLAGS, 'run_experiments', False):
        print("===== 自动实验模式：将依次运行内置实验列表 =====")
        results = []
        for exp in DEFAULT_EXPERIMENTS:
            exp_name = exp.get('name', 'exp')
            print(f"\n===== Running experiment: {exp_name} =====")
            out = run_one(exp)
            out['exp_name'] = exp_name
            results.append(out)
        # 汇总最优
        if results and results[0].get('select_metric') == 'macro_f1':
            metric_key = 'test_macro_f1'
        elif results and results[0].get('select_metric') == 'auprc':
            metric_key = 'test_auprc'
        else:
            metric_key = 'test_auroc'
        best = max(results, key=lambda r: r.get(metric_key, -1.0))
        print("\n===== 实验汇总 =====")
        for r in results:
            print(f"- {r.get('exp_name')}: AUROC={r.get('test_auroc'):.5f}, AUPRC={r.get('test_auprc'):.5f}, MicroF1={r.get('test_micro_f1'):.5f}, MacroF1={r.get('test_macro_f1'):.5f}, log={r.get('log_dir')}")
        print("\n===== 最优实验（按测试指标打印，仅作参考；选择仍应以验证集 best 保存为准） =====")
        print(f"BEST: {best.get('exp_name')} | AUROC={best.get('test_auroc'):.5f} AUPRC={best.get('test_auprc'):.5f} | log={best.get('log_dir')}")
        return

    # 非自动模式：按命令行参数跑单次
    _resolve_preset_overrides(FLAGS)
    _set_seed(int(getattr(FLAGS, 'seed', 123)))
    dataset_name = FLAGS.dataset.lower()
    if dataset_name == 'amazon':
        # 若未显式指定 Amazon.mat，则自动切换
        if 'amazon' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'Amazon.mat'
        relations = ['net_upu', 'net_usu', 'net_uvu']
        print("使用 Amazon 数据集，关系: net_upu, net_usu, net_uvu")
    elif dataset_name == 'yelpchi':
        if 'yelp' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'YelpChi.mat'
        relations = ['net_rur', 'net_rtr', 'net_rsr']
        print("使用 YelpChi 数据集，关系: net_rur, net_rtr, net_rsr")
    elif dataset_name == 'tfinance':
        if 'tfinance' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'TFinance.mat'
        relations = ['Network']
        print("使用 TFinance 数据集，关系: Network (单关系)")
    elif dataset_name == 'reddit':
        if 'reddit' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'Reddit.mat'
        relations = ['Network']
        print("使用 Reddit 数据集，关系: Network (单关系)")
    elif dataset_name == 'blogcatalog':
        if 'blogcatalog' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'BlogCatalog.mat'
        relations = ['Network']
        print("使用 BlogCatalog 数据集，关系: Network (单关系)")
    elif dataset_name == 'imdb5k':
        if 'imdb5k' not in FLAGS.file_name.lower():
            FLAGS.file_name = 'imdb5k_anomaly.mat'
        relations = ['adj1', 'adj2']
        print("使用 imdb5k 数据集，关系: adj1, adj2")
    else:
        f = FLAGS.file_name.lower()
        if 'amazon' in f:
            relations = ['net_upu', 'net_usu', 'net_uvu']
            print("自动检测：Amazon 数据集")
        elif 'yelpchi' in f or 'yelp' in f:
            relations = ['net_rur', 'net_rtr', 'net_rsr']
            print("自动检测：YelpChi 数据集")
        elif 'tfinance' in f:
            relations = ['Network']
            print("自动检测：TFinance 数据集 (单关系 Network)")
        elif 'reddit' in f:
            relations = ['Network']
            print("自动检测：Reddit 数据集 (单关系 Network)")
        elif 'blogcatalog' in f:
            relations = ['Network']
            print("自动检测：BlogCatalog 数据集 (单关系 Network)")
        elif 'imdb5k' in f:
            relations = ['adj1', 'adj2']
            print("自动检测：imdb5k 数据集")
        else:
            relations = _auto_detect_relations(FLAGS.train_prefix, FLAGS.file_name)
            print(f"自动检测关系: {relations}")
    train_data = load_data_v2(
        prefix=FLAGS.train_prefix,
        file_name=FLAGS.file_name,
        train_size=FLAGS.train_perc,
        relations=relations,
        feature_norm=FLAGS.feature_norm,
        add_self_loops=FLAGS.add_self_loops,
        self_loop_weight=FLAGS.self_loop_weight,
    )
    train(train_data)

if __name__ == '__main__':
    main()
