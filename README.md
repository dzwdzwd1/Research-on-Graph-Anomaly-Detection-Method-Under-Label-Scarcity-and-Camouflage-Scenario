
## 环境配置

```bash
cd algorithms/GraphConsis
conda create -n graphconsis python=3.9 -y
conda activate graphconsis
pip install -r requirements.txt
```

依赖：`torch`、`numpy`、`scipy`、`scikit-learn`、`networkx` 等（见 `requirements.txt`）。

---

## 数据准备

将 `.mat` 数据集放到 `--train_prefix` 指定目录（默认 `../../dataset/`），例如：

| 数据集 | 文件名示例 | 关系键 |
|--------|------------|--------|
| YelpChi | `YelpChi.mat` | `net_rur`, `net_rtr`, `net_rsr` |
| Amazon | `Amazon.mat` | `net_upu`, `net_usu`, `net_uvu` |
| TFinance / Reddit / BlogCatalog | `TFinance.mat` 等 | `Network`（单关系） |
| imdb5k | `imdb5k_anomaly.mat` | `adj1`, `adj2` |

`.mat` 中通常包含：

- 方阵邻接矩阵（每种关系一个）
- `features` / `Attributes`：节点特征
- `label` / `Label`：节点标签（0=正常，1=欺诈/异常）


---

## 快速开始

### 1. 默认训练（YelpChi 预设）

无参数运行会使用 `supervised_train.py` 内置的 `DEFAULT_EXPERIMENTS`（默认 `preset=yelpchi_strong`）：

```bash
python supervised_train.py
```

### 2. 显式指定数据集与半监督设置

```bash
python supervised_train.py \
  --train_prefix ../../dataset/ \
  --file_name YelpChi.mat \
  --dataset yelpchi \
  --model graphsage_mean \
  --epochs 10 \
  --batch_size 512 \
  --labeled_train_normal 80 \
  --labeled_train_anomaly 20 \
  --lambda_intra 0.1 \
  --lambda_inter 0.1 \
  --enable_augmentation True \
  --gpu 0
```


## 方法概览

### 1. 多关系编码与分类

对每个关系分别做 GraphSAGE 式邻居采样与聚合，得到关系视图嵌入；与可学习关系向量拼接后经注意力加权，再用 `importance_attn_logits`（softmax）融合多关系表示，经线性层 `node_pred` 输出二分类 logits。

**测试阶段欺诈判定**：`softmax` 后取 `argmax==1` 为欺诈类；排序指标（AUROC/AUPRC）使用 `preds[:, 1]` 作为异常分数。

### 2. 训练损失

| 项 | 作用 | 默认权重 |
|----|------|----------|
| 监督交叉熵 | 仅有 `label_mask==1` 的训练节点 | 1.0 |
| 关系内对比 `lambda_intra` | 原图视图 vs 增强视图，InfoNCE | 0.1 |
| 关系间对比 `lambda_inter` | 正常节点跨关系更一致，异常更不一致 | 0.1 |
| L2 `weight_decay` | 参数正则 | 0.0 |

关系间对比的统计动机与参数建议见 `CONTRAST_LEARNING_STRATEGY.md`。

### 3. 图增强与 suspected 节点

训练时 `GraphAugmentationManager` 根据**当前 batch 模型预测**更新全局状态：

- **有标签节点**：用真实标签设 `anchor_normal` / `anchor_anomaly`
- **无标签节点**：若 `argmax=欺诈` 且 `0.6 < max(softmax) ≤ θ_high`（`θ_high` 随 epoch 从 0.8→0.95），标为 `suspected`

`suspected` 用于引导删边强度、增边候选等；**不参与测试集最终标签输出**。

增强邻接在训练循环中周期性构造（`aug_adj_update_freq`），并传入 `model(..., adj_list_override=...)`。

### 4. 半监督设置

- 默认：训练集中 **80 个正常 + 20 个异常** 有标签（`--labeled_train_normal` / `--labeled_train_anomaly`）
- 其余训练节点 `label_mask=0`，仍参与前向与关系内对比；监督 CE 与关系间对比仅对有标签节点计算
- 若未指定分层数量，可用 `--train_label_rate` 按比例随机选有标签节点

验证/测试节点在评估时 `label_mask` 为全 1。

---

## 常用命令行参数

### 数据与划分

| 参数 | 说明 | 默认 |
|------|------|------|
| `--train_prefix` | 数据目录 | `../../dataset/` |
| `--file_name` | `.mat` 文件名 | `YelpChi.mat` |
| `--feature_norm` | 特征归一化：none/standard/minmax/l2row | `standard` |
| `--add_self_loops` | 是否加自环 | `True` |

### 模型与训练

| 参数 | 说明 | 默认 |
|------|------|------|
| `--model` | `graphsage_mean`  |
| `--dim_1` / `--dim_2` | 隐藏层维度 | `128` |
| `--samples_1` / `--samples_2` | 各层邻居采样数 | `25` / `10` |
| `--learning_rate` | 学习率 | `0.007` |
| `--epochs` | 训练轮数 | `10` |
| `--batch_size` | batch 大小 | `512` |
| `--dropout` | Dropout | `0.0` |
| `--select_metric` | 保存最佳模型指标：auprc/auroc/macro_f1 | `auprc` |

### 对比学习与增强

| 参数 | 说明 | 默认 |
|------|------|------|
| `--lambda_intra` | 关系内对比权重 | `0.1` |
| `--lambda_inter` | 关系间对比权重 | `0.1` |
| `--contrast_temperature` | InfoNCE 温度 | `0.07` |
| `--phi_normal` / `--phi_anomaly` | 关系间距离阈值 | `0.1` / `0.15` |
| `--enable_augmentation` | 是否启用图增强 | `True` |
| `--enable_edge_addition` | 是否对 suspected 增边 | `True` |
| `--adversarial_augmentation` | 对抗式删边调整 | `True` |
| `--aug_adj_update_freq` | 邻接增强更新频率（iter） | `5` |
| `--aug_state_update_freq` | suspected/锚点更新频率（iter） | `3` |

### 超参扫描（实验用）

- `--lr_sweep`：扫描学习率
- `--lambda_intra_sweep` / `--lambda_inter_sweep`：扫描对比损失权重
- `--hidden_dim_sweep`：扫描隐藏层维度
- `--run_experiments`：按 `DEFAULT_EXPERIMENTS` 批量跑实验

完整参数列表：

```bash
python supervised_train.py --help
```

---

## 输出与日志

训练会在 `base_log_dir` 下创建带时间戳/后缀的子目录，典型内容包括：

- `training.log`：控制台镜像日志（`--log_to_file True`）
- `best_model.ckpt`：验证集最优模型（按 `--select_metric`）
- `node_anomaly_scores.npy`：可选全节点异常分数

训练结束会打印测试集 **Micro/Macro F1、AUROC、AUPRC** 及耗时等汇总。

---

