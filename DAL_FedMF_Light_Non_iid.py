"""
DAL-FedMF-ET-Topk: 差分隐私联邦矩阵分解 —— 混合事件触发 + Topk 组合通信优化方案
组合策略:
- 事件触发机制 (Event-Triggered): 基于梯度变化阈值δ和陈旧度计数器τ_max, 决定silo是否在当前轮次通信 (时间稀疏性)
- Topk机制: 当silo决定通信时, 仅传输梯度矩阵中绝对值最大的k个元素 (空间稀疏性)
- 差分隐私: 通过TPA机制生成Laplace噪声保护梯度隐私

通信量节省 = 事件触发节省(减少通信轮次) × Topk节省(减少每轮传输量)

数据划分选项:
- random: 随机分配用户 (IID)
- kmeans: 基于评分向量的 KMeans 聚类 (Non-IID)
- dirichlet: 基于 Dirichlet 分布的多项式采样 (Non-IID)
"""

import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
import logging
import time
from sklearn.metrics import mean_absolute_error
from sklearn.cluster import KMeans

BYTES_PER_FLOAT64 = 8.0
BYTES_PER_SPARSE_ELEMENT = 16.0

# ============================================================
# TPA Manager: 可信第三方噪声管理器
# ============================================================
class TPAManager:
    """可信第三方(TPA)噪声管理器, 负责生成和聚合Laplace噪声"""
    def __init__(self, n_silos, d, n_items, laplace_scale):
        self.n_silos = n_silos
        self.d = d
        self.n_items = n_items
        self.laplace_scale = laplace_scale
        self.silo_noise_seeds = {}
        self.aggregated_noise = None

    def generate_and_distribute_seeds(self, epoch, communicating_silos):
        """为通信silo生成噪声种子"""
        self.silo_noise_seeds[epoch] = {
            silo_id: np.random.randint(0, 2 ** 31 - 1)
            for silo_id in communicating_silos
        }
        return self.silo_noise_seeds[epoch]

    def collect_and_aggregate_noise(self, epoch, communicating_silos):
        """收集并聚合所有通信silo的噪声"""
        total_noise = np.zeros((self.n_items, self.d))
        if epoch in self.silo_noise_seeds:
            for silo_id in communicating_silos:
                if silo_id in self.silo_noise_seeds[epoch]:
                    seed = self.silo_noise_seeds[epoch][silo_id]
                    rs = np.random.RandomState(seed)
                    total_noise += rs.laplace(0, self.laplace_scale, (self.n_items, self.d))
        self.aggregated_noise = total_noise

    def get_aggregated_noise(self):
        return self.aggregated_noise


# ============================================================
# BaseModel: 基础模型评估
# ============================================================
class BaseModel:
    """基础模型类, 提供评估方法"""
    def evaluate_on_test(self, test_df):
        user_indices = test_df['user_id'].values
        item_indices = test_df['item_id'].values
        true_ratings = test_df['rating'].values
        predictions = np.clip(np.sum(self.U[user_indices] * self.V[item_indices], axis=1), 0.5, 5)
        if np.isnan(predictions).any() or np.isinf(predictions).any():
            logging.error("Invalid values in predictions. Model may have diverged.")
            return np.inf, np.inf
        rmse = np.sqrt(np.mean((true_ratings - predictions) ** 2))
        mae = mean_absolute_error(true_ratings, predictions)
        return rmse, mae


# ============================================================
# Topk 工具函数
# ============================================================
def apply_topk(gradient, topk_ratio):
    """
    对梯度矩阵施加Topk稀疏化: 仅保留绝对值最大的 k 个元素, 其余置零
    """
    flat = gradient.flatten()
    total_elements = flat.shape[0]
    k = max(1, int(total_elements * topk_ratio))
    abs_flat = np.abs(flat)
    topk_indices = np.argpartition(abs_flat, -k)[-k:]
    sparse_flat = np.zeros_like(flat)
    sparse_flat[topk_indices] = flat[topk_indices]
    sparse_gradient = sparse_flat.reshape(gradient.shape)
    nonzero_count = np.count_nonzero(sparse_gradient)
    return sparse_gradient, k, nonzero_count


# ============================================================
# DAL-FedMF-ET-Topk 主模型
# ============================================================
class DALFedMFETTopk(BaseModel):
    """
    差分隐私联邦矩阵分解 —— 混合事件触发 + Topk 组合优化方案
    """
    def __init__(self, R_train, n_users, n_items, d, T, initial_gamma_u, initial_gamma_v,
                 lambda_reg, n_silos=10, user_clustering_method='random', epsilon=1.0,
                 shuffle_seed=42, delta=10, tau_max=5, max_gamma=0.1, clip_threshold=50,
                 topk_ratio=0.1, dirichlet_alpha=0.5):
        self.R_train = R_train
        self.n_users = n_users
        self.n_items = n_items
        self.d = d
        self.T = T
        self.lambda_reg = lambda_reg
        self.n_silos = min(n_silos, n_users)
        self.shuffle_seed = shuffle_seed
        self.max_gamma = max_gamma
        self.grad_clip = clip_threshold
        self.dirichlet_alpha = dirichlet_alpha  # Dirichlet 分布的超参数

        # 差分隐私参数: Laplace scale = 2C * T / ε
        self.laplace_scale = (2 * self.grad_clip * T) / epsilon

        # 事件触发参数
        self.delta = delta
        self.tau_max = tau_max
        self.last_transmitted_gradients = {i: np.zeros((self.n_items, self.d)) for i in range(self.n_silos)}
        self.staleness_counters = {i: 0 for i in range(self.n_silos)}

        # Topk参数
        self.topk_ratio = topk_ratio

        # BB步长相关初始化
        self.initial_gamma_u = initial_gamma_u
        self.initial_gamma_v = initial_gamma_v
        self.U_prev = None
        self.G_U_prev = None
        self.V_prev = None
        self.G_V_prev = None

        # 模型参数初始化
        self.U = self._initialize_unit_vectors(n_users, d)
        self.V = self._initialize_unit_vectors(n_items, d)
        # 根据指定方法划分 silo
        self.silo_masks, self.silo_user_indices = self._create_silo_masks(user_clustering_method)

        # TPA管理器
        self.tpa = TPAManager(self.n_silos, self.d, self.n_items, self.laplace_scale)

        # 通信量追踪
        self.cumulative_upload_bytes = 0.0
        self.cumulative_download_bytes = 0.0

    def _initialize_unit_vectors(self, n_entities, d):
        vectors = np.random.rand(n_entities, d)
        row_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1
        return vectors / row_norms

    def _create_silo_masks(self, method='random'):
        """
        创建 silo 划分掩码。
        method:
            'random': 随机分配用户 (IID)
            'kmeans': 基于评分向量的 KMeans 聚类 (Non-IID)
            'dirichlet': 基于 Dirichlet 分布分配用户 (Non-IID)
        """
        np.random.seed(self.shuffle_seed)

        if method == 'kmeans':
            # 使用评分向量进行 KMeans 聚类，形成 Non-IID 用户分组
            user_vectors = self.R_train.toarray()
            user_norms = np.linalg.norm(user_vectors, axis=1)
            valid_users = user_norms > 0
            if np.sum(valid_users) <= self.n_silos:
                silo_labels = np.array([i % self.n_silos for i in range(self.n_users)])
            else:
                kmeans = KMeans(n_clusters=self.n_silos, random_state=self.shuffle_seed, n_init=10)
                valid_user_vectors = user_vectors[valid_users]
                silo_labels_valid = kmeans.fit_predict(valid_user_vectors)
                silo_labels = np.full(self.n_users, -1, dtype=int)
                silo_labels[valid_users] = silo_labels_valid
                silo_labels[~valid_users] = np.random.randint(0, self.n_silos, size=np.sum(~valid_users))

        elif method == 'dirichlet':
            # 使用 Dirichlet 分布生成每个用户属于各 silo 的概率向量，然后按概率进行多项式采样
            # 超参数 alpha 越小，分布越倾斜，Non-IID 程度越高
            concentration = [self.dirichlet_alpha] * self.n_silos
            silo_labels = np.zeros(self.n_users, dtype=int)
            for u in range(self.n_users):
                probs = np.random.dirichlet(concentration)
                silo_labels[u] = np.random.choice(self.n_silos, p=probs)

        else:  # 默认随机分配 (IID)
            silo_labels = np.random.randint(0, self.n_silos, size=self.n_users)

        silo_masks = []
        silo_user_indices = []
        for silo_id in range(self.n_silos):
            mask = (silo_labels == silo_id)
            silo_masks.append(mask)
            silo_user_indices.append(np.where(mask)[0])
        return silo_masks, silo_user_indices

    def _compute_bb_step_size(self, s, y, base_gamma):
        s_flat = s.flatten()
        y_flat = y.flatten()
        s_dot_y = np.dot(s_flat, y_flat)
        s_dot_s = np.dot(s_flat, s_flat)
        y_dot_y = np.dot(y_flat, y_flat)
        if s_dot_y <= 1e-12:
            return base_gamma
        bb1 = s_dot_s / s_dot_y
        bb2 = s_dot_y / y_dot_y
        gamma = min(bb1, bb2)
        return np.clip(gamma, 1e-6, self.max_gamma)

    def _silo_compute_gradient(self, silo_id, V_t):
        silo_mask = self.silo_masks[silo_id]
        if np.sum(silo_mask) == 0:
            return np.zeros((self.n_items, self.d)), np.zeros((0, self.d))
        U_silo_t = self.U[silo_mask]
        R_silo = self.R_train[silo_mask].toarray()
        P_silo = (R_silo != 0).astype(float)
        predictions = U_silo_t @ V_t.T
        errors = P_silo * (predictions - R_silo)
        grad_U_loss = errors @ V_t
        nabla_U_F = self.lambda_reg * U_silo_t + grad_U_loss
        G_silo_clean = errors.T @ U_silo_t
        return G_silo_clean, nabla_U_F

    def _silo_compute_and_protect(self, silo_id, V_t, noise_seed, epoch, current_base_gamma_u):
        silo_mask = self.silo_masks[silo_id]
        U_silo_t = self.U[silo_mask]
        R_silo = self.R_train[silo_mask].toarray()
        P_silo = (R_silo != 0).astype(float)
        predictions = U_silo_t @ V_t.T
        errors = P_silo * (predictions - R_silo)
        grad_U_loss = errors @ V_t
        nabla_U_F = self.lambda_reg * U_silo_t + grad_U_loss
        G_silo_clean = errors.T @ U_silo_t

        # --- BB步长更新U ---
        gamma_u_t = current_base_gamma_u
        if epoch > 0 and self.U_prev is not None and self.G_U_prev is not None:
            U_silo_prev = self.U_prev[silo_mask]
            G_U_silo_prev = self.G_U_prev[silo_mask]
            s_u = U_silo_t - U_silo_prev
            y_u = nabla_U_F - G_U_silo_prev
            gamma_u_t = self._compute_bb_step_size(s_u, y_u, current_base_gamma_u)
        self.U[silo_mask] -= gamma_u_t * nabla_U_F

        # --- Topk稀疏化 ---
        G_silo_topk, k, nonzero_count = apply_topk(G_silo_clean, self.topk_ratio)

        # --- 仅对Topk保留的非零位置添加Laplace噪声 ---
        rs_noise = np.random.RandomState(noise_seed)
        noise = rs_noise.laplace(0, self.laplace_scale, G_silo_clean.shape)
        G_silo_noisy = G_silo_topk + noise   # 全矩阵加噪，非Topk位置=0+noise

        # --- Shuffle ---
        rs_shuffle = np.random.RandomState(self.shuffle_seed)
        intra_silo_permutation = rs_shuffle.permutation(self.n_items)
        G_silo_shuffled = G_silo_noisy[intra_silo_permutation]

        return G_silo_shuffled, G_silo_clean, nabla_U_F, gamma_u_t, nonzero_count

    def train(self, test_df_for_epoch_eval):
        self.gamma_v = self.initial_gamma_v
        self.U_prev = None
        self.G_U_prev = None
        self.V_prev = None
        self.G_V_prev = None
        self.last_transmitted_gradients = {i: np.zeros((self.n_items, self.d)) for i in range(self.n_silos)}
        self.staleness_counters = {i: 0 for i in range(self.n_silos)}
        self.cumulative_upload_bytes = 0.0
        self.cumulative_download_bytes = 0.0

        epoch_metrics = []
        cumulative_time = 0
        total_gradient_elements = self.n_items * self.d

        for t in range(self.T):
            decay_factor = 1.0 / (1.0 + 0.01 * t)
            current_base_gamma_u = self.initial_gamma_u * decay_factor
            current_base_gamma_v = self.initial_gamma_v * decay_factor

            U_t_before_update = self.U.copy()
            V_t_before_update = self.V.copy()

            # ========== 阶段1: 事件触发检查 ==========
            communicating_silos = []
            current_gradients = {}
            silo_start0_time = time.time()
            for silo_id in range(self.n_silos):
                g_current, _ = self._silo_compute_gradient(silo_id, V_t_before_update)
                current_gradients[silo_id] = g_current
                diff_norm = np.linalg.norm(g_current - self.last_transmitted_gradients[silo_id], 'fro')
                if (diff_norm > self.delta) or (self.staleness_counters[silo_id] >= self.tau_max):
                    communicating_silos.append(silo_id)
            silo_check_time = (time.time() - silo_start0_time) / self.n_silos

            G_U_t_full = np.zeros_like(self.U)
            protected_gradients = {}
            inverse_permutations = {}
            gamma_u_list = []
            total_nonzero_count = 0

            if communicating_silos:
                # ========== 阶段2: TPA噪声种子分发 ==========
                tpa_start_time = time.time()
                noise_seeds = self.tpa.generate_and_distribute_seeds(t, communicating_silos)
                tpa_gen_time = time.time() - tpa_start_time

                # ========== 阶段3: Silo端计算+Topk+噪声+Shuffle ==========
                silo_start1_time = time.time()
                for silo_id in range(self.n_silos):
                    if silo_id in communicating_silos:
                        G_shuffled, G_clean, nabla_U_F, gamma_u, nonzero_count = \
                            self._silo_compute_and_protect(
                                silo_id, V_t_before_update, noise_seeds[silo_id], t, current_base_gamma_u
                            )
                        protected_gradients[silo_id] = G_shuffled
                        G_U_t_full[self.silo_masks[silo_id]] = nabla_U_F
                        gamma_u_list.append(gamma_u)
                        total_nonzero_count += nonzero_count

                        rs_shuffle = np.random.RandomState(self.shuffle_seed)
                        intra_silo_permutation = rs_shuffle.permutation(self.n_items)
                        inverse_permutations[silo_id] = np.argsort(intra_silo_permutation)

                        self.last_transmitted_gradients[silo_id] = G_clean.copy()
                        self.staleness_counters[silo_id] = 0
                    else:
                        self.staleness_counters[silo_id] += 1
                silo_update1_time = (time.time() - silo_start1_time) / len(communicating_silos)

                # ========== 阶段4: 服务器端聚合 ==========
                server_start_time = time.time()
                G_agg_protected = np.zeros_like(self.V)
                for silo_id in communicating_silos:
                    G_agg_protected += protected_gradients[silo_id]
                self.tpa.collect_and_aggregate_noise(t, communicating_silos)
                aggregated_noise = self.tpa.get_aggregated_noise()
                server_agg_time = time.time() - server_start_time

                # ========== 阶段5: 逆Shuffle + 去噪 + V更新 ==========
                silo_start2_time = time.time()
                any_silo_id = next(iter(communicating_silos))
                inv_perm = inverse_permutations[any_silo_id]
                G_agg_unshuffled = G_agg_protected[inv_perm]
                G_V_clean = G_agg_unshuffled - aggregated_noise
                G_V_t = self.lambda_reg * V_t_before_update + G_V_clean

                if t > 0 and self.V_prev is not None and self.G_V_prev is not None:
                    s_v = V_t_before_update - self.V_prev
                    y_v = G_V_t - self.G_V_prev
                    self.gamma_v = self._compute_bb_step_size(s_v, y_v, current_base_gamma_v)

                # 梯度裁剪
                grad_v_norm = np.linalg.norm(G_V_t)
                if grad_v_norm > self.grad_clip:
                    G_V_t = G_V_t / grad_v_norm * self.grad_clip

                self.V = V_t_before_update - self.gamma_v * G_V_t
                silo_update2_time = time.time() - silo_start2_time

                silo_cpu_time = silo_check_time + silo_update1_time + silo_update2_time
                server_cpu_time = tpa_gen_time + server_agg_time
                cumulative_time += silo_cpu_time + server_cpu_time

                self.U_prev = U_t_before_update
                self.G_U_prev = G_U_t_full
                self.V_prev = V_t_before_update
                self.G_V_prev = G_V_t

                # ========== 通信量统计 ==========
                epoch_upload_bytes = total_nonzero_count * BYTES_PER_SPARSE_ELEMENT
                epoch_download_bytes = self.n_silos * self.n_items * self.d * BYTES_PER_FLOAT64
            else:
                for silo_id in range(self.n_silos):
                    self.staleness_counters[silo_id] += 1
                silo_cpu_time = silo_check_time
                server_cpu_time = 0
                cumulative_time += silo_cpu_time + server_cpu_time
                self.U_prev = U_t_before_update
                self.G_U_prev = G_U_t_full

                epoch_upload_bytes = 0
                epoch_download_bytes = 0

            # 累计通信量
            self.cumulative_upload_bytes += epoch_upload_bytes
            self.cumulative_download_bytes += epoch_download_bytes

            epoch_upload_MB = epoch_upload_bytes / (1024 ** 2)
            epoch_download_MB = epoch_download_bytes / (1024 ** 2)
            cumulative_comm_MB = (self.cumulative_upload_bytes + self.cumulative_download_bytes) / (1024 ** 2)

            # ========== 评估并实时打印 ==========
            rmse, mae = self.evaluate_on_test(test_df_for_epoch_eval)
            # 实时打印每轮结果（只输出 RMSE 和 MAE）
            print(f"Epoch {t+1:3d} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")

            avg_gamma_u = np.mean(gamma_u_list) if gamma_u_list else 0

            epoch_metrics.append((
                rmse, mae, cumulative_time, server_cpu_time, silo_cpu_time,
                avg_gamma_u, self.gamma_v, len(communicating_silos),
                total_nonzero_count, total_gradient_elements,
                epoch_upload_MB, epoch_download_MB, cumulative_comm_MB
            ))

        return epoch_metrics


# ============================================================
# 交叉验证结果管理 (保留CSV保存功能)
# ============================================================
class CrossValidationResults:
    def __init__(self):
        self.all_epoch_metrics = []

    def add_fold_results(self, epoch_metrics):
        self.all_epoch_metrics.append(epoch_metrics)

    def compute_statistics(self):
        max_epochs = max(len(m) for m in self.all_epoch_metrics) if self.all_epoch_metrics else 0
        epoch_stats = []
        for epoch in range(max_epochs):
            epoch_data = [m[epoch] for m in self.all_epoch_metrics if epoch < len(m)]
            if not epoch_data:
                continue
            rmses, maes, totals, srvs, sils, gus, gvs, n_comms, nz_cnts, total_elems, \
                up_mbs, dl_mbs, cum_comms = zip(*epoch_data)

            epoch_stats.append({
                'epoch': epoch + 1,
                'rmse': np.mean(rmses),
                'rmse_std': np.std(rmses),
                'mae': np.mean(maes),
                'mae_std': np.std(maes),
                'total_time': np.mean(totals),
                'total_std': np.std(totals),
                'epoch_upload_MB': np.mean(up_mbs),
                'epoch_download_MB': np.mean(dl_mbs),
                'cumulative_comm_MB': np.mean(cum_comms),
                'comm_silos_mean': np.mean(n_comms),
            })
        return {'epoch_statistics': epoch_stats}

    def save_to_csv(self, filename="DAL_FedMF_ET_Topk_results.csv"):
        stats = self.compute_statistics()
        if not stats['epoch_statistics']:
            return pd.DataFrame()
        epoch_df = pd.DataFrame(stats['epoch_statistics'])
        epoch_df.to_csv(filename, index=False)
        return epoch_df


# ============================================================
# 主程序入口 (支持 random/kmeans/dirichlet 三种划分)
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    try:
        file_path = "D:/Python Project/my paper/DAL-FedMF/data/pre-filmtrust.csv"
        ratings_df = pd.read_csv(file_path, sep=',', engine='python')
    except FileNotFoundError:
        logging.error(f"Dataset file not found at {file_path}. Please check the path.")
        exit()

    n_users = ratings_df['user_id'].nunique()
    n_items = ratings_df['item_id'].nunique()

    # 可选划分方法: 'random' (IID), 'kmeans' (Non-IID), 'dirichlet' (Non-IID)
    clustering_method = 'dirichlet'   # 修改此处以选择不同划分方式
    dirichlet_alpha = 0.1            # Dirichlet 浓度参数，越小分配越倾斜
    delta_list = [50]
    topk_ratio_list = [0.1]

    for tho in delta_list:
        for topk_r in topk_ratio_list:
            config = {
                'd': 20,
                'T': 30,
                'lambda_reg': 0.001,
                'initial_gamma_u': 0.01,
                'initial_gamma_v': 0.005,
                'n_silos': 10,
                'epsilon': 0.5,
                'shuffle_seed': 42,
                'delta': tho,
                'tau_max': 5,
                'max_gamma': 0.1,
                'clip_threshold': 50,
                'topk_ratio': topk_r,
                'user_clustering_method': clustering_method,
                'dirichlet_alpha': dirichlet_alpha if clustering_method == 'dirichlet' else None
            }

            N_SPLITS = 5
            kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
            cv_results = CrossValidationResults()

            for fold, (train_index, test_index) in enumerate(kf.split(ratings_df)):
                print(f"\n========== FOLD {fold + 1}/{N_SPLITS} | method={clustering_method}, delta={tho}, topk_ratio={topk_r} ==========")
                train_df = ratings_df.iloc[train_index]
                test_df = ratings_df.iloc[test_index]
                R_train_fold = csr_matrix(
                    (train_df['rating'], (train_df['user_id'], train_df['item_id'])),
                    shape=(n_users, n_items)
                )

                model = DALFedMFETTopk(
                    R_train=R_train_fold,
                    n_users=n_users,
                    n_items=n_items,
                    d=config['d'],
                    T=config['T'],
                    lambda_reg=config['lambda_reg'],
                    initial_gamma_u=config['initial_gamma_u'],
                    initial_gamma_v=config['initial_gamma_v'],
                    n_silos=config['n_silos'],
                    epsilon=config['epsilon'],
                    shuffle_seed=config['shuffle_seed'],
                    delta=config['delta'],
                    tau_max=config['tau_max'],
                    topk_ratio=config['topk_ratio'],
                    user_clustering_method=config['user_clustering_method'],
                    dirichlet_alpha=config['dirichlet_alpha'] if config['dirichlet_alpha'] is not None else 0.5
                )
                epoch_metrics = model.train(test_df)
                cv_results.add_fold_results(epoch_metrics)

            # 保存 CSV，文件名包含划分方法信息
            output_filename = f"DAL_FedMF_Light_Noniid_alpha{dirichlet_alpha}.csv"
            epoch_df = cv_results.save_to_csv(output_filename)
            print(f"\nResults saved to {output_filename}")