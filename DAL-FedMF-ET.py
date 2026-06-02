import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
import logging
import time
from sklearn.metrics import mean_absolute_error
from sklearn.cluster import KMeans

BYTES_PER_FLOAT64 = 8.0

# --- TPAManager and BaseModel are unchanged ---
class TPAManager:
    def __init__(self, n_silos, d, n_items, laplace_scale):
        self.n_silos, self.d, self.n_items, self.laplace_scale = n_silos, d, n_items, laplace_scale
        self.silo_noise_seeds, self.aggregated_noise = {}, None

    def generate_and_distribute_seeds(self, epoch, communicating_silos):
        self.silo_noise_seeds[epoch] = {
            silo_id: np.random.randint(0, 2 ** 31 - 1)
            for silo_id in communicating_silos
        }
        return self.silo_noise_seeds[epoch]

    def collect_and_aggregate_noise(self, epoch, communicating_silos):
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


class BaseModel:
    def evaluate_on_test(self, test_df):
        user_indices, item_indices = test_df['user_id'].values, test_df['item_id'].values
        true_ratings = test_df['rating'].values
        predictions = np.clip(np.sum(self.U[user_indices] * self.V[item_indices], axis=1), 0.5, 5)
        if np.isnan(predictions).any() or np.isinf(predictions).any():
            logging.error("Invalid values in predictions. Model may have diverged.")
            return np.inf, np.inf
        rmse = np.sqrt(np.mean((true_ratings - predictions) ** 2))
        mae = mean_absolute_error(true_ratings, predictions)
        return rmse, mae


# --- Secure MF with Hybrid Event-Triggered Mechanism ---
class SecureFedMFWithEventTrigger(BaseModel):
    def __init__(self, R_train, n_users, n_items, d, T, initial_gamma_u, initial_gamma_v, lambda_reg,
                 n_silos=10, user_clustering_method='random', epsilon=1.0, shuffle_seed=42,
                 delta=10, tau_max=5, max_gamma=0.1, clip_threshold=50):
        self.R_train = R_train
        self.n_users, self.n_items = n_users, n_items
        self.d, self.T, self.lambda_reg = d, T, lambda_reg
        self.n_silos = min(n_silos, n_users)
        self.shuffle_seed = shuffle_seed
        self.max_gamma = max_gamma
        self.grad_clip = clip_threshold

        # --- 通过 epsilon 计算 laplace_scale ---
        self.laplace_scale = (2 * self.grad_clip * T) / epsilon

        # --- Event-Triggered Parameters ---
        self.delta = delta
        self.tau_max = tau_max
        self.last_transmitted_gradients = {i: np.zeros((self.n_items, self.d)) for i in range(self.n_silos)}
        self.staleness_counters = {i: 0 for i in range(self.n_silos)}

        # --- BB method related initialization ---
        self.initial_gamma_u, self.initial_gamma_v = initial_gamma_u, initial_gamma_v
        self.U_prev, self.G_U_prev, self.V_prev, self.G_V_prev = None, None, None, None

        self.U = self._initialize_unit_vectors(n_users, d)
        self.V = self._initialize_unit_vectors(n_items, d)
        self.silo_masks, self.silo_user_indices = self._create_silo_masks(user_clustering_method)
        self.tpa = TPAManager(self.n_silos, self.d, self.n_items, self.laplace_scale)

    def _initialize_unit_vectors(self, n_entities, d):
        vectors = np.random.rand(n_entities, d)
        row_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1
        return vectors / row_norms

    def _create_silo_masks(self, method='random'):
        if method == 'kmeans':
            user_vectors = self.R_train.toarray()
            user_norms = np.linalg.norm(user_vectors, axis=1)
            valid_users = user_norms > 0
            if np.sum(valid_users) <= self.n_silos:
                silo_labels = np.array([i % self.n_silos for i in range(self.n_users)])
            else:
                kmeans = KMeans(n_clusters=self.n_silos, random_state=42, n_init=10)
                valid_user_vectors = user_vectors[valid_users]
                silo_labels_valid = kmeans.fit_predict(valid_user_vectors)
                silo_labels = np.full(self.n_users, -1, dtype=int)
                silo_labels[valid_users] = silo_labels_valid
                silo_labels[~valid_users] = np.random.randint(0, self.n_silos, size=np.sum(~valid_users))
        else:
            silo_labels = np.random.randint(0, self.n_silos, size=self.n_users)

        silo_masks, silo_user_indices = [], []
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

    def _compute_silo_gradients(self, silo_id, V_t):
        """仅计算Silo梯度，不更新U（核心优化：消除重复计算）"""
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

    def train(self, test_df_for_epoch_eval):
        self.gamma_v = self.initial_gamma_v
        self.U_prev, self.G_U_prev, self.V_prev, self.G_V_prev = None, None, None, None
        self.last_transmitted_gradients = {i: np.zeros((self.n_items, self.d)) for i in range(self.n_silos)}
        self.staleness_counters = {i: 0 for i in range(self.n_silos)}

        epoch_metrics = []
        cumulative_time = 0
        cumulative_comm_bytes = 0.0

        for t in range(self.T):
            decay_factor = 1.0 / (1.0 + 0.01 * t)
            current_base_gamma_u = self.initial_gamma_u * decay_factor
            current_base_gamma_v = self.initial_gamma_v * decay_factor

            U_t_before_update = self.U.copy()
            V_t_before_update = self.V.copy()

            communicating_silos = []
            current_gradients = {}
            current_nabla_U = {}

            # ========== 合并阶段1和2：单次遍历计算+触发判断+更新 ==========
            silo_start_time = time.time()
            for silo_id in range(self.n_silos):
                # 1. 每个Silo只计算一次梯度 (核心优化点)
                G_silo_clean, nabla_U_F = self._compute_silo_gradients(silo_id, V_t_before_update)

                # 2. 事件触发检查
                diff_norm = np.linalg.norm(G_silo_clean - self.last_transmitted_gradients[silo_id], 'fro')

                if (diff_norm > self.delta) or (self.staleness_counters[silo_id] >= self.tau_max):
                    communicating_silos.append(silo_id)

                    # 3. 触发通信：BB步长更新U (复用 nabla_U_F)
                    silo_mask = self.silo_masks[silo_id]
                    gamma_u_t = current_base_gamma_u
                    if t > 0 and self.U_prev is not None and self.G_U_prev is not None:
                        U_silo_prev = self.U_prev[silo_mask]
                        G_U_silo_prev = self.G_U_prev[silo_mask]
                        s_u = self.U[silo_mask] - U_silo_prev
                        y_u = nabla_U_F - G_U_silo_prev
                        gamma_u_t = self._compute_bb_step_size(s_u, y_u, current_base_gamma_u)

                    self.U[silo_mask] -= gamma_u_t * nabla_U_F

                    # 缓存计算结果，供后续加噪+Shuffle复用
                    current_gradients[silo_id] = G_silo_clean
                    current_nabla_U[silo_id] = nabla_U_F
                    self.last_transmitted_gradients[silo_id] = G_silo_clean.copy()
                    self.staleness_counters[silo_id] = 0
                else:
                    self.staleness_counters[silo_id] += 1

            silo_cpu_time = (time.time() - silo_start_time) / self.n_silos

            G_U_t_full = np.zeros_like(self.U)
            protected_gradients = {}
            inverse_permutations = {}
            gamma_u_list = []
            G_V_t = None
            server_cpu_time = 0

            if communicating_silos:
                # ========== TPA噪声种子分发 ==========
                tpa_start_time = time.time()
                noise_seeds = self.tpa.generate_and_distribute_seeds(t, communicating_silos)
                tpa_gen_time = time.time() - tpa_start_time

                # ========== 加噪 + Shuffle (复用已计算的梯度) ==========
                silo_start1_time = time.time()
                for silo_id in communicating_silos:
                    G_clean = current_gradients[silo_id]
                    nabla_U_F = current_nabla_U[silo_id]
                    silo_mask = self.silo_masks[silo_id]

                    G_U_t_full[silo_mask] = nabla_U_F
                    gamma_u_t = current_base_gamma_u  # 已在上面更新过U，此处仅用于记录
                    gamma_u_list.append(gamma_u_t)

                    # 加噪
                    rs_noise = np.random.RandomState(noise_seeds[silo_id])
                    noise = rs_noise.laplace(0, self.laplace_scale, G_clean.shape)
                    G_silo_noisy = G_clean + noise

                    # Shuffle
                    rs_shuffle = np.random.RandomState(self.shuffle_seed)
                    intra_silo_permutation = rs_shuffle.permutation(self.n_items)
                    G_silo_shuffled = G_silo_noisy[intra_silo_permutation]
                    protected_gradients[silo_id] = G_silo_shuffled
                    inverse_permutations[silo_id] = np.argsort(intra_silo_permutation)

                silo_update1_time = (time.time() - silo_start1_time) / len(communicating_silos)

                # ========== 服务器端聚合 ==========
                server_start_time = time.time()
                G_agg_protected = np.zeros_like(self.V)
                for silo_id in communicating_silos:
                    G_agg_protected += protected_gradients[silo_id]

                self.tpa.collect_and_aggregate_noise(t, communicating_silos)
                aggregated_noise = self.tpa.get_aggregated_noise()
                server_agg_time = time.time() - server_start_time

                # ========== 逆Shuffle + 去噪 + V更新 ==========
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

                grad_v_norm = np.linalg.norm(G_V_t)
                if grad_v_norm > self.grad_clip:
                    G_V_t = G_V_t / grad_v_norm * self.grad_clip

                self.V = V_t_before_update - self.gamma_v * G_V_t
                silo_update2_time = time.time() - silo_start2_time

                silo_cpu_time += silo_update1_time + silo_update2_time
                server_cpu_time = tpa_gen_time + server_agg_time

                # --- Communication Calculation ---
                epoch_upload_bytes = len(communicating_silos) * self.n_items * self.d * BYTES_PER_FLOAT64
                epoch_download_bytes = self.n_silos * self.n_items * self.d * BYTES_PER_FLOAT64
            else:
                server_cpu_time = 0
                self.U_prev, self.G_U_prev = U_t_before_update, G_U_t_full
                epoch_upload_bytes = 0.0
                epoch_download_bytes = 0.0

            cumulative_time += silo_cpu_time + server_cpu_time
            self.U_prev, self.G_U_prev = U_t_before_update, G_U_t_full
            self.V_prev, self.G_V_prev = V_t_before_update, G_V_t

            cumulative_comm_bytes += epoch_upload_bytes + epoch_download_bytes
            epoch_upload_MB = epoch_upload_bytes / (1024 ** 2)
            epoch_download_MB = epoch_download_bytes / (1024 ** 2)
            cumulative_comm_MB = cumulative_comm_bytes / (1024 ** 2)

            rmse, mae = self.evaluate_on_test(test_df_for_epoch_eval)
            avg_gamma_u = np.mean(gamma_u_list) if gamma_u_list else 0
            epoch_metrics.append((
                rmse, mae, cumulative_time, avg_gamma_u, self.gamma_v,
                len(communicating_silos), epoch_upload_MB, epoch_download_MB, cumulative_comm_MB
            ))

        return epoch_metrics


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
            rmses, maes, total, g_u, g_v, n_comm, up_mbs, dl_mbs, cum_comms = zip(*epoch_data)
            epoch_stats.append({
                'epoch': epoch + 1,
                'rmse': np.mean(rmses),
                'rmse_std': np.std(rmses),
                'mae': np.mean(maes),
                'mae_std': np.std(maes),
                'total': np.mean(total),
                'total_std': np.std(total),
                'cum_silos_mean': np.mean(n_comm),
                'epoch_upload_MB': np.mean(up_mbs),
                'epoch_download_MB': np.mean(dl_mbs),
                'cumulative_comm_MB': np.mean(cum_comms),
            })
        return {'epoch_statistics': epoch_stats}

    def save_to_csv(self, filename="cross_validation_results.csv"):
        stats = self.compute_statistics()
        if not stats['epoch_statistics']:
            return pd.DataFrame()
        epoch_df = pd.DataFrame(stats['epoch_statistics'])
        epoch_df.to_csv(f"{filename}", index=False)
        return epoch_df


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

    delta = [50]
    for tho in delta:
        config = {
            'd': 20, 'T': 30, 'lambda_reg': 0.001,
            'initial_gamma_u': 0.05, 'initial_gamma_v': 0.005,
            'n_silos': 10, 'epsilon': 20, 'shuffle_seed': 42,
            'delta': tho, 'tau_max': 5, 'max_gamma': 0.1, 'clip_threshold': 50
        }

        N_SPLITS = 5
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        cv_results = CrossValidationResults()

        for fold, (train_index, test_index) in enumerate(kf.split(ratings_df)):
            logging.info(f"========== FOLD {fold + 1}/{N_SPLITS} ==========")
            train_df, test_df = ratings_df.iloc[train_index], ratings_df.iloc[test_index]
            R_train_fold = csr_matrix(
                (train_df['rating'], (train_df['user_id'], train_df['item_id'])),
                shape=(n_users, n_items))

            model = SecureFedMFWithEventTrigger(
                R_train=R_train_fold, n_users=n_users, n_items=n_items,
                d=config['d'], T=config['T'], lambda_reg=config['lambda_reg'],
                initial_gamma_u=config['initial_gamma_u'], initial_gamma_v=config['initial_gamma_v'],
                n_silos=config['n_silos'], epsilon=config['epsilon'],
                shuffle_seed=config['shuffle_seed'], delta=config['delta'], tau_max=config['tau_max']
            )
            epoch_metrics = model.train(test_df)
            cv_results.add_fold_results(epoch_metrics)

            for epoch, (rmse, mae, total_time, g_u, g_v, n_comm, ep_up, ep_dl, cum_comm) in enumerate(epoch_metrics):
                logging.info(
                    f"  Epoch {epoch + 1}: RMSE={rmse:.4f}, MAE={mae:.4f}, "
                    f"Comm_Silos={n_comm}/{config['n_silos']}, "
                    f"Total_Time={total_time:.4f}s, Gamma_U={g_u:.6f}, Gamma_V={g_v:.6f}, "
                    f"Upload={ep_up:.4f}MB, Download={ep_dl:.4f}MB, CumComm={cum_comm:.4f}MB"
                )

        epoch_df = cv_results.save_to_csv(f"DAL-FedMF-ET_eps{config['epsilon']}.csv")
