import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
import logging
import time
from sklearn.metrics import mean_absolute_error
from sklearn.cluster import KMeans

# ==============================================================================
# (U和V的更新均使用了BB方法的自适应性学习率，没有混合事件触发机制)
# ==============================================================================

class TPAManager:
    # (This class remains unchanged)
    def __init__(self, n_silos, d, n_items, laplace_scale):
        self.n_silos, self.d, self.n_items, self.laplace_scale = n_silos, d, n_items, laplace_scale
        self.silo_noise_seeds, self.aggregated_noise = {}, None

    def generate_and_distribute_seeds(self, epoch):
        self.silo_noise_seeds[epoch] = {
            silo_id: np.random.randint(0, 2 ** 31 - 1) for silo_id in range(self.n_silos)
        }
        return self.silo_noise_seeds[epoch]

    def collect_and_aggregate_noise(self, epoch):
        total_noise = np.zeros((self.n_items, self.d))
        for silo_id in range(self.n_silos):
            seed = self.silo_noise_seeds[epoch][silo_id]
            rs = np.random.RandomState(seed)
            total_noise += rs.laplace(0, self.laplace_scale, (self.n_items, self.d))
        self.aggregated_noise = total_noise

    def get_aggregated_noise(self):
        return self.aggregated_noise

class BaseModel:
    # (This class remains unchanged)
    def evaluate_on_test(self, test_df):
        user_indices, item_indices = test_df['user_id'].values, test_df['item_id'].values
        true_ratings = test_df['rating'].values
        predictions = np.clip(np.sum(self.U[user_indices] * self.V[item_indices], axis=1), 1, 5.0)
        if np.isnan(predictions).any() or np.isinf(predictions).any():
            logging.error("Invalid values in predictions. Model may have diverged.")
            return np.inf, np.inf
        rmse = np.sqrt(np.mean((true_ratings - predictions) ** 2))
        mae = mean_absolute_error(true_ratings, predictions)
        return rmse, mae

# --- Secure MF with Dual BB Adaptive Learning Rates ---
class SecureFedMFWithDualBB(BaseModel):
    def __init__(self, R_train, n_users, n_items, d, T, initial_gamma_u, initial_gamma_v, lambda_reg, n_silos=10, user_clustering_method='random', epsilon=1.0, shuffle_seed=42, grad_clip=1.0, max_gamma=0.1):
        self.R_train = R_train
        self.n_users, self.n_items = n_users, n_items
        self.d, self.T, self.lambda_reg = d, T, lambda_reg
        self.n_silos = min(n_silos, n_users)
        self.shuffle_seed = shuffle_seed
        self.grad_clip = grad_clip
        self.max_gamma = max_gamma

        # --- 通过 epsilon 计算 laplace_scale ---
        # 公式: Laplace scale = Δf / (ε/T) = 2C * T / ε
        self.laplace_scale = (2 * self.grad_clip * T) / epsilon

        # --- BB method related initialization ---
        self.initial_gamma_u = initial_gamma_u
        self.initial_gamma_v = initial_gamma_v
        self.gamma_v = self.initial_gamma_v  # Current learning rate for V
        # State storage for BB calculations
        self.U_prev, self.G_U_prev = None, None
        self.V_prev, self.G_V_prev = None, None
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
        # (This method is unchanged)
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
        else:  # random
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
        # 两种BB步长
        bb1 = s_dot_s / s_dot_y
        bb2 = s_dot_y / y_dot_y
        # 选择更保守的步长
        gamma = min(bb1, bb2)
        return np.clip(gamma, 1e-6, self.max_gamma)

    def _silo_computation_and_protection(self, silo_id, V_t, noise_seed, epoch, current_base_gamma_u):
        silo_mask = self.silo_masks[silo_id]
        if np.sum(silo_mask) == 0:
            return np.zeros_like(V_t), None, self.initial_gamma_u
        # --- Gradient Calculation ---
        U_silo_t = self.U[silo_mask]
        R_silo = self.R_train[silo_mask].toarray()
        P_silo = (R_silo != 0).astype(float)
        predictions = U_silo_t @ V_t.T
        errors = P_silo * (predictions - R_silo)
        grad_U_loss = errors @ V_t
        nabla_U_F = self.lambda_reg * U_silo_t + grad_U_loss
        G_silo = errors.T @ U_silo_t
        # --- BB Learning Rate for U ---
        gamma_u_t = current_base_gamma_u
        if epoch > 0 and self.U_prev is not None and self.G_U_prev is not None:
            U_silo_prev = self.U_prev[silo_mask]
            G_U_silo_prev = self.G_U_prev[silo_mask]
            s_u = U_silo_t - U_silo_prev
            y_u = nabla_U_F - G_U_silo_prev
            gamma_u_t = self._compute_bb_step_size(s_u, y_u, current_base_gamma_u)
        # --- Update Local U ---
        self.U[silo_mask] -= gamma_u_t * nabla_U_F
        # --- Privacy Protection for G_silo ---
        rs_noise = np.random.RandomState(noise_seed)
        noise = rs_noise.laplace(0, self.laplace_scale, G_silo.shape)
        G_silo_noisy = G_silo + noise
        rs_shuffle = np.random.RandomState(self.shuffle_seed)
        n_items, _ = G_silo_noisy.shape
        intra_silo_permutation = rs_shuffle.permutation(n_items)
        G_silo_shuffled = G_silo_noisy[intra_silo_permutation]
        inverse_intra_silo_permutation = np.argsort(intra_silo_permutation)
        return G_silo_shuffled, inverse_intra_silo_permutation, nabla_U_F, gamma_u_t

    def train(self, test_df_for_epoch_eval):
        # Reset state for multiple train calls
        self.gamma_v = self.initial_gamma_v
        self.U_prev, self.G_U_prev, self.V_prev, self.G_V_prev = None, None, None, None
        epoch_metrics = []
        cumulative_time = 0
        for t in range(self.T):
            # 学习率衰减
            decay_factor = 1.0 / (1.0 + 0.01 * t)
            current_base_gamma_u = self.initial_gamma_u * decay_factor
            current_base_gamma_v = self.initial_gamma_v * decay_factor
            # Store state at the beginning of the epoch
            U_t_before_update = self.U.copy()
            V_t_before_update = self.V.copy()
            # --- Silo Operations ---
            G_U_t_full = np.zeros_like(self.U)
            protected_gradients, inverse_permutations = {}, {}
            gamma_u_list = []
            tpa_start_time = time.time()
            noise_seeds = self.tpa.generate_and_distribute_seeds(t)
            tpa_gen_time = time.time() - tpa_start_time
            silo_start1_time = time.time()
            for silo_id in range(self.n_silos):
                G_shuffled, inv_perm, nabla_U_F, gamma_u = self._silo_computation_and_protection(
                    silo_id, V_t_before_update, noise_seeds[silo_id], t, current_base_gamma_u)
                protected_gradients[silo_id] = G_shuffled
                inverse_permutations[silo_id] = inv_perm
                if np.sum(self.silo_masks[silo_id]) > 0:
                    G_U_t_full[self.silo_masks[silo_id]] = nabla_U_F
                    gamma_u_list.append(gamma_u)
            silo_update1_time = (time.time() - silo_start1_time) / self.n_silos if self.n_silos > 0 else 0
            # --- Server Operations ---
            server_start_time = time.time()
            inter_silo_permutation = np.random.permutation(list(protected_gradients.keys()))
            G_agg_protected = np.zeros_like(self.V)
            for silo_id in inter_silo_permutation:
                G_agg_protected += protected_gradients[silo_id]
            self.tpa.collect_and_aggregate_noise(t)
            aggregated_noise = self.tpa.get_aggregated_noise()
            server_agg_time = time.time() - server_start_time
            silo_start2_time = time.time()
            any_silo_id = next(iter(inverse_permutations.keys()), None)
            if any_silo_id is None:
                continue
            inv_perm = inverse_permutations[any_silo_id]
            G_agg_unshuffled = G_agg_protected[inv_perm]
            G_V_clean = G_agg_unshuffled - aggregated_noise
            G_V_t = self.lambda_reg * V_t_before_update + G_V_clean
            if t > 0 and self.V_prev is not None and self.G_V_prev is not None:
                s_v = V_t_before_update - self.V_prev
                y_v = G_V_t - self.G_V_prev
                self.gamma_v = self._compute_bb_step_size(s_v, y_v, current_base_gamma_v)

            # --- Gradient Clipping (Ciao不需要，filmtrust和ml10m需要)---
            grad_v_norm = np.linalg.norm(G_V_t)
            if grad_v_norm > self.grad_clip:
                G_V_t = G_V_t / grad_v_norm * self.grad_clip  # V的梯度裁剪

            # --- Update Global V ---
            self.V = V_t_before_update - self.gamma_v * G_V_t
            silo_update2_time = time.time() - silo_start2_time
            # --- Update State for Next Epoch ---
            self.U_prev = U_t_before_update
            self.G_U_prev = G_U_t_full
            self.V_prev = V_t_before_update
            self.G_V_prev = G_V_t
            # --- Evaluation ---
            silo_cpu_time = silo_update1_time + silo_update2_time
            server_cpu_time = tpa_gen_time + server_agg_time
            epoch_total_time = server_cpu_time + silo_cpu_time
            cumulative_time += epoch_total_time
            rmse, mae = self.evaluate_on_test(test_df_for_epoch_eval)
            avg_gamma_u = np.mean(gamma_u_list) if gamma_u_list else self.initial_gamma_u
            epoch_metrics.append(
                (rmse, mae, cumulative_time, server_cpu_time, silo_cpu_time, avg_gamma_u, self.gamma_v))
            logging.info(f"Epoch {t + 1}/{self.T} -> RMSE: {rmse:.4f}, MAE: {mae:.4f}, Time: {cumulative_time:.4f}s")
            if np.isinf(rmse) or np.isnan(rmse):
                logging.error("Training diverged. Stopping early.")
                break
        return epoch_metrics

class CrossValidationResults:
    # (This class is updated to handle two gammas)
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
            rmses, maes, total_times, server_times, silo_times, gammas_u, gammas_v = zip(*epoch_data)
            epoch_stats.append({
                'epoch': epoch + 1,
                'rmse': np.mean(rmses),
                'rmse_std': np.std(rmses),
                'mae': np.mean(maes),
                'mae_std': np.std(maes),
                'total': np.mean(total_times),
                'total_std': np.std(total_times),
                'server': np.mean(server_times),
                'server_std': np.std(server_times),
                'silo': np.mean(silo_times),
                'silo_std': np.std(silo_times)
            })
        return {'epoch_statistics': epoch_stats}

    def save_to_csv(self, filename="cross_validation_results.csv"):
        stats = self.compute_statistics()
        if not stats['epoch_statistics']:
            logging.warning("No data to save.")
            return pd.DataFrame()
        epoch_df = pd.DataFrame(stats['epoch_statistics'])
        epoch_df.to_csv(f"{filename}", index=False)
        return epoch_df

# --- 主执行脚本 ---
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

    # --- Set Hyperparameters ---
    config = {
        'd': 20,
        'T': 30,
        'lambda_reg': 0.001,
        'initial_gamma_u': 0.01,  # Initial learning rate for U
        'initial_gamma_v': 0.005,  # Initial learning rate for V
        'n_silos': 10,
        'epsilon': 20,           # 隐私参数 epsilon
        'shuffle_seed': 42,
        'grad_clip': 50,
        'max_gamma': 0.1
    }

    N_SPLITS = 5
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    cv_results_secure_bb = CrossValidationResults()

    for fold, (train_index, test_index) in enumerate(kf.split(ratings_df)):
        logging.info(f"========== FOLD {fold + 1}/{N_SPLITS} ==========")
        train_df, test_df = ratings_df.iloc[train_index], ratings_df.iloc[test_index]
        R_train_fold = csr_matrix((train_df['rating'], (train_df['user_id'], train_df['item_id'])), shape=(n_users, n_items))

        model_secure_bb = SecureFedMFWithDualBB(
            R_train=R_train_fold,
            n_users=n_users,
            n_items=n_items,
            d=config['d'],
            T=config['T'],
            initial_gamma_u=config['initial_gamma_u'],
            initial_gamma_v=config['initial_gamma_v'],
            lambda_reg=config['lambda_reg'],
            n_silos=config['n_silos'],
            epsilon=config['epsilon'],  # 修改：传入 epsilon 而不是 laplace_scale
            shuffle_seed=config['shuffle_seed'],
            grad_clip=config['grad_clip'],
            max_gamma=config['max_gamma']
        )
        epoch_metrics = model_secure_bb.train(test_df)
        cv_results_secure_bb.add_fold_results(epoch_metrics)

    epoch_df_secure = cv_results_secure_bb.save_to_csv(f"DAL-FedMF-Base_{config['epsilon']}.csv")
