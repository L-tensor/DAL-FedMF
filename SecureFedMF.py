import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
import logging
import time
from sklearn.metrics import mean_absolute_error
from sklearn.cluster import KMeans
import gmpy2
from gmpy2 import mpz

BYTES_PER_FLOAT64 = 8.0


# ==============================================================================
# SECTION 1: PAILLIER HOMOMORPHIC ENCRYPTION SCHEME
# ==============================================================================
class Paillier:
    """ Paillier Homomorphic Encryption scheme accelerated with gmpy2. """

    def __init__(self, key_length=2048):
        p = self._get_prime(key_length // 2)
        q = self._get_prime(key_length // 2)
        self.n = p * q
        self.n_squared = self.n * self.n
        self.g = self.n + 1
        self.lambda_ = (p - 1) * (q - 1)
        self.mu = gmpy2.invert(self.lambda_, self.n)

    def _get_prime(self, bit_length):
        state = gmpy2.random_state()
        while True:
            p = gmpy2.mpz_urandomb(state, bit_length)
            p = gmpy2.bit_set(p, bit_length - 1)
            p = gmpy2.bit_set(p, 0)
            if gmpy2.is_prime(p):
                return p

    def encrypt(self, plaintext_val):
        r = gmpy2.mpz_urandomb(gmpy2.random_state(), self.n.bit_length())
        while gmpy2.gcd(r, self.n) != 1:
            r = gmpy2.mpz_urandomb(gmpy2.random_state(), self.n.bit_length())
        c = (gmpy2.powmod(self.g, plaintext_val, self.n_squared) * gmpy2.powmod(r, self.n,
                                                                                self.n_squared)) % self.n_squared
        return c

    def decrypt(self, ciphertext_val):
        l_val = (gmpy2.powmod(ciphertext_val, self.lambda_, self.n_squared) - 1) // self.n
        m = (l_val * self.mu) % self.n
        return m

    def homomorphic_add(self, ciphertext1, ciphertext2):
        return (ciphertext1 * ciphertext2) % self.n_squared


class Encoder:
    """ Encodes floating-point and negative numbers into integers for Paillier. """

    def __init__(self, precision=1e6):
        self.precision = precision

    def encode(self, number):
        return mpz(int(number * self.precision))


class PaillierPacker:
    """ Encapsulates the logic for packing a vector of integers into a single large integer. """

    def __init__(self, key_length, item_bit_size, n_slots):
        self.base = 2 ** item_bit_size
        self.n_slots = n_slots
        self.item_bit_size = item_bit_size
        packed_bit_size = n_slots * item_bit_size
        if packed_bit_size >= key_length:
            raise ValueError(
                f"Cannot pack {n_slots} items of size {item_bit_size} bits. "
                f"Total size {packed_bit_size} exceeds key length {key_length}."
            )

    def pack(self, vector):
        if len(vector) > self.n_slots:
            raise ValueError(f"Vector length {len(vector)} exceeds n_slots {self.n_slots}.")
        packed_int = mpz(0)
        for i, item in enumerate(vector):
            item_mpz = mpz(item)
            packed_int += item_mpz * (self.base ** i)
        return packed_int

    def unpack(self, packed_int):
        unpacked_vector = []
        temp_packed = mpz(packed_int)
        for _ in range(self.n_slots):
            item = temp_packed % self.base
            if item >= self.base // 2:
                item -= self.base
            unpacked_vector.append(item)
            temp_packed //= self.base
        return unpacked_vector


# ==============================================================================
# SECTION 2: BASE MODEL AND SECURE FEDERATED MATRIX FACTORIZATION MODEL
# ==============================================================================
class BaseModel:
    def evaluate_on_test(self, test_df):
        if test_df.empty:
            return np.inf, np.inf
        user_indices = test_df['user_id'].values
        item_indices = test_df['item_id'].values
        true_ratings = test_df['rating'].values
        predictions = np.sum(self.U[user_indices] * self.V[item_indices], axis=1)
        predictions = np.clip(predictions, 1, 5.0)
        if np.isnan(predictions).any() or np.isinf(predictions).any():
            logging.error("Invalid values in predictions.")
            return np.inf, np.inf
        rmse = np.sqrt(np.mean((true_ratings - predictions) ** 2))
        mae = mean_absolute_error(true_ratings, predictions)
        return rmse, mae


class EncryptedFedMF(BaseModel):
    """ Secure FedMF using Paillier Packing with convergence fixes. """

    def __init__(self, R_train, n_users, n_items, d, T, gamma, lambda_reg, n_silos=10, user_clustering_method='random',
                 key_length=2048, clip_threshold=50.0, max_user_grad=10.0):
        self.R_train = R_train
        self.n_users, self.n_items = n_users, n_items
        self.d, self.T, self.gamma, self.lambda_reg = d, T, gamma, lambda_reg
        self.n_silos = min(n_silos, n_users)
        self.key_length = key_length
        self.clip_threshold = clip_threshold
        self.max_user_grad = max_user_grad

        self.U = self._initialize_unit_vectors(n_users, d)
        self.V = self._initialize_unit_vectors(n_items, d)
        self.crypto = Paillier(key_length)
        self.encoder = Encoder()

        item_bit_size = 24
        self.packer = PaillierPacker(key_length, item_bit_size, n_slots=d)

        # 只保留对原生类型安全的 vectorize
        self.vec_encode = np.vectorize(self.encoder.encode, otypes=[object])
        self.vec_encrypt = np.vectorize(self.crypto.encrypt, otypes=[object])
        self.vec_decrypt = np.vectorize(self.crypto.decrypt, otypes=[object])
        self.vec_homomorphic_add = np.vectorize(self.crypto.homomorphic_add, otypes=[object])

        self.silo_masks, self.silo_user_indices = self._create_silo_masks(user_clustering_method)

    def _initialize_unit_vectors(self, n_entities, d):
        vectors = np.random.rand(n_entities, d)
        row_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1
        return vectors / row_norms

    def _create_silo_masks(self, method='kmeans'):
        if method == 'kmeans':
            user_vectors = self.R_train.toarray()
            user_norms = np.linalg.norm(user_vectors, axis=1)
            valid_users = user_norms > 0
            if np.sum(valid_users) <= self.n_silos:
                silo_labels = np.array([i % self.n_silos for i in range(self.n_users)])
            else:
                kmeans = KMeans(n_clusters=self.n_silos, random_state=42, n_init=10)
                silo_labels_valid = kmeans.fit_predict(user_vectors[valid_users])
                silo_labels = np.full(self.n_users, -1, dtype=int)
                silo_labels[valid_users] = silo_labels_valid
                silo_labels[~valid_users] = np.random.randint(0, self.n_silos, size=np.sum(~valid_users))
        else:
            silo_labels = np.random.randint(0, self.n_silos, size=self.n_users)

        silo_masks = [(silo_labels == i) for i in range(self.n_silos)]
        silo_user_indices = [np.where(mask)[0] for mask in silo_masks]
        return silo_masks, silo_user_indices

    def _silo_computation_and_batched_encryption(self, silo_id, V_t, current_gamma):
        silo_mask = self.silo_masks[silo_id]
        if not np.any(silo_mask):
            return None
        U_silo = self.U[silo_mask]
        R_silo = self.R_train[silo_mask].toarray()
        P_silo = (R_silo != 0).astype(float)
        predictions = U_silo @ V_t.T
        errors = P_silo * (R_silo - predictions)

        # U梯度
        grad_U_loss = -errors @ V_t
        nabla_U_F = self.lambda_reg * U_silo + grad_U_loss

        # 【修复】：逐行梯度裁剪，防止活跃用户梯度过大
        row_norms = np.linalg.norm(nabla_U_F, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.max_user_grad / (row_norms + 1e-8))
        nabla_U_F = nabla_U_F * scale

        self.U[silo_mask] -= current_gamma * nabla_U_F

        # V梯度
        G_silo = -(errors.T @ U_silo)

        # Encode
        encoded_G_silo = self.vec_encode(G_silo)

        # 【关键修复】：用列表推导式替代 np.apply_along_axis，避免 OverflowError
        # np.apply_along_axis 会尝试将打包后的超大 mpz 转为 numpy int，导致溢出
        packed_rows = np.array(
            [self.packer.pack(encoded_G_silo[i]) for i in range(self.n_items)],
            dtype=object
        )

        # Encrypt（vec_encrypt 对 object 数组安全）
        encrypted_rows = self.vec_encrypt(packed_rows)
        return encrypted_rows

    def train(self, test_df_for_epoch_eval):
        V = self.V.copy()
        epoch_metrics = []
        cumulative_time = 0

        cumulative_upload_bytes = 0.0
        cumulative_download_bytes = 0.0
        ciphertext_bytes = (self.key_length * 2) // 8

        for t in range(self.T):
            decay_factor = 1.0 / (1.0 + 0.01 * t)
            # Learning rate decay every 5 epochs
            # if t > 0 and t % 2 == 0:
            #     gamma *= 0.9
            current_gamma = self.gamma * decay_factor

            silo_computation_time = 0
            server_aggregation_time = 0
            encrypted_G_agg_rows = None

            for silo_id in range(self.n_silos):
                silo_start = time.time()
                encrypted_G_silo_rows = self._silo_computation_and_batched_encryption(silo_id, V, current_gamma)
                silo_computation_time += time.time() - silo_start

                server_agg_start = time.time()
                if encrypted_G_silo_rows is not None:
                    if encrypted_G_agg_rows is None:
                        encrypted_G_agg_rows = encrypted_G_silo_rows
                    else:
                        encrypted_G_agg_rows = self.vec_homomorphic_add(encrypted_G_agg_rows, encrypted_G_silo_rows)
                server_aggregation_time += time.time() - server_agg_start

            server_update_start = time.time()
            if encrypted_G_agg_rows is not None:
                # Decrypt
                decrypted_packed_rows = self.vec_decrypt(encrypted_G_agg_rows)

                # 【关键修复】：用列表推导式替代 vec_unpack，避免同样的 OverflowError
                unpacked_rows = [self.packer.unpack(decrypted_packed_rows[i]) for i in range(self.n_items)]

                # Reconstruct gradient matrix
                G_agg_encoded = np.array(unpacked_rows, dtype=object)
                G_agg_decoded = G_agg_encoded.astype(np.float64) / self.encoder.precision

                G_V = self.lambda_reg * V + G_agg_decoded

                # 梯度裁剪
                grad_norm = np.linalg.norm(G_V)
                if grad_norm > self.clip_threshold:
                    G_V = G_V * (self.clip_threshold / grad_norm)

                V -= current_gamma * G_V

            server_update_time = time.time() - server_update_start

            avg_silo_time = silo_computation_time / self.n_silos if self.n_silos > 0 else 0
            server_cpu_time = server_aggregation_time + server_update_time
            cumulative_time += avg_silo_time + server_cpu_time

            # ========== 通信量统计 ==========
            epoch_upload_bytes = self.n_silos * self.n_items * self.d * ciphertext_bytes
            epoch_download_bytes = self.n_silos * self.n_items * self.d * ciphertext_bytes
            # epoch_upload_bytes = self.n_silos * self.n_items * ciphertext_bytes
            # epoch_download_bytes = self.n_silos * self.n_items * ciphertext_bytes

            cumulative_upload_bytes += epoch_upload_bytes
            cumulative_download_bytes += epoch_download_bytes

            epoch_upload_MB = epoch_upload_bytes / (1024 ** 2)
            epoch_download_MB = epoch_download_bytes / (1024 ** 2)
            cumulative_comm_MB = (cumulative_upload_bytes + cumulative_download_bytes) / (1024 ** 2)

            self.V = V
            rmse, mae = self.evaluate_on_test(test_df_for_epoch_eval)

            epoch_metrics.append((
                rmse, mae, cumulative_time,
                epoch_upload_MB, epoch_download_MB, cumulative_comm_MB
            ))

            logging.info(
                f"Epoch {t + 1}/{self.T} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, "
                f"Time: {cumulative_time:.4f}s, Comm: {cumulative_comm_MB:.2f}MB"
            )

            if np.isinf(rmse) or np.isnan(rmse):
                logging.error("Training diverged. Stopping early.")
                break

        self.V = V
        return epoch_metrics


# ==============================================================================
# SECTION 3: RESULTS ANALYSIS AND SCRIPT EXECUTION
# ==============================================================================
class CrossValidationResults:
    def __init__(self):
        self.all_epoch_metrics = []

    def add_fold_results(self, epoch_metrics):
        self.all_epoch_metrics.append(epoch_metrics)

    def compute_statistics(self):
        if not self.all_epoch_metrics:
            return {}
        max_epochs = max(len(m) for m in self.all_epoch_metrics)
        stats = []
        for epoch in range(max_epochs):
            epoch_data = [m[epoch] for m in self.all_epoch_metrics if epoch < len(m)]
            if epoch_data:
                rmses, maes, totals, up_mbs, dl_mbs, cum_comms = zip(*epoch_data)
                stats.append({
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
                })
        return {'epoch_statistics': stats}

    def save_to_csv(self, filename="cross_validation_results.csv"):
        stats = self.compute_statistics()
        if not stats or not stats['epoch_statistics']:
            logging.warning("No results to save.")
            return None
        df = pd.DataFrame(stats['epoch_statistics'])
        df.to_csv(filename, index=False)
        logging.info(f"Cross-validation results saved to {filename}")
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    file_path = "D:/Python Project/my paper/DAL-FedMF/data/pre-ml10m.csv"
    try:
        ratings_df = pd.read_csv(file_path, sep=',', engine='python')
    except FileNotFoundError:
        logging.error(f"Dataset file not found at: {file_path}")
        exit()

    n_users = ratings_df['user_id'].max() + 1
    n_items = ratings_df['item_id'].max() + 1

    config = {
        'd': 20,
        'T': 30,
        'lambda_reg': 0.0001,
        'gamma': 0.05,
        'n_silos': 10,
        'key_length': 512,
        'user_clustering_method': 'random',
        'clip_threshold': 50.0,
        'max_user_grad': 10.0
    }

    N_SPLITS = 5
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    cv_results = CrossValidationResults()

    for fold, (train_index, test_index) in enumerate(kf.split(ratings_df)):
        logging.info(f"\n========== FOLD {fold + 1}/{N_SPLITS} ==========")
        train_df, test_df = ratings_df.iloc[train_index], ratings_df.iloc[test_index]
        R_train_fold = csr_matrix((train_df['rating'], (train_df['user_id'], train_df['item_id'])),
                                  shape=(n_users, n_items))

        model = EncryptedFedMF(
            R_train=R_train_fold, n_users=n_users, n_items=n_items, **config
        )
        epoch_metrics = model.train(test_df)
        cv_results.add_fold_results(epoch_metrics)

    results_df = cv_results.save_to_csv("SecureFedMF.csv")
