""" =================================================================
LDPMF-Sparse: 梯度稀疏化 + 累积通信量评估
=================================================================
在 LDPMF (Dense) 基础上，为每个 silo 的上传梯度添加 Top-k 梯度稀疏化:
  1. Top-k Sparsification: 仅保留绝对值最大的 k 个梯度分量
  2. Error Compensation: 被丢弃分量累积到残差 buffer，下一轮叠加后重选

通信模型 (每轮):
  稀疏上传 = n_silos × k × (1 + 0.5) float64当量 (值+int32索引)
  密集下载 = n_silos × n_items × d     (广播V, 不变)
================================================================= """

import numpy as np
import time
import logging
import pandas as pd
from scipy.sparse import csr_matrix
import argparse
import os
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

logging.basicConfig(level=logging.INFO, format='%(message)s')

BYTES_PER_FLOAT64 = 8.0
BYTES_PER_INT32 = 4.0
IDX_EQUIV = BYTES_PER_INT32 / BYTES_PER_FLOAT64  # 0.5


# ================================================================
# Data Loading
# ================================================================
def generate_synthetic(csv_path, n_users=200, n_items=100, n_ratings=8000):
    np.random.seed(42)
    users = np.random.randint(0, n_users, n_ratings)
    items = np.random.randint(0, n_items, n_ratings)
    ratings = np.random.uniform(1, 5, n_ratings).round(1)
    df = pd.DataFrame({'user_id': users, 'item_id': items, 'rating': ratings})
    df.to_csv(csv_path, index=False)
    logging.info(f"Synthetic data saved to {csv_path}: "
                 f"{n_users} users, {n_items} items, {n_ratings} ratings")
    return csv_path


# ================================================================
# Cross Validation Results
# ================================================================
class CrossValidationResults:
    OUTPUT_KEYS = [
        'rmse', 'mae', 'cumulative_time',
        'epoch_upload_MB', 'epoch_download_MB', 'cumulative_comm_MB',
    ]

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
            stat = {'epoch': epoch + 1}
            for key in self.OUTPUT_KEYS:
                vals = [x.get(key) for x in epoch_data if x.get(key) is not None]
                if vals:
                    stat[key] = float(np.mean(vals))
                    stat[f'{key}_std'] = float(np.std(vals))
            epoch_stats.append(stat)
        return epoch_stats

    def save_to_csv(self, filename="cross_validation_results.csv"):
        epoch_stats = self.compute_statistics()
        if not epoch_stats:
            print("No data to save.")
            return pd.DataFrame()
        epoch_df = pd.DataFrame(epoch_stats)
        epoch_df.to_csv(filename, index=False)
        logging.info(f"Results saved to {filename}")
        return epoch_df


# ================================================================
# Gradient Sparsification
# ================================================================
def topk_sparsify(grad_flat, k, residual):
    g = grad_flat + residual
    n = len(grad_flat)
    k = min(k, n)
    if k >= n:
        return np.arange(n), g.copy(), n, np.zeros(n, dtype=np.float64)
    idx = np.argpartition(np.abs(g), -k)[-k:]
    new_res = g.copy()
    new_res[idx] = 0.0
    return idx, g[idx], k, new_res


def sparse_to_dense(indices, values, shape):
    d = np.zeros(shape, dtype=np.float64)
    d.ravel()[indices] = values
    return d


# ================================================================
# LDPMF-Sparse Model
# ================================================================
class LDPMFSparse:
    def __init__(self, R_train, n_users, n_items, d=20, T=50, gamma=0.05,
                 lambda_reg=0.0001, n_silos=10, epsilon=5.0, seed=42,
                 sparsity_ratio=0.1):
        self.R_train = R_train
        self.n_users = n_users
        self.n_items = n_items
        self.d = d
        self.T = T
        self.gamma = gamma
        self.lambda_reg = lambda_reg
        self.n_silos = n_silos
        self.epsilon = epsilon
        self.seed = seed
        self.sparsity_ratio = sparsity_ratio

        # Privacy
        self.alpha = epsilon / T
        self.exp_alpha = np.exp(self.alpha)
        self.C = (self.exp_alpha + 1.0) / (self.exp_alpha - 1.0)

        # Model
        self.U = self._init_vecs(n_users, d)
        self.V = self._init_vecs(n_items, d)
        self._precompute()

        perm = np.random.permutation(n_users)
        self.silo_users = [
            perm[s * (n_users // n_silos):(s + 1) * (n_users // n_silos)]
            for s in range(n_silos)
        ]

        # Communication
        self.grad_size = n_items * d
        self.k_per_silo = max(1, int(sparsity_ratio * n_items * d))
        self.cumulative_upload = 0.0
        self.cumulative_download = 0.0

        # Residual buffers
        self.residuals = [np.zeros(n_items * d, dtype=np.float64)
                          for _ in range(n_silos)]

        logging.info(
            f"LDPMF-Sparse: eps={epsilon}, T={T}, d={d}, "
            f"silos={n_silos}, sparsity={sparsity_ratio}, "
            f"k/silo={self.k_per_silo}/{self.grad_size}")

    def _init_vecs(self, n, d):
        np.random.seed(self.seed)
        v = np.random.rand(n, d)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return v / norms

    def _precompute(self):
        R = self.R_train.toarray()
        self.user_items, self.user_ratings = [], []
        total = 0
        for i in range(self.n_users):
            idx = np.where(R[i] != 0)[0]
            self.user_items.append(idx.astype(np.int32))
            self.user_ratings.append(R[i, idx].astype(np.float64))
            total += len(idx)
        logging.info(f"Avg rated items/user = {total / max(1, self.n_users):.1f}")

    def _grad_ldp(self, uid, G_silo):
        items = self.user_items[uid]
        if len(items) == 0:
            return
        ratings = self.user_ratings[uid]
        u = self.U[uid]
        try:
            Vi = self.V[items]
            if np.any(np.isnan(Vi)) or np.any(np.isinf(Vi)):
                return
            err = ratings - u.dot(Vi.T)
            if np.any(np.isnan(err)) or np.any(np.isinf(err)):
                return
            Gr = -err[:, None] * u[None, :]
            mv = np.max(np.abs(Gr))
            if mv > 100.0:
                Gr *= 100.0 / mv
            Gn = Gr / mv if mv > 1e-8 else Gr
            if mv <= 1e-8:
                mv = 1.0
            np.clip(Gn, -1.0, 1.0, out=Gn)
            ea = self.exp_alpha
            p = np.clip((Gn * (ea - 1.0) + ea + 1.0) / (2.0 * (ea + 1.0)),
                        0.0, 1.0)
            A = np.random.binomial(1, p).astype(np.float64)
            np.add.at(G_silo, items, self.C * (2.0 * A - 1.0) * mv)
        except Exception as e:
            logging.warning(f"Error user {uid}: {e}")

    def _update_users(self, gamma):
        lam, U, V = self.lambda_reg, self.U, self.V
        for i in range(self.n_users):
            items = self.user_items[i]
            if len(items) == 0:
                continue
            r = self.user_ratings[i]
            try:
                Vi = V[items]
                if np.any(np.isnan(Vi)) or np.any(np.isinf(Vi)):
                    continue
                err = r - U[i].dot(Vi.T)
                if np.any(np.isnan(err)) or np.any(np.isinf(err)):
                    continue
                gu = lam * U[i] - err.dot(Vi)
                if np.any(np.isnan(gu)) or np.any(np.isinf(gu)):
                    continue
                gn = np.linalg.norm(gu)
                if gn > 10.0:
                    gu *= 10.0 / gn
                U[i] -= gamma * gu
            except Exception:
                continue

    def evaluate(self, test_df):
        ui = test_df['user_id'].values
        ii = test_df['item_id'].values
        tr = test_df['rating'].values
        p = np.sum(self.U[ui] * self.V[ii], axis=1)
        p = np.clip(np.nan_to_num(p, nan=3.0, posinf=5.0, neginf=1.0), 1.0, 5.0)
        return np.sqrt(np.mean((tr - p) ** 2)), mean_absolute_error(tr, p)

    def train(self, test_df=None, verbose=True):
        results = []
        gamma = self.gamma
        cum_time = 0.0

        for t in range(self.T):
            # if t > 0 and t % 2 == 0:
            #     gamma *= 0.9

            silo_start = time.time()
            G_total = np.zeros((self.n_items, self.d), dtype=np.float64)
            k_sum = 0

            for s in range(self.n_silos):
                uids = self.silo_users[s]
                ns = len(uids)
                if ns == 0:
                    continue
                Gs = np.zeros_like(G_total)
                for uid in uids:
                    self._grad_ldp(uid, Gs)
                Gs /= ns
                idx, vals, ka, nr = topk_sparsify(
                    Gs.ravel(), self.k_per_silo, self.residuals[s])
                self.residuals[s] = nr
                k_sum += ka
                G_total += sparse_to_dense(idx, vals, G_total.shape)

            silo_computation_time = (time.time() - silo_start) / self.n_silos

            # 每轮上传通信量 (float64 当量)
            epoch_upload = k_sum * (1.0 + IDX_EQUIV)
            # 每轮下载通信量 (float64 当量)
            epoch_download = self.n_silos * self.grad_size

            # 累加
            self.cumulative_upload += epoch_upload
            self.cumulative_download += epoch_download

            # Phase 2: Server update V
            server_update_start = time.time()
            G_avg = G_total / self.n_silos
            self.V -= gamma * (G_avg + 2.0 * self.lambda_reg * self.V)
            server_update_time = time.time() - server_update_start

            # Phase 3: Local user update
            user_update_start = time.time()
            self._update_users(gamma)
            user_update_time = time.time() - user_update_start

            iter_time = server_update_time + user_update_time + silo_computation_time
            cum_time += iter_time

            # 转换为 MB
            epoch_upload_MB = epoch_upload * BYTES_PER_FLOAT64 / (1024 ** 2)
            epoch_download_MB = epoch_download * BYTES_PER_FLOAT64 / (1024 ** 2)

            epoch_info = {
                'epoch': t + 1,
                'cumulative_time': cum_time,
                'epoch_upload_MB': epoch_upload_MB,
                'epoch_download_MB': epoch_download_MB,
                'cumulative_comm_MB': (self.cumulative_upload + self.cumulative_download)
                                     * BYTES_PER_FLOAT64 / (1024 ** 2),
            }
            if test_df is not None:
                rmse, mae = self.evaluate(test_df)
                epoch_info['rmse'] = rmse
                epoch_info['mae'] = mae

            msg = f"Epoch {t+1:3d}/{self.T}"
            if test_df is not None:
                msg += f" | RMSE={rmse:.4f} MAE={mae:.4f}"
            msg += (f" | Time={cum_time:.3f}s | "
                    f"Comm={epoch_info['cumulative_comm_MB']:.2f}MB "
                    f"(up={epoch_upload_MB:.4f}MB "
                    f"down={epoch_download_MB:.4f}MB)")
            # if verbose and ((t + 1) <= 5 or (t + 1) % 10 == 0 or t == self.T - 1):
            logging.info(msg)

            results.append(epoch_info)
        return results


# ================================================================
# Main
# ================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LDPMF-Sparse')
    parser.add_argument('--data', type=str,
                        default='D:/Python Project/my paper/DAL-FedMF/data/pre-filmtrust.csv')
    parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--d', type=int, default=20)
    parser.add_argument('--T', type=int, default=30)
    parser.add_argument('--gamma', type=float, default=0.02)
    parser.add_argument('--lambda_reg', type=float, default=0.0001)
    parser.add_argument('--n_silos', type=int, default=10)
    parser.add_argument('--epsilon', type=float, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n_folds', type=int, default=5)
    parser.add_argument('--sparsity_ratio', type=float, default=0.1,
                        help='Fraction of gradient to keep (e.g. 0.1 = top 10%%)')
    args = parser.parse_args()

    if args.synthetic or not os.path.exists(args.data):
        args.data = generate_synthetic(args.data)

    ratings_df = pd.read_csv(args.data)
    n_users = int(ratings_df['user_id'].max()) + 1
    n_items = int(ratings_df['item_id'].max()) + 1
    logging.info(f"Data: {n_users} users, {n_items} items, {len(ratings_df)} ratings")

    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    cv_results = CrossValidationResults()

    for fold, (train_idx, test_idx) in enumerate(kf.split(ratings_df)):
        logging.info(f"========== FOLD {fold+1}/{args.n_folds} ==========")
        train_df, test_df = ratings_df.iloc[train_idx], ratings_df.iloc[test_idx]
        R_train = csr_matrix(
            (train_df['rating'], (train_df['user_id'], train_df['item_id'])),
            shape=(n_users, n_items))
        model = LDPMFSparse(
            R_train=R_train, n_users=n_users, n_items=n_items,
            d=args.d, T=args.T, gamma=args.gamma,
            lambda_reg=args.lambda_reg, n_silos=args.n_silos,
            epsilon=args.epsilon, seed=args.seed + fold,
            sparsity_ratio=args.sparsity_ratio)
        epoch_metrics = model.train(test_df=test_df, verbose=True)
        cv_results.add_fold_results(epoch_metrics)
        best = min(epoch_metrics, key=lambda x: x.get('rmse', float('inf')))
        logging.info(
            f"Fold {fold+1} best RMSE={best['rmse']:.4f} @ Epoch {best['epoch']} "
            f"| Comm={best['cumulative_comm_MB']:.2f}MB")

    out_name = f"LDPFedMF_sparse_{args.epsilon}.csv"
    epoch_df = cv_results.save_to_csv(out_name)
    print("\n" + "=" * 70)
    print(f"Cross-Validation Summary (Sparse, ratio={args.sparsity_ratio})")
    print("=" * 70)
    print(epoch_df.to_string(index=False))
