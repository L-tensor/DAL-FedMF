"""
=================================================================
LDPMF: Local Differential Privacy Enhanced Matrix Factorization
=================================================================
Based on Algorithm 1 from:
Xiang L, Wang Z, Amin U H, Shakir K, et al. LDPMF: Local Differential
Privacy Enhanced Matrix Factorization for Advanced Recommendation[J],
Knowledge-Based Systems, 2025, 309.
=================================================================
"""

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

# ================================================================
# Data Loading
# ================================================================
def generate_synthetic(csv_path, n_users=200, n_items=100, n_ratings=8000):
    """Generate synthetic data for testing."""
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
    def __init__(self):
        self.all_epoch_metrics = []

    def add_fold_results(self, epoch_metrics):
        self.all_epoch_metrics.append(epoch_metrics)

    def compute_statistics(self):
        max_epochs = max(len(m) for m in self.all_epoch_metrics) if self.all_epoch_metrics else 0
        epoch_stats = []
        for epoch in range(max_epochs):
            epoch_data = [m[epoch] for m in self.all_epoch_metrics if epoch < len(m)]
            if epoch_data:
                rmses, maes, times = zip(
                    *[(x['rmse'], x['mae'], x['cumulative_time']) for x in epoch_data]
                )
                epoch_stats.append({
                    'epoch': epoch + 1,
                    'rmse': np.mean(rmses),
                    'rmse_std': np.std(rmses),
                    'mae': np.mean(maes),
                    'mae_std': np.std(maes),
                    'cumulative_time': np.mean(times),
                    'cumulative_time_std': np.std(times)
                })
        return epoch_stats

    def save_to_csv(self, filename="cross_validation_results.csv"):
        epoch_stats = self.compute_statistics()
        if not epoch_stats:
            print("No data to save.")
            return pd.DataFrame()
        epoch_df = pd.DataFrame(epoch_stats)
        epoch_df.to_csv(f"{filename}", index=False)
        logging.info(f"Results saved to {filename}")
        return epoch_df


# ================================================================
# LDPMF Model
# ================================================================
class LDPMF:
    """
    Local Differential Privacy Enhanced Matrix Factorization.

    Batch implementation of Algorithm 1:
    For each iteration t = 1..T:
    1. Each user i computes gradient G_i (n_items x d)
    2. Each user applies Bernoulli LDP mechanism to G_i
    3. Server aggregates perturbed gradients and updates V
    4. Each user locally updates u_i (no privacy needed)

    Privacy: epsilon-DP per user over T iterations (sequential composition).
    The Bernoulli mechanism satisfies epsilon/T-DP per iteration.
    """

    def __init__(self, R_train, n_users, n_items, d=20, T=50, gamma=0.05,
                 lambda_reg=0.0001, n_silos=10, epsilon=5.0, seed=42):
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

        # Privacy parameters
        self.alpha = epsilon / T
        self.exp_alpha = np.exp(self.alpha)
        self.C = (self.exp_alpha + 1.0) / (self.exp_alpha - 1.0)

        # Initialize U, V
        # np.random.seed(seed)
        # self.U = np.random.normal(0, 0.01, (n_users, d))
        # self.V = np.random.normal(0, 0.01, (n_items, d))

        # Initialize model parameters
        self.U = self._initialize_unit_vectors(n_users, d)
        self.V = self._initialize_unit_vectors(n_items, d)

        # Pre-compute per-user data for speed
        self._precompute_user_data()

        # Partition users into silos
        perm = np.random.permutation(n_users)
        self.silo_users = [
            perm[s * (n_users // n_silos):(s + 1) * (n_users // n_silos)]
            for s in range(n_silos)
        ]

        logging.info(f"LDPMF initialized: epsilon={epsilon}, T={T}, d={d}, "
                     f"n_silos={n_silos}, alpha={self.alpha:.4f}, C={self.C:.2f}")

    def _initialize_unit_vectors(self, n_entities, d):
        """Initializes latent vectors to have a unit norm."""
        np.random.seed(self.seed)
        vectors = np.random.rand(n_entities, d)
        row_norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        row_norms[row_norms == 0] = 1
        return vectors / row_norms

    def _precompute_user_data(self):
        """Pre-compute rated item indices and ratings for each user."""
        R_dense = self.R_train.toarray()
        self.user_items = []
        self.user_ratings = []
        total_rated = 0
        for i in range(self.n_users):
            idx = np.where(R_dense[i] != 0)[0]
            self.user_items.append(idx.astype(np.int32))
            self.user_ratings.append(R_dense[i, idx].astype(np.float64))
            total_rated += len(idx)
        avg_rated = total_rated / max(1, self.n_users)
        logging.info(f"Pre-computed user data: avg rated items/user = {avg_rated:.1f}")

    def _compute_gradient_and_perturb(self, user_idx, G_silo):
        """Compute user's gradient, apply LDP, and accumulate into G_silo."""
        items = self.user_items[user_idx]
        if len(items) == 0:
            return

        ratings = self.user_ratings[user_idx]
        u = self.U[user_idx]

        try:
            V_items = self.V[items]

            if np.any(np.isnan(V_items)) or np.any(np.isinf(V_items)):
                return

            errors = ratings - np.dot(u, V_items.T)

            if np.any(np.isnan(errors)) or np.any(np.isinf(errors)):
                return

            G_rated = -errors[:, np.newaxis] * u[np.newaxis, :]  # (n_rated, d)

            # Gradient clipping
            max_val = np.max(np.abs(G_rated))
            if max_val > 100.0:
                G_rated = G_rated * (100.0 / max_val)

            # Normalize to [-1, 1]
            if max_val > 1e-8:
                G_norm = G_rated / max_val
            else:
                G_norm = G_rated
                max_val = 1.0
            np.clip(G_norm, -1.0, 1.0, out=G_norm)

            # Bernoulli LDP probability
            exp_alpha = self.exp_alpha
            numerator = G_norm * (exp_alpha - 1.0) + exp_alpha + 1.0
            denominator = 2.0 * (exp_alpha + 1.0)
            p = numerator / denominator
            p = np.clip(p, 0.0, 1.0)

            # Vectorized Bernoulli sampling
            A = np.random.binomial(1, p).astype(np.float64)

            # Perturbed output
            G_pert_rated = self.C * (2.0 * A - 1.0) * max_val  # (n_rated, d)

            # Scatter into silo gradient
            np.add.at(G_silo, items, G_pert_rated)

        except Exception as e:
            logging.warning(f"Numerical error for user {user_idx}: {str(e)}")

    def _update_users(self, gamma):
        """Update all user profiles locally (no privacy needed)."""
        lam = self.lambda_reg
        U = self.U
        V = self.V

        for i in range(self.n_users):
            items = self.user_items[i]
            if len(items) == 0:
                continue

            ratings = self.user_ratings[i]

            try:
                V_items = V[items]

                if np.any(np.isnan(V_items)) or np.any(np.isinf(V_items)):
                    continue

                errors = ratings - np.dot(U[i], V_items.T)

                if np.any(np.isnan(errors)) or np.any(np.isinf(errors)):
                    continue

                grad_u = lam * U[i] - np.dot(errors, V_items)

                if np.any(np.isnan(grad_u)) or np.any(np.isinf(grad_u)):
                    continue

                # Gradient clipping
                grad_norm = np.linalg.norm(grad_u)
                if grad_norm > 10.0:
                    grad_u = grad_u * (10.0 / grad_norm)

                U[i] -= gamma * grad_u

            except Exception as e:
                continue

    def evaluate(self, test_df):
        """Compute RMSE and MAE on test set."""
        u_idx = test_df['user_id'].values
        i_idx = test_df['item_id'].values
        true_r = test_df['rating'].values

        preds = np.sum(self.U[u_idx] * self.V[i_idx], axis=1)
        if np.any(np.isnan(preds)) or np.any(np.isinf(preds)):
            preds = np.nan_to_num(preds, nan=3.0, posinf=5.0, neginf=1.0)
        preds = np.clip(preds, 1.0, 5.0)

        rmse = np.sqrt(np.mean((true_r - preds) ** 2))
        mae = mean_absolute_error(true_r, preds)
        return rmse, mae

    def train(self, test_df=None, verbose=True):
        """Standard training loop — returns list of epoch dicts with cumulative time."""
        results = []
        gamma = self.gamma
        cumulative_time = 0.0

        for t in range(self.T):
            # Learning rate decay every 5 epochs
            # if t > 0 and t % 2 == 0:
            #     gamma *= 0.9

            # Phase 1: Each silo computes perturbed gradients
            silo_start = time.time()
            G_total = np.zeros((self.n_items, self.d), dtype=np.float64)
            for s in range(self.n_silos):
                silo_uids = self.silo_users[s]
                n_silo = len(silo_uids)
                if n_silo == 0:
                    continue
                G_silo = np.zeros((self.n_items, self.d), dtype=np.float64)
                for uid in silo_uids:
                    self._compute_gradient_and_perturb(uid, G_silo)
                G_silo /= n_silo
                G_total += G_silo
            silo_computation_time = (time.time() - silo_start) / self.n_silos

            # Phase 2: Server updates V
            server_update_start = time.time()
            G_avg = G_total / self.n_silos
            self.V -= gamma * (G_avg + 2.0 * self.lambda_reg * self.V)
            server_update_time = time.time() - server_update_start

            # Phase 3: Local user profile updates
            user_update_start = time.time()
            self._update_users(gamma)
            user_update_time = time.time() - user_update_start

            iter_time = server_update_time + user_update_time + silo_computation_time
            cumulative_time += iter_time

            epoch_info = {
                'epoch': t + 1,
                'time': iter_time,
                'cumulative_time': cumulative_time
            }

            if test_df is not None:
                rmse, mae = self.evaluate(test_df)
                epoch_info['rmse'] = rmse
                epoch_info['mae'] = mae
                # if verbose and ((t + 1) <= 5 or (t + 1) % 10 == 0 or t == self.T - 1):
                logging.info(
                    f"Epoch {t+1:3d}/{self.T} -> "
                    f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, "
                    f"CumTime: {cumulative_time:.4f}s"
                )

            results.append(epoch_info)

        return results


# ================================================================
# Main
# ================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='LDPMF')
    parser.add_argument('--data', type=str,
                        default='D:/Python Project/my paper/DAL-FedMF/data/pre-filmtrust.csv',
                        help='Path to CSV data file (user_id, item_id, rating)')
    parser.add_argument('--synthetic', action='store_true',
                        help='Generate synthetic data for testing')
    parser.add_argument('--d', type=int, default=20,
                        help='Latent dimension')
    parser.add_argument('--T', type=int, default=30,
                        help='Number of iterations')
    parser.add_argument('--gamma', type=float, default=0.02,
                        help='Learning rate')
    parser.add_argument('--lambda_reg', type=float, default=0.0001,
                        help='Regularization coefficient')
    parser.add_argument('--n_silos', type=int, default=10,
                        help='Number of silos')
    parser.add_argument('--epsilon', type=float, default=20,
                        help='Total privacy budget')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--n_folds', type=int, default=5,
                        help='Number of cross-validation folds')
    args = parser.parse_args()

    # Load or generate data
    if args.synthetic or not os.path.exists(args.data):
        logging.info("Generating synthetic data...")
        args.data = generate_synthetic(args.data)

    # Load complete dataframe (no 80/20 split — KFold handles splitting)
    ratings_df = pd.read_csv(args.data)
    n_users = int(ratings_df['user_id'].max()) + 1
    n_items = int(ratings_df['item_id'].max()) + 1
    logging.info(f"Full data: {n_users} users, {n_items} items, {len(ratings_df)} ratings")

    # KFold split on rating rows (not user IDs)
    N_SPLITS = args.n_folds
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    cv_results = CrossValidationResults()

    for fold, (train_index, test_index) in enumerate(kf.split(ratings_df)):
        logging.info(f"========== FOLD {fold + 1}/{N_SPLITS} ==========")

        train_df = ratings_df.iloc[train_index]
        test_df = ratings_df.iloc[test_index]

        R_train = csr_matrix(
            (train_df['rating'], (train_df['user_id'], train_df['item_id'])),
            shape=(n_users, n_items)
        )

        # Create a brand-new model for each fold (U/V re-initialized)
        model = LDPMF(
            R_train=R_train,
            n_users=n_users,
            n_items=n_items,
            d=args.d,
            T=args.T,
            gamma=args.gamma,
            lambda_reg=args.lambda_reg,
            n_silos=args.n_silos,
            epsilon=args.epsilon,
            seed=args.seed + fold,
        )

        # Train and collect metrics
        epoch_metrics = model.train(test_df=test_df, verbose=True)
        cv_results.add_fold_results(epoch_metrics)

        best = min(epoch_metrics, key=lambda x: x.get('rmse', float('inf')))
        logging.info(f"Fold {fold + 1} best RMSE: {best['rmse']:.4f} (Epoch {best['epoch']})")

    # Save aggregated results
    epoch_df = cv_results.save_to_csv(f"LDPFedMF_{args.epsilon}.csv")
    print("\n" + "=" * 70)
    print("Cross-Validation Summary")
    print("=" * 70)
    print(epoch_df.to_string(index=False))
