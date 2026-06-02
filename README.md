# DAL-FedMF: A Lightweight and Privacy-Preserving Federated Recommendation Framework for Consumer Edge Devices

This repository is the official implementation of the paper accepted by **IEEE Transactions on Consumer Electronics**: 

**"DAL-FedMF: A Lightweight and Privacy-Preserving Federated Recommendation Framework for Consumer Edge Devices"**

---

## 📰 News
- **[2026/6/6]** Code and datasets are publicly available!

## 📝 Abstract
Federated Matrix Factorization (FedMF) has emerged as a promising paradigm for privacy-preserving recommendations. However, applying FedMF to consumer edge devices poses significant challenges due to limited computational resources, communication bandwidth, and stringent privacy requirements. In this paper, we propose **DAL-FedMF**, a lightweight and privacy-preserving federated recommendation framework tailored for consumer edge devices. By integrating efficient transmission (ET) and Top-k sparsification techniques with rigorous privacy guarantees, DAL-FedMF significantly reduces communication and computational overhead while preserving user privacy.

---

## 🛠️ Methodology & Variants

In this repository, we provide the implementation of four variants of our proposed method to isolate the contribution of each component:

| Variant | Description |
| :--- | :--- |
| **`DAL-FedMF-Base`** | The base version of our proposed method (without ET, without Top-k). |
| `DAL-FedMF-ET` | The variant with Efficient Transmission (ET) only. |
| `DAL-FedMF-Topk` | The variant with Top-k sparsification only. |
| **`DAL-FedMF-Light`** | **The full lightweight version** integrating both ET and Top-k. |

> **Note:** `DAL-FedMF-Base` and `DAL-FedMF-Light` are the primary proposed schemes in our paper.

### 📊 Baselines
We benchmark our methods against six baselines, covering non-private, Heavyhood-Encryption-based, and Local-Differential-Privacy-based approaches:

1. **`FedMF`**: Non-private upper bound.
2. **`FedMF-ET`**: ET without privacy.
3. **`FedMF-Topk`**: Top-k without privacy.
4. **`SecureFedMF`**: Homomorphic Encryption (HE)-based approach.
5. **`LDP-FedMF`**: Local Differential Privacy (LDP)-based approach.
6. **`LDP-FedMF-Topk`**: LDP + Top-k.

### ⚖️ Non-IID Evaluation
To evaluate the robustness of our framework in more realistic and challenging scenarios, we also provide implementations for Non-IID settings:
- **`DAL-FedMF-Base-Non-iid`**
- **`DAL-FedMF-Light-Non-iid`**

---

## 📂 Datasets

The datasets used in our experiments are included in the `data/` directory. 

*Please ensure the datasets are placed in the `./data/` folder before running the code.*

---

## 🚀 Getting Started

### Requirements
- Python 3.8+
- PyTorch >= 1.10.0
- Numpy, Pandas, Scikit-learn
