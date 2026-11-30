# Neural Networks (PyTorch MLP), Unsupervised Analysis & Interpretability (Part 4)

This repository contains the implementation for **Part 4 (Assignment 4)** of the Machine Learning project, extending the preprocessing, baseline modeling, and ensemble tuning work from Parts 1–3. The objective is to train a regularized **PyTorch Multilayer Perceptron (MLP)** on the Bank Marketing dataset (`bank.csv`), benchmark it against the best Part 3 ensemble model (`Tuned XGBoost`), uncover customer personas via **PCA + K-Means**, and audit model interpretability and demographic fairness.

## Project Overview & Objectives

- **Deep Learning (PyTorch MLP):** Build and train a regularized 3-hidden-layer neural network (`128 -> 64 -> 32 -> 1`) with `BatchNorm1d`, `Dropout`, `AdamW` weight decay, learning rate scheduling, and early stopping.
- **Benchmark & Generalization Check:** Evaluate the MLP on the held-out 20% test split (`Accuracy`, `F1-Score`, `ROC-AUC`), compute the train-vs-test ROC-AUC generalization gap, and compare directly against Part 3's best model (`Tuned XGBoost`).
- **Unsupervised Customer Segmentation:** Fit **PCA** and **K-Means (`k=2..6`)** strictly on the training split to analyze explained variance, component loadings, silhouette scores, and actionable customer segments (`k=3`).
- **Interpretability & Fairness Audit:** Measure feature importance on the held-out test set via **Permutation Importance** (ROC-AUC drop) and audit subgroup disparities (`TrueRate`, `PredRate`, `Accuracy`, `AUC`, `TPR`, `FPR`) across `age_group`, `marital`, `education`, and `housing`.

## Methodology & Pipeline Architecture

### 1. Data Preprocessing & Feature Engineering
- Reuses precomputed splits/transformers if already present in memory, or loads `bank.csv` independently with fallback path resolution.
- Encodes target variable `deposit` (`yes` -> `1`, `no` -> `0`) and engineers domain features:
  - `total_contacts = campaign + previous`
  - `previously_contacted = (pdays != -1).astype(int)`
- Replaces `"unknown"` categorical entries with `NaN`, performs an **80/20 stratified train-test split** (`random_state=42`), and caps `duration` and `balance` at the **99th percentile** computed strictly on `X_train`.
- Applies `ColumnTransformer` (`SimpleImputer(strategy="mean")` + `StandardScaler()` for numerical features; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for categorical features).

### 2. PyTorch MLP Architecture & Training Setup
- **Validation Split:** Carves a 15% stratified validation split from `X_train_processed` for early stopping and learning rate scheduling (`batch_size=64`).
- **Network Architecture (`TermDepositMLP`):**
  - `Linear(input_dim, 128) -> BatchNorm1d -> ReLU -> Dropout(0.30)`
  - `Linear(128, 64) -> BatchNorm1d -> ReLU -> Dropout(0.20)`
  - `Linear(64, 32) -> ReLU -> Dropout(0.10) -> Linear(32, 1)`
- **Optimization & Regularization:** `BCEWithLogitsLoss`, `AdamW` (`lr=1e-3`, `weight_decay=1e-2`), `ReduceLROnPlateau` (`mode="max"`, `factor=0.5`, `patience=4`), and early stopping (`patience=12`) restoring the best validation ROC-AUC weights.

### 3. Unsupervised Analysis, Interpretability & Fairness Setup
- **PCA & K-Means:** Identifies component thresholds for `>=80%` (10 components) and `>=90%` (17 components) variance, inspects `PC1`/`PC2` top loadings, evaluates `k=2..6` via inertia and silhouette score, and profiles `k=3` customer segments on the training set.
- **Permutation Importance:** Wraps the trained PyTorch model in a `scikit-learn` compatible estimator (`TorchSklearnClassifier`) and computes mean test ROC-AUC drop over `n_repeats=15`.
- **Subgroup Fairness Audit:** Evaluates calibration and error-rate parity (`TPR` and `FPR`) across `age_group` (`Young (<30)`, `Working-Age (30-59)`, `Senior (60+)`), `marital`, `education`, and `housing`.

## Key Results Summary (Held-Out Test Set)

- **PyTorch MLP Performance:** `Accuracy = 0.8330` | `F1-Score = 0.8285` | `ROC-AUC = 0.9131` (Train ROC-AUC: `0.9302`, Generalization Gap: `0.0171`, Best Epoch: `10`, Early Stop: `22`).
- **Comparison vs. Part 3 Best (`Tuned XGBoost`):** Tuned XGBoost (`ROC-AUC = 0.9213`, `Accuracy = 0.8522`, `F1 = 0.8479`) outperforms the MLP by `+0.0082` ROC-AUC on this tabular dataset.
- **Customer Segments (`k=3`, Silhouette = `0.2467`):**
  - **Cluster 0 (Cold / Moderate-Contact Prospects, `n=6,274`):** `41.7%` subscription rate (`2.15` avg contacts, `0%` previously contacted).
  - **Cluster 1 (High-Frequency / Heavy-Call Contacts, `n=373`):** `23.3%` subscription rate (`12.30` avg contacts — clear call fatigue).
  - **Cluster 2 (Previously Contacted / Repeat Leads, `n=2,282`):** `66.9%` subscription rate (`100%` previously contacted, highest average balance).
- **Top Features (Permutation ROC-AUC Drop):** `duration` (`0.2291`), `month_may` (`0.0127`), `day` (`0.0106`), `month_mar` (`0.0086`), `poutcome_success` (`0.0083`), and `previously_contacted` (`0.0071`).

## Repository Contents

- `ML_Assign._4_.ipynb` — Part 4 implementation notebook covering the PyTorch MLP, training curves, XGBoost benchmark comparison, PCA + K-Means segmentation, permutation importance, and subgroup fairness audit.
- `Assignment_4_README.md` — Documentation for Part 4.

## How to Run

1. Ensure `bank.csv` is available at `LOCAL_PATH` (`D:\UNI-Projects\7th Semester\ML\bank.csv`) or in the same directory as the notebook.
2. Install required packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, and `torch`.
3. Open `ML_Assign._4_.ipynb` and run all cells sequentially.
