# Bank Marketing Term Deposit Prediction — Part 2: Supervised Learning Baseline

An end-to-end Machine Learning project to predict client term deposit subscription using telemarketing campaign data. This repository contains **Part 2: Supervised Learning Baseline**.

---

## 📌 Project Overview
- **Task:** Binary Classification
- **Target Variable:** `deposit` (0 = No, 1 = Yes)
- **Primary Metrics:** Accuracy, F1-Score, and ROC-AUC
- **Goal:** Evaluate and compare probabilistic and tree-based baseline classifiers on the preprocessed Bank Marketing dataset to predict client deposit subscription.

---

## 📊 Dataset
The dataset used in this project is sourced from Kaggle:
- **Kaggle Dataset Link:** [Bank Marketing Dataset (by Janio Bachmann)](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset)
- **Size:** 11,162 records and 17 raw features.
- **Class Balance:** ~52.6% `no` vs ~47.4% `yes` (balanced distribution)[cite: 4].

---

## 🛠️ Models & Validation Scheme
The baseline evaluation uses the leakage-free preprocessing pipeline established in Part 1:

1. **Validation Strategy:** 5-Fold Stratified Cross-Validation (`StratifiedKFold`, `n_splits=5`, `shuffle=True`, `random_state=42`) to maintain class ratios across all validation folds.
2. **Evaluated Models:**
   - **Gaussian Naive Bayes:** Probabilistic baseline classifier.
   - **Decision Tree Classifier (`max_depth=5`):** Tree-based baseline classifier.

---

## 📈 Benchmark Results (5-Fold Stratified CV)

| Model | Accuracy | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Gaussian Naive Bayes** | 0.7112 | 0.6348 | 0.7993[cite: 9] |
| **Decision Tree (`max_depth=5`)** | **0.7952** | **0.7891** | **0.8613**[cite: 9] |

---

## 🔍 Model Comparison & Discussion
- **Best Performer:** The **Decision Tree** outperforms Gaussian Naive Bayes across all three metrics, achieving a ~15% higher F1-score and improved discrimination (ROC-AUC 0.8613 vs. 0.7993)[cite: 9].
- **Why Naive Bayes Underperformed:** Naive Bayes strictly assumes features are conditionally independent given the target class. Correlated predictors in banking data (e.g., `previous` and `pdays`, `housing` and `balance`) violate this assumption. Additionally, fitting continuous Gaussian bell curves over 40+ sparse one-hot dummy features degrades probability calibration.
- **Why Decision Tree Succeeded:** Decision trees partition feature spaces via orthogonal decision boundaries and naturally capture critical non-linear thresholds—particularly call `duration`, which is the strongest direct driver of term deposit subscription.

---

## 📂 Project Structure
```text
├── ML_Assign._2_70152003.ipynb   # Main Jupyter Notebook (Part 1 Preprocessing + Part 2 Baselines)
├── bank.csv                       # Dataset file (or download from Kaggle link)
└── README.md                      # Project documentation
