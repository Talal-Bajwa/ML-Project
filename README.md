# ML-Project
# Bank Marketing Term Deposit Prediction

An end-to-end Machine Learning project to predict client term deposit subscription using telemarketing campaign data. This repository contains **Part 1: Data Preparation & Leakage-Free Preprocessing Pipeline**.

---

## 📌 Project Overview
- **Task:** Binary Classification
- **Target Variable:** `deposit` (0 = No, 1 = Yes)
- **Primary Metrics:** ROC-AUC & F1-Score
- **Goal:** Predict whether a customer will subscribe to a term deposit to improve telemarketing efficiency and prioritize high-conversion leads.

---

## 📊 Dataset
The dataset used in this project is sourced from Kaggle:
- **Kaggle Dataset Link:** [Bank Marketing Dataset (by Janio Bachmann)](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset)
- **Size:** 11,162 records and 17 raw features.
- **Class Balance:** ~52.6% `no` vs ~47.4% `yes` (balanced distribution).

---

## 🛠️ Preprocessing & Pipeline Architecture
The pipeline is designed using Scikit-Learn to ensure **strict separation between training and test sets (Zero Data Leakage)**:

1. **Domain Missing Values:** Converted domain-specific string values (`'unknown'`) to `NaN` and imputed them using most-frequent (mode) strategy.
2. **Feature Engineering:**
   - `total_contacts`: Total touchpoints across campaigns (`campaign + previous`).
   - `previously_contacted`: Binary flag (`pdays != -1`).
3. **Outlier Treatment:** Capped upper extreme values (99th percentile) of skewed features (`duration`, `balance`) using training split statistics only.
4. **ColumnTransformer:**
   - **Numerical Pipeline:** `SimpleImputer(mean)` + `StandardScaler()`
   - **Categorical Pipeline:** `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown='ignore')`

---

## 📂 Project Structure
```text
├── ML_Assign._1_.ipynb   # Main Jupyter Notebook with EDA & preprocessing
├── bank.csv                       # Dataset file (or download from Kaggle link)
├── README.md                      # Project documentation
