# Ensembles, Regularization & Hyperparameter Optimization (Part 3)

This repository contains the implementation for **Part 3 (Assignment 3)** of the Machine Learning project, building upon the exploratory data analysis and baseline modeling from Parts 1 and 2. The objective is to improve predictive performance on the Bank Marketing dataset (`bank.csv`) using ensemble methods, regularized linear models, and systematic hyperparameter optimization within leakage-free `scikit-learn` pipelines.

## Project Overview & Objectives

- **Ensemble Modeling:** Train and compare bagging and boosting ensembles (`Random Forest`, `AdaBoost`, and `XGBoost`) against baseline models (`Gaussian Naive Bayes` and `Decision Tree`).
- **Regularization & Sparsity Check:** Evaluate `LogisticRegression` (`saga` solver) with no regularization (`penalty=None`), Ridge (`L2`), Lasso (`L1`), and Elastic Net (`L1 + L2`), tracking zero coefficients across all processed features.
- **Hyperparameter Tuning:** Optimize ensemble models with `RandomizedSearchCV` and Elastic Net with `GridSearchCV` inside end-to-end pipelines using `roc_auc` as the selection metric.
- **Held-Out Evaluation & Diagnostics:** Assess tuned models on a stratified 20% test split (`Accuracy`, `F1-Score`, `ROC-AUC`), plot ROC curves and the top 10 XGBoost feature importances, and check the train-vs-test ROC-AUC gap for overfitting.

## Methodology & Pipeline Architecture

### 1. Data Preprocessing & Feature Engineering
- Encodes target variable `deposit` (`yes` -> `1`, `no` -> `0`).
- Engineers domain features:
  - `total_contacts = campaign + previous`
  - `previously_contacted = (pdays != -1).astype(int)`
- Replaces `"unknown"` categorical values with `NaN` prior to imputation.
- Performs an **80/20 stratified train-test split** (`random_state=42`).
- Caps extreme upper outliers in `duration` and `balance` at the **99th percentile**, computed strictly on `X_train` to prevent data leakage.

### 2. Leakage-Free `ColumnTransformer` & Pipelines
- **Numerical pipeline:** `SimpleImputer(strategy="mean")` followed by `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- Wraps preprocessing and estimators inside `Pipeline` objects evaluated with **5-fold `StratifiedKFold`** cross-validation.

## Models & Tuning Setup

- **Baselines & Ensembles (5-Fold CV, Default Settings):** `Gaussian Naive Bayes`, `Decision Tree (max_depth=5)`, `Random Forest`, `AdaBoost`, and `XGBoost`.
- **Regularized Linear Models (5-Fold CV):** Unregularized Logistic Regression, Ridge (`C=1.0`), Lasso (`C=1.0`), and Elastic Net (`C=1.0`, `l1_ratio=0.5`), reporting zero-coefficient counts.
- **Hyperparameter Search:**
  - `RandomizedSearchCV` (`n_iter=15`, 5-fold stratified CV, scoring=`roc_auc`) for `Random Forest`, `AdaBoost`, and `XGBoost`.
  - `GridSearchCV` (5-fold stratified CV, scoring=`roc_auc`) for `Elastic Net` across `C` (`[0.01, 0.1, 1, 10]`) and `l1_ratio` (`[0.2, 0.5, 0.8]`).

## Repository Contents

- `ML_Assign._3_.ipynb` — Part 3 implementation notebook covering preprocessing, CV comparisons, regularization, tuning, held-out test evaluation, plots, and overfitting check.
- `Assignment_3_README.md` — Documentation for Part 3.

## How to Run

1. Ensure `bank.csv` is available at the configured `DATA_PATH` (or update `DATA_PATH` in the notebook to match your local environment).
2. Install required packages: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, and `xgboost`.
3. Open `ML_Assign._3_.ipynb` and run all cells sequentially.
