# Beyond SHAP: Global Sensitivity Analysis for Credit Risk Models

> Applying Sobol, Morris, and FAST sensitivity methods to a gradient-boosted credit risk classifier — a deeper look at what drives model predictions beyond traditional feature importance.

---

## Overview

This project demonstrates **Global Sensitivity Analysis (GSA)** on a credit risk model trained on the German Credit dataset. While SHAP and permutation importance are widely used in the industry, GSA methods from the `SALib` library provide a fundamentally different lens: they decompose model output variance into contributions from individual features *and their interactions*.

Three complementary GSA methods are applied and compared:

| Method | What it measures |
|--------|-----------------|
| **Sobol** | First-order (S1) and total-order (ST) variance decomposition — quantifies interaction effects |
| **Morris** | Elementary Effects screening — identifies influential features and interaction-prone variables efficiently |
| **FAST** | Fourier Amplitude Sensitivity Test — an efficient alternative to Sobol for large feature spaces |

---

## Dataset

**German Credit Dataset** — 1,000 applicants, 19 features, binary target (`default`: 1 = default, 0 = good credit).

| Feature Group | Features |
|---------------|----------|
| Financial | Checking account status, savings account, credit history, loan amount, installment rate |
| Loan details | Loan duration, loan purpose, other installment plans |
| Personal | Age, personal status/gender, number of dependents |
| Employment | Employment duration, job category |
| Assets | Property owned, housing type, other debtors/guarantors |
| Administrative | Telephone registered, years at residence, existing credits |

Class distribution: **70% Good Credit / 30% Default** (imbalanced — addressed with SMOTE).

---

## Methodology

### 1. Exploratory Data Analysis
- Univariate distributions for all categorical and numeric features
- Bivariate analysis: numeric features vs. default status (overlapping histograms with mean-difference annotations)
- Default rate breakdown by each categorical feature

### 2. Model Training

A **Gradient Boosting Classifier** (scikit-learn) is trained as the base model, followed by an **XGBoost** variant for comparison after feature selection informed by sensitivity analysis.

**Class imbalance handling:** SMOTE oversampling applied to the training set only (no data leakage into the test set).

### 3. Sensitivity Analysis

Each GSA method samples the feature space within the 5th–95th percentile bounds of each feature (avoiding extrapolation beyond the training distribution). The model's predicted default probability is used as the output of interest.

**Problem definition:**
- 19 input variables
- Bounds: `[feature.quantile(0.05), feature.quantile(0.95)]` per feature
- Output: `model.predict_proba(X)[:, 1]` (default probability)

---

## Key Findings

### Sobol Analysis (N=1024 samples)

| Feature | S1 (Direct) | ST (Total) | Interaction |
|---------|-------------|------------|-------------|
| Checking Account Status | ~0.289 | ~0.433 | ~0.144 |
| Credit History | High | High | Significant |
| Loan Duration | Moderate | Moderate–High | Present |
| Applicant Age | Moderate | Moderate | Present |

- **Checking Account Status** is the dominant driver — its total effect (~43%) far exceeds its direct effect (~29%), revealing strong interactions with other features.
- **Number of Dependents** and **Existing Credits** contribute very little and are candidates for feature removal.

### Morris Analysis (50 trajectories, 4 levels)

- **μ\* (mean absolute effect)** ranks features by overall importance.
- **σ (standard deviation of effects)** identifies features whose influence is highly context-dependent (interaction-prone).
- Checking Account Status (μ\* ≈ 0.471) and Credit History (μ\* ≈ 0.290) are the top two — both show high σ, confirming their effects are amplified through interactions.

### Model Improvement

After dropping low-sensitivity features (`num_existing_credits`, `num_dependents`) and switching to XGBoost, the model achieved improved AUC-ROC on the held-out test set.

---

---

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn SALib xgboost
```

| Library | Purpose |
|---------|---------|
| `SALib` | Sobol, Morris, FAST sensitivity analysis |
| `scikit-learn` | GradientBoostingClassifier, train/test split, metrics |
| `imbalanced-learn` | SMOTE oversampling |
| `xgboost` | Improved classifier after feature selection |
| `matplotlib` / `seaborn` | Visualizations |

---

## Why Global Sensitivity Analysis?

| Technique | Scope | Interaction effects | Model-agnostic |
|-----------|-------|---------------------|----------------|
| SHAP | Local + global | Indirect (via SHAP interaction values) | Yes |
| Permutation Importance | Global | No | Yes |
| **Sobol GSA** | **Global** | **Explicit (S1 vs ST)** | **Yes** |
| **Morris GSA** | **Global (screening)** | **Explicit (via σ)** | **Yes** |
| **FAST** | **Global** | **Partial** | **Yes** |

GSA methods treat the model as a black box and vary inputs systematically across their full range — making them robust for understanding how features drive variance in predictions at a population level, not just at individual data points.

