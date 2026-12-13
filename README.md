# Credit Risk Detection

Predicting whether a loan will default, using an EDA notebook, five baseline classifiers, and two tuned gradient-boosting models (XGBoost and LightGBM), all built as scikit-learn Pipelines. The best model is explained with SHAP.

## 1. Problem

Lenders lose money when borrowers default. The goal is to predict, from a borrower's profile and loan details, whether a loan will **default** (`loan_status`: 0 = repaid, 1 = default), so that risky applications can be flagged early. This is a binary classification problem with imbalanced classes (about 22% defaults), so recall, precision, F1, ROC AUC and PR AUC matter more than accuracy.

## 2. Data

- **Source:** Credit Risk Dataset (`credit_risk_dataset.csv`), Kaggle
- **Size:** 32,581 rows and 12 columns (32,416 after cleaning)
- **Target:** `loan_status`, imbalanced at roughly 22% defaults

| Column | Description |
|---|---|
| `person_age` | Borrower age in years |
| `person_income` | Annual income |
| `person_home_ownership` | RENT, OWN, MORTGAGE or OTHER |
| `person_emp_length` | Years employed |
| `loan_intent` | Purpose of the loan |
| `loan_grade` | Lender risk grade, A (safest) to G (riskiest) |
| `loan_amnt` | Loan amount |
| `loan_int_rate` | Interest rate (%) |
| `loan_percent_income` | Loan amount divided by income |
| `cb_person_default_on_file` | Past default on credit bureau record (Y/N) |
| `cb_person_cred_hist_length` | Credit history length in years |
| `loan_status` | **Target**: 1 = default |

## 3. Approach

### 3.1 Exploratory data analysis
- Inspected shape, dtypes, summary statistics and unique values.
- Removed **165 duplicate rows**.
- Plotted a correlation heatmap, the target distribution, category counts, default rate per category, numeric features split by target, and scatter plots.

### 3.2 Missing values
- `person_emp_length`: 2.74% missing. `loan_int_rate`: 9.55% missing.
- Missingness in `loan_int_rate` is about 8 to 11% in every loan grade, so it does not appear to depend on grade.
- Filled with the **median**. The final models do this inside the Pipeline, so medians are learned from training data only.

### 3.3 Outliers
- Rows with age above 100 were removed.
- Employment length above 60 years was treated as an error and set to missing.
- Income was **capped at the 99th percentile** (225,000), which affected 322 rows.

### 3.4 Preprocessing Pipeline
| Columns | Transformation |
|---|---|
| Numeric features | Median imputation, then `StandardScaler` |
| `person_home_ownership`, `loan_intent` | `OneHotEncoder` |
| `loan_grade` | `OrdinalEncoder` (A to G) |
| `cb_person_default_on_file` | `OrdinalEncoder` (N, Y) |

The data is split 80/20 with a stratified `train_test_split`. After encoding there are 19 model features.

### 3.5 Models
- **Baselines:** Logistic Regression, Gaussian Naive Bayes, Random Forest, Gradient Boosting and SVM (RBF).
- **Boosting models:** XGBoost and LightGBM, each tuned with randomized search.

### 3.6 Handling class imbalance
About 22% of loans default, so the models are weighted rather than resampled. No rows are added or removed, and the test set keeps its natural class ratio.

| Model | Method |
|---|---|
| Logistic Regression, Random Forest, SVM, LightGBM | `class_weight="balanced"` |
| Gradient Boosting | Balanced sample weights |
| XGBoost | `scale_pos_weight` = repaid count / default count (about 3.6) |
| Naive Bayes | None |

Other measures: stratified train/test split, stratified 5-fold cross-validation, and tuning scored on average precision (PR AUC), which focuses on the default class. Weighting raises recall at the cost of precision. It does not change how well the model ranks borrowers.

### 3.7 Hyperparameter tuning
XGBoost and LightGBM were tuned with `RandomizedSearchCV` on the training data only: 30 random combinations, 5-fold stratified cross-validation, scored on average precision. The best model was refit on the full training set and evaluated once on the test set.

| Model | Searched | Best settings | Best CV PR AUC |
|---|---|---|---|
| XGBoost | `n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `reg_lambda` | 800 trees, learning rate 0.03, depth 6, min child weight 3, subsample 0.6, colsample 1.0, lambda 1 | 0.904 |
| LightGBM | `n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` | 600 trees, learning rate 0.03, 50 leaves, min child samples 20, subsample 0.8, colsample 0.7, lambda 0 | 0.905 |

The baselines keep fixed settings and were not tuned.

## 4. Results

**5-fold stratified cross-validation (training data, baselines)**

| Model | Recall | F1 | ROC AUC |
|---|---|---|---|
| Logistic Regression | 0.779 | 0.615 | 0.863 |
| Naive Bayes | 0.673 | 0.615 | 0.838 |
| Random Forest | 0.710 | 0.823 | 0.933 |
| Gradient Boosting | 0.722 | 0.827 | 0.937 |
| SVM | 0.771 | 0.739 | 0.909 |

**Held-out test set (6,483 loans, 0.5 probability cutoff)**

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| XGBoost (tuned) | 0.924 | 0.846 | 0.800 | 0.822 | **0.952** |
| LightGBM (tuned) | 0.925 | 0.853 | 0.795 | 0.823 | **0.952** |
| Gradient Boosting | 0.901 | 0.754 | 0.809 | 0.781 | 0.942 |
| Random Forest | 0.934 | 0.980 | 0.712 | 0.824 | 0.937 |
| SVM | 0.883 | 0.718 | 0.767 | 0.742 | 0.909 |
| Logistic Regression | 0.796 | 0.522 | 0.786 | 0.627 | 0.869 |
| Naive Bayes | 0.821 | 0.576 | 0.683 | 0.625 | 0.841 |

PR AUC (average precision) on the test set: XGBoost 0.910, LightGBM 0.910, Gradient Boosting 0.893. A model with no skill would score about 0.22, the default rate.

| Model | Missed defaults | False alarms |
|---|---|---|
| XGBoost (tuned) | 283 | 207 |
| LightGBM (tuned) | 291 | 194 |
| Gradient Boosting | 271 | 374 |

**Takeaways**
- **XGBoost and LightGBM** have the best ROC AUC and PR AUC. They are effectively tied, and either one is a fine choice.
- Compared with **Gradient Boosting**, the tuned models catch about the same share of defaults (recall about 0.80) with far fewer false alarms: precision rises from 0.75 to about 0.85.
- **Random Forest** has the highest precision and accuracy but misses more defaults (recall 0.71).
- **Logistic Regression** is a simple, interpretable baseline that still reaches a recall of about 0.79, but it flags many good borrowers as defaults.
- Accuracy alone is misleading with about 78% non-defaults, so recall, precision, F1, ROC AUC and PR AUC are the main metrics.

## 5. Explainability (SHAP)

SHAP values were computed with `TreeExplainer` on the tuned LightGBM classifier, using the preprocessed test set (6,483 loans by 19 features). Values are in log-odds: positive pushes a loan toward default. The notebook includes a bar plot and beeswarm plot for global importance and waterfall plots for individual loans.

Share of total mean absolute SHAP value, with one-hot columns summed back to their original feature:

| Feature | Share |
|---|---|
| `person_income` | 18% |
| `person_home_ownership` | 17% |
| `loan_grade` | 16% |
| `loan_percent_income` | 16% |
| `loan_intent` | 13% |
| `loan_int_rate` | 8% |
| `loan_amnt` | 5% |
| All others | 7% |

SHAP describes how the model uses each feature. It does not show that changing a feature would change a borrower's risk.

## 6. Limitations
- `loan_grade` and `loan_int_rate` are set by the lender, so they partly encode the lender's own risk assessment. Together they account for about a quarter of the SHAP importance.
- Outlier cleaning and the income cap were computed on the full dataset before the split, which is a small leak.
- Capped income no longer exactly matches `loan_percent_income`.
- Only XGBoost and LightGBM were tuned. The baselines use fixed settings, so part of the gap reflects tuning effort.
- All metrics use a 0.5 cutoff. No probability-threshold tuning has been done.
- Class weighting inflates predicted scores, so they should be calibrated before being read as default probabilities.
- The differences among the top models (about 0.01 AUC) come from a single train/test split.
- Age, income and home ownership are model inputs. No fairness testing has been done.

---

## Possible next steps
- Tune the decision threshold to trade precision against recall, ideally from the real cost of a missed default versus a false alarm.
- Calibrate the predicted probabilities.
- Try the model without `loan_grade` and `loan_int_rate` to reduce lender-assigned signal.
- Tune the baseline models with the same search for a like-for-like comparison.
- Compare class weighting with resampling such as SMOTE (inside the cross-validation folds).
- Run fairness checks across age and home-ownership groups.

## Tech stack
Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, matplotlib, seaborn

## How to run
```bash
git clone https://github.com/MaryamSoubky/Credit-Risk-ML.git
cd Credit-Risk-ML
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm shap jupyter
jupyter notebook Credit_Risk_Detection.ipynb
```
Download `credit_risk_dataset.csv` from Kaggle and place it next to the notebook. Update the path in the first data-loading cell, which currently points to `/content/credit_risk_dataset.csv` (Google Colab).

The randomized searches fit 150 models each and take a few minutes. LightGBM may print "X does not have valid feature names" warnings during cross-validation. They are harmless and do not affect results.

## Project structure
```
.
├── Credit_Risk_Detection.ipynb
├── credit_risk_dataset.csv
└── README.md
```
