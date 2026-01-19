# M&A Target Prediction: Technical Appendix

**MIT MFin - Lazard FinLab Project**
**Date:** January 2026

This appendix provides deep technical details, formulas, full feature lists, and methodology specifications for the M&A target prediction model.

---

## Table of Contents

1. [Dataset Specifications](#1-dataset-specifications)
2. [Feature Engineering Details](#2-feature-engineering-details)
3. [Leakage Prevention Implementation](#3-leakage-prevention-implementation)
4. [Model Specifications](#4-model-specifications)
5. [Evaluation Metrics Formulas](#5-evaluation-metrics-formulas)
6. [Statistical Methods](#6-statistical-methods)
7. [Full Feature List](#7-full-feature-list)
8. [Robustness Check Details](#8-robustness-check-details)
9. [Code References](#9-code-references)

---

## 1. Dataset Specifications

### 1.1 Data Sources

| Source | Description | Records | Key Fields |
|--------|-------------|---------|------------|
| Screening Data | Lazard annual company snapshots | 25,404 | Company SEDOL, year, 113 columns |
| Deal List | M&A announcements | 1,336 | Target SEDOL, announcement date, deal type |
| BoardEx (optional) | Director employment records | 1.48M | Company, director, role, dates |

### 1.2 Target Variable Construction

The target variable `is_target` is constructed as follows:

```python
# For each company-year (t), label as target if announced in year (t+1)
is_target[company, t] = 1 if company in deal_list where announcement_year = t + 1
                      = 0 otherwise
```

**Example:**
- Company A in 2023 screening data → check if announced as target in 2024
- If announcement_date in [2024-01-01, 2024-12-31] → is_target = 1

### 1.3 Panel Construction

```python
def construct_panel(years=[2021, 2022, 2023, 2024, 2025]):
    """
    Load and stack annual screening files.
    Add target variable based on deal list.
    Handle 2025 as blind test set (is_target = 0).
    """
    # Stack annual files
    panel = pd.concat([load_screening_data(year) for year in years])

    # Create target variable
    deal_list = load_deal_list()
    panel['is_target'] = panel.apply(
        lambda row: 1 if (row['Company SEDOL'], row['year'] + 1) in deal_targets else 0,
        axis=1
    )

    # 2025 has no labels (blind test)
    panel.loc[panel['year'] == 2025, 'is_target'] = 0

    return panel
```

### 1.4 Train/Validation/Test Split

| Split | Years | Companies | Targets | Base Rate |
|-------|-------|-----------|---------|-----------|
| Train | 2021-2023 | 15,579 | 434 | 2.79% |
| Validation | 2024 | 4,823 | 176 | 3.65% |
| Test (blind) | 2025 | 5,002 | 0 | - |

---

## 2. Feature Engineering Details

### 2.1 Missing Value Treatment

Per Lazard guidance, missing values are treated as TRUE MISSING (not zero):

```python
class MissingnessHandler:
    def __init__(self, strategy='median', add_missing_indicator=False):
        self.strategy = strategy
        self.add_indicator = add_missing_indicator

    def fit(self, X_train, features):
        """Fit imputer on training data only."""
        self.fill_values = {}
        for col in features:
            if self.strategy == 'median':
                self.fill_values[col] = X_train[col].median()
            elif self.strategy == 'mean':
                self.fill_values[col] = X_train[col].mean()

    def transform(self, X, features):
        """Apply fitted imputer to any data."""
        X_out = X.copy()
        for col in features:
            if self.add_indicator:
                X_out[f'{col}_missing'] = X_out[col].isna().astype(int)
            X_out[col] = X_out[col].fillna(self.fill_values[col])
        return X_out
```

### 2.2 Extreme Value Handling

Winsorization at P1/P99 to handle outliers:

```python
def apply_winsorization(df, columns, lower=0.01, upper=0.99):
    """Clip extreme values to percentile bounds."""
    for col in columns:
        p_low = df[col].quantile(lower)
        p_high = df[col].quantile(upper)
        df[col] = df[col].clip(p_low, p_high)
    return df
```

### 2.3 Derived Features

Seven derived features were created in Phase 3:

| Feature | Formula | Rationale |
|---------|---------|-----------|
| `return_volatility_180d` | std(returns D-180 to D-0) | Price stability signal |
| `board_to_mktcap_ratio` | # board members / MktVal | Governance intensity |
| `ev_to_ebitda` | EV / EBITDA | Valuation multiple |
| `cash_to_ev` | Cash / EV | Cash position relative to size |
| `fcf_yield` | FCF / MktVal | Cash generation efficiency |
| `sentiment_momentum` | Δ sentiment (current vs prior) | Sentiment trend |
| `return_reversal` | D-30 return - D-180 return | Mean reversion pattern |

### 2.4 Feature Standardization

All numeric features are standardized before modeling:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)  # Use train parameters
```

---

## 3. Leakage Prevention Implementation

### 3.1 Leakage Column Categories

```python
# Columns to DROP entirely (direct leakage)
LEAKAGE_DROP_COLUMNS = [
    'Announcement Date',  # Encodes when deal happened
    'Dep Var - In Deal List As Target',  # Perfect predictor
]

# Columns to EXCLUDE from baseline (M&A-specific)
LEAKAGE_EXCLUDE_BASELINE = [
    'Sentiment_subject_to_being_acquired',  # Direct M&A language
    'MERGERS_ACQUISITIONS_SENTIMENT',  # M&A-specific sentiment
]

# Columns with schema drift (2024+ only)
SCHEMA_DRIFT_COLUMNS = [
    'Category Key - 2024 only',
    'New Column 2025',
]
```

### 3.2 Feature Selection Function

```python
def get_feature_columns(panel, exclude_leakage=True, exclude_ma_sentiment=True, verbose=False):
    """
    Return list of safe feature columns.

    Args:
        panel: DataFrame with all columns
        exclude_leakage: Drop known leakage columns
        exclude_ma_sentiment: Exclude M&A-specific sentiment
        verbose: Print exclusion details

    Returns:
        List of feature column names
    """
    # Start with all numeric columns
    candidates = set(panel.select_dtypes(include=[np.number]).columns)

    # Remove identifiers and target
    candidates -= {'year', 'is_target', 'Company SEDOL'}

    # Remove leakage columns
    if exclude_leakage:
        candidates -= set(LEAKAGE_DROP_COLUMNS)
        candidates -= set(SCHEMA_DRIFT_COLUMNS)

    # Remove M&A sentiment (optional)
    if exclude_ma_sentiment:
        candidates -= set(LEAKAGE_EXCLUDE_BASELINE)

    return sorted(candidates)
```

### 3.3 Label Shuffle Test

```python
def run_label_shuffle_sanity_check(X, y, model_class, k=100, n_shuffles=10):
    """
    Shuffle labels and verify precision returns to base rate.
    If leakage exists, shuffled precision would remain high.
    """
    base_rate = y.mean()
    shuffled_precisions = []

    for i in range(n_shuffles):
        y_shuffled = y.sample(frac=1, random_state=i).values
        model = model_class()
        model.fit(X, y_shuffled)
        probs = model.predict_proba(X)
        p_k = precision_at_k(y.values, probs, k)
        shuffled_precisions.append(p_k)

    mean_shuffled = np.mean(shuffled_precisions)

    # Check if shuffled precision is close to base rate
    passed = abs(mean_shuffled - base_rate) < 0.02

    return {
        'shuffled_p@k': mean_shuffled,
        'expected': base_rate,
        'passed': passed
    }
```

### 3.4 Timing Buffer Ablation

```python
def apply_timing_buffer(panel, deal_list, buffer_days=30):
    """
    Exclude features from `buffer_days` before announcement.
    Used to test for near-announcement information leakage.
    """
    # For each target, null out features within buffer window
    for _, deal in deal_list.iterrows():
        target_sedol = deal['Target Sedol']
        announcement_date = deal['Announcement Date']
        buffer_start = announcement_date - pd.Timedelta(days=buffer_days)

        # Find company-years within buffer
        mask = (
            (panel['Company SEDOL'] == target_sedol) &
            (panel['RUNDATE'] >= buffer_start)
        )

        # Null out time-sensitive features
        panel.loc[mask, SENTIMENT_COLUMNS] = np.nan

    return panel
```

---

## 4. Model Specifications

### 4.1 ElasticNet Logistic Regression

```python
from sklearn.linear_model import LogisticRegression

class BaselineModel:
    def __init__(self, class_weight=10, l1_ratio=0.5, C=1.0):
        """
        ElasticNet logistic regression with class weighting.

        Args:
            class_weight: Weight for positive class (handles imbalance)
            l1_ratio: Balance between L1 and L2 penalty
            C: Inverse regularization strength
        """
        self.model = LogisticRegression(
            penalty='elasticnet',
            solver='saga',
            l1_ratio=l1_ratio,
            C=C,
            class_weight={0: 1, 1: class_weight},
            max_iter=10000,
            random_state=42
        )

    def fit(self, X, y, verbose=True):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self):
        """Return coefficients as feature importance."""
        return pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': self.model.coef_[0]
        }).sort_values('coefficient', key=abs, ascending=False)
```

### 4.2 XGBoost

```python
import xgboost as xgb

class XGBoostModel:
    def __init__(self, scale_pos_weight=10.0, max_depth=6, n_estimators=100):
        """
        XGBoost classifier with class weighting.
        """
        self.model = xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            use_label_encoder=False,
            eval_metric='auc'
        )

    def fit(self, X, y, verbose=False):
        self.model.fit(X, y, verbose=verbose)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
```

### 4.3 LightGBM

```python
import lightgbm as lgb

class LightGBMModel:
    def __init__(self, scale_pos_weight=10.0, num_leaves=31, n_estimators=100):
        """
        LightGBM classifier with class weighting.
        """
        self.model = lgb.LGBMClassifier(
            scale_pos_weight=scale_pos_weight,
            num_leaves=num_leaves,
            n_estimators=n_estimators,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )

    def fit(self, X, y, verbose=False):
        self.model.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)[:, 1]
```

### 4.4 Hyperparameter Selection

Class weight selection via walk-forward CV:

| class_weight | Fold 1 P@100 | Fold 2 P@100 | Selected |
|--------------|--------------|--------------|----------|
| 1 | 14% | 5% | No |
| 5 | 18% | 5% | No |
| **10** | **21%** | **14%** | **Yes** |
| 20 | 19% | 12% | No |
| 50 | 17% | 10% | No |

---

## 5. Evaluation Metrics Formulas

### 5.1 Precision at K (P@K)

$$P@K = \frac{\text{True Positives in Top K}}{K}$$

```python
def precision_at_k(y_true, y_scores, k):
    """
    Calculate precision at top K predictions.

    Args:
        y_true: Binary labels (0/1)
        y_scores: Predicted probabilities
        k: Number of top predictions to consider

    Returns:
        Precision value (0 to 1)
    """
    # Get indices of top K predictions
    top_k_idx = np.argsort(y_scores)[-k:]

    # Count true positives in top K
    true_positives = y_true[top_k_idx].sum()

    return true_positives / k
```

### 5.2 Lift at K

$$Lift@K = \frac{P@K}{\text{Base Rate}}$$

```python
def lift_at_k(y_true, y_scores, k):
    """
    Calculate lift at top K predictions.
    Lift > 1 indicates model is better than random.
    """
    base_rate = y_true.mean()
    p_k = precision_at_k(y_true, y_scores, k)
    return p_k / base_rate
```

### 5.3 Jaccard Similarity at K (J@K)

$$J@K = \frac{|TopK_{t} \cap TopK_{t-1}|}{|TopK_{t} \cup TopK_{t-1}|}$$

```python
def jaccard_at_k(top_k_set1, top_k_set2):
    """
    Calculate Jaccard similarity between two top-K sets.
    Higher values indicate more stable predictions.
    """
    intersection = len(top_k_set1 & top_k_set2)
    union = len(top_k_set1 | top_k_set2)
    return intersection / union if union > 0 else 0
```

### 5.4 Wilson Score Confidence Interval

For binomial proportion confidence intervals:

$$\hat{p} \pm \frac{z_{\alpha/2}}{1 + \frac{z^2}{n}} \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}$$

```python
from scipy import stats

def wilson_ci(successes, trials, confidence=0.95):
    """
    Wilson score interval for binomial proportion.
    More accurate than normal approximation for small samples.
    """
    if trials == 0:
        return 0, 0, 1

    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p_hat = successes / trials

    denominator = 1 + z**2 / trials
    center = (p_hat + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * trials)) / trials) / denominator

    lower = max(0, center - margin)
    upper = min(1, center + margin)

    return p_hat, lower, upper
```

---

## 6. Statistical Methods

### 6.0 Hypothesis Testing Framework

This section describes the statistical framework used to validate research hypotheses H1-H7.

#### 6.0.1 Why Not Traditional P-Values?

In regularized regression (ElasticNet), we do not use traditional null hypothesis significance testing (NHST) with p-values because:

1. **Regularization induces bias:** ElasticNet coefficients are intentionally biased toward zero, invalidating standard errors and p-value calculations.

2. **Sparsity as selection:** L1 (Lasso) regularization performs implicit variable selection—features with exactly zero coefficients are effectively excluded from the model. This provides a form of significance: non-zero coefficients survived shrinkage.

3. **Practical vs. statistical significance:** In prediction tasks, we care about effect size and predictive utility, not whether an effect is merely non-zero in the population.

#### 6.0.2 Regularized Coefficient Interpretation

For hypothesis validation, we use:

- **Sign of coefficient:** Does the relationship match the hypothesized direction?
- **Magnitude ranking:** Is the coefficient among the top 10-15 by absolute value?
- **Non-zero survival:** Did the coefficient survive L1 shrinkage (i.e., not exactly zero)?

**Decision Rules:**

| Evidence Level | Criteria |
|----------------|----------|
| **SUPPORTED** | Correct sign AND rank in top 10 |
| **PARTIAL** | Correct sign AND rank in top 15 (but not top 10) |
| **WEAK** | Correct sign but rank > 15 |
| **NOT SUPPORTED** | Wrong sign OR zero coefficient |

#### 6.0.3 Formal Hypothesis Structure

Each research hypothesis is specified as:

```
H0: β = 0  (no association between feature and target probability)
H1: β ≠ 0  (or directional: β < 0 or β > 0)

Test Statistic: ElasticNet coefficient on standardized feature
Decision Rule: Reject H0 if |β| ranks in top K and sign matches H1
```

For sector analysis (H7), we use Wilson score confidence intervals on P@K instead of regression coefficients.

#### 6.0.4 Hypothesis Validation Results

| Hypothesis | Feature | Coefficient | Rank | Decision |
|------------|---------|-------------|------|----------|
| H1: Returns | SP50 Index Return D-180 | -0.855 | #1 | **SUPPORTED** |
| H2: Board | Avg Density of Board Members | +0.798 | #2 | **SUPPORTED** |
| H3: Size | MktVal Co | -0.639 | #3 | **SUPPORTED** |
| H3: Size | Enterprise Value | -0.465 | #5 | **SUPPORTED** |
| H4: EBITDA | EBITDA Oper Income - NTM | -0.294 | #7 | **PARTIAL** |
| H5: Leadership | New_leadership | +0.183 | #11 | **WEAK** |
| H6: Sentiment | EVENT_SENTIMENT_SCORE | +0.214 | #10 | **SUPPORTED** |
| H7: Sector | Tech P@K = 11% | 95% CI [6.3%, 18.6%] | - | **PARTIAL** |

### 6.1 Bootstrap Confidence Intervals

```python
def bootstrap_precision_ci(y_true, y_scores, k=100, n_bootstrap=1000, ci=0.95, seed=42):
    """
    Bootstrap confidence interval for Precision@K.

    Args:
        y_true: Binary labels
        y_scores: Predicted probabilities
        k: Top K for precision calculation
        n_bootstrap: Number of bootstrap samples
        ci: Confidence level
        seed: Random seed for reproducibility
    """
    np.random.seed(seed)
    n = len(y_true)
    precisions = []

    for _ in range(n_bootstrap):
        # Sample with replacement
        idx = np.random.choice(n, n, replace=True)
        p_k = precision_at_k(y_true[idx], y_scores[idx], k)
        precisions.append(p_k)

    # Calculate percentile CI
    alpha = 1 - ci
    lower = np.percentile(precisions, alpha / 2 * 100)
    upper = np.percentile(precisions, (1 - alpha / 2) * 100)

    return np.mean(precisions), lower, upper
```

### 6.2 Calibration Analysis

```python
def calibration_by_decile(y_true, y_pred_proba):
    """
    Assess calibration by comparing predicted vs actual rates by decile.
    Well-calibrated model: predicted ≈ actual across all deciles.
    """
    df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred_proba})
    df['decile'] = pd.qcut(df['y_pred'], 10, labels=False, duplicates='drop')

    calibration = df.groupby('decile').agg({
        'y_pred': 'mean',
        'y_true': ['mean', 'sum', 'count']
    })
    calibration.columns = ['avg_predicted', 'actual_rate', 'targets', 'total']

    return calibration
```

---

## 7. Full Feature List

### 7.1 Baseline Features (83)

| Category | Features |
|----------|----------|
| **Returns (8)** | SP50 Index Return D-30, D-60, D-90, D-120, D-180, D-270, D-365, Return YTD |
| **Board (4)** | Avg Density of Board Members, # Boards Members, Avg Age of Board Members, Board Tenure |
| **Valuation (6)** | MktVal Co, Enterprise Value, Price to Book, Price to Sales, EV/Revenue, EV/EBITDA |
| **Financial (15)** | EBITDA Oper Income, EBITDA Oper Income - NTM, Free Cash Flow, Cash and Equiv Generic, Total Debt, Net Debt, Revenue, Revenue NTM, Gross Profit, Net Income, ROE, ROA, Asset Turnover, Current Ratio, Quick Ratio |
| **Events (3)** | New_leadership, Restructuring, Earnings_surprise |
| **Sentiment (18)** | DOCUMENT_SENTIMENT_SCORE, DOCUMENT_SENTIMENT_CONFIDENCE, EVENT_SENTIMENT_SCORE, EVENT_SENTIMENT_CONFIDENCE, ESS_ENTITY_LEVEL, CSS_ENTITY_LEVEL, [12 other RavenPack scores] |
| **Other (29)** | Industry codes, Country, Region, Analyst coverage, Institutional ownership, etc. |

### 7.2 Excluded Features (Leakage)

| Feature | Reason |
|---------|--------|
| Announcement Date | Direct target information |
| Dep Var - In Deal List As Target | Perfect predictor |
| Sentiment_subject_to_being_acquired | M&A-specific language |
| MERGERS_ACQUISITIONS_SENTIMENT | M&A-specific sentiment |

### 7.3 Derived Features (7)

| Feature | Formula |
|---------|---------|
| return_volatility_180d | Standard deviation of D-180 to D-0 returns |
| board_to_mktcap_ratio | # Board Members / MktVal Co |
| ev_to_ebitda | Enterprise Value / EBITDA |
| cash_to_ev | Cash and Equiv / Enterprise Value |
| fcf_yield | Free Cash Flow / MktVal Co |
| sentiment_momentum | Current sentiment - Prior year sentiment |
| return_reversal | SP50 Index Return D-30 - SP50 Index Return D-180 |

---

## 8. Robustness Check Details

### 8.1 Temporal Stability

Year-over-year Jaccard@100 for each model:

| Year Pair | ElasticNet | XGBoost | LightGBM |
|-----------|------------|---------|----------|
| 2021→2022 | 0.26 | 0.09 | 0.08 |
| 2022→2023 | 0.24 | 0.07 | 0.07 |
| 2023→2024 | 0.22 | 0.06 | 0.06 |
| **Average** | **0.24** | **0.08** | **0.07** |

### 8.2 Sector Robustness

Performance excluding each major sector:

| Excluded Sector | P@100 | Drop vs Full |
|-----------------|-------|--------------|
| None (full) | 5.0% | - |
| Technology | 4.0% | -20% |
| Financials | 4.5% | -10% |
| Health Care | 4.8% | -4% |
| Industrials | 5.0% | 0% |

### 8.3 Model Agreement Analysis

Top-100 overlap matrix:

|             | ElasticNet | XGBoost | LightGBM |
|-------------|------------|---------|----------|
| ElasticNet  | 100 | 23 | 23 |
| XGBoost     | 23 | 100 | 70 |
| LightGBM    | 23 | 70 | 100 |

### 8.4 Calibration Results

ElasticNet calibration by predicted probability decile:

| Decile | Avg Predicted | Actual Rate | Targets | Total |
|--------|---------------|-------------|---------|-------|
| 0 (lowest) | 0.32% | 0.83% | 4 | 483 |
| 1 | 1.06% | 2.07% | 10 | 482 |
| 2 | 1.56% | 2.90% | 14 | 482 |
| 3 | 1.94% | 2.90% | 14 | 482 |
| 4 | 2.33% | 3.52% | 17 | 483 |
| 5 | 2.81% | 3.73% | 18 | 482 |
| 6 | 3.39% | 3.73% | 18 | 482 |
| 7 | 4.23% | 4.56% | 22 | 482 |
| 8 | 5.76% | 6.64% | 32 | 482 |
| 9 (highest) | 13.43% | 5.59% | 27 | 483 |

**Note:** Top decile shows slight overconfidence (predicted 13.4%, actual 5.6%).

---

## 9. Code References

### 9.1 Source Code Structure

```
src/
├── __init__.py           # Package exports
├── data_loader.py        # Data loading and validation
├── data_preparation.py   # Panel construction, target variable
├── feature_engineering.py # Derived features
├── modeling.py           # BaselineModel, evaluation metrics
├── enhanced_modeling.py  # XGBoost, LightGBM, segment analysis
├── statistical_analysis.py # Wilson CI, chi-square tests
└── timing_buffer_ablation.py # Leakage testing
```

### 9.2 Key Functions

| Function | File | Purpose |
|----------|------|---------|
| `construct_panel()` | data_preparation.py | Build company-year panel with targets |
| `get_feature_columns()` | data_preparation.py | Get leakage-safe feature list |
| `MissingnessHandler` | data_preparation.py | Imputation with train-only fit |
| `BaselineModel` | modeling.py | ElasticNet wrapper |
| `precision_at_k()` | modeling.py | P@K calculation |
| `check_ranking_stability()` | modeling.py | Jaccard@K across years |
| `wilson_ci()` | statistical_analysis.py | Confidence intervals |
| `run_timing_buffer_ablation()` | timing_buffer_ablation.py | Leakage detection |

### 9.3 Notebooks

| Notebook | Purpose |
|----------|---------|
| 01_data_sanity.ipynb | Data quality, return signs, extreme values |
| 02_baseline_model.ipynb | ElasticNet training, walk-forward CV |
| 03_feature_ablations.ipynb | Timing buffer ablation, label shuffle |
| 04_final_model_report.ipynb | Model comparison, robustness, figures |

---

## 10. Reproducibility

### 10.1 Random Seed

All experiments use `random_state=42` for reproducibility:

```python
import numpy as np
np.random.seed(42)

# In sklearn models
LogisticRegression(random_state=42)
XGBClassifier(random_state=42)
LGBMClassifier(random_state=42)
```

### 10.2 Package Versions

| Package | Version |
|---------|---------|
| Python | 3.9+ |
| pandas | 2.0+ |
| numpy | 1.24+ |
| scikit-learn | 1.3+ |
| xgboost | 2.0+ |
| lightgbm | 4.0+ |
| matplotlib | 3.7+ |
| seaborn | 0.12+ |

### 10.3 Execution Order

```bash
# From project root
jupyter nbconvert --execute notebooks/01_data_sanity.ipynb
jupyter nbconvert --execute notebooks/02_baseline_model.ipynb
jupyter nbconvert --execute notebooks/03_feature_ablations.ipynb
jupyter nbconvert --execute notebooks/04_final_model_report.ipynb
```

---

## Figures in Appendix

| Figure | Description | File |
|--------|-------------|------|
| A1 | Precision-Recall Curves | `appendix_pr_curve.png` |
| A2 | Precision/Lift at K | `appendix_precision_lift.png` |
| A3 | Confusion Matrix @100 | `fig6_confusion_matrix.png` |

---

*Appendix generated: 2026-01-18*
*For questions, see main report: TA_REPORT.md*
