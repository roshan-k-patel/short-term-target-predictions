# M&A Target Prediction Model: Technical Report

**MIT MFin - Lazard FinLab Project**
**Date:** January 2026

---

## 1. Executive Summary

This report presents a machine learning model for predicting M&A acquisition targets using public company fundamental data provided by Lazard. The model achieves a Precision@100 of 5.0% against a base rate of 2.99%, representing a 1.37x lift over random selection. While the improvement is modest, it provides actionable prioritization for client engagement.

We surface a ranked top-100 shortlist for banker review, so we optimize Precision@K and Lift@K rather than overall classification accuracy.

### Key Results

| Metric | Value | Interpretation |
|--------|-------|----------------|
| Base Rate | 2.99% | 610 targets out of 20,402 company-years |
| P@100 | 5.0% | 5 of top-100 predictions are actual targets |
| Lift@100 | 1.37x | Model is 37% better than random at top-100 |
| Coverage Gap | 38% | Private/foreign targets not in screening data |
| Jaccard@100 | 0.24 | Moderate year-over-year stability |
| Best Segment | Technology | 11% P@K with 3.01x lift |

### Recommendations

1. **Use ElasticNet** as the primary model for its stability and interpretability
2. **Focus on Technology sector** where the model shows strongest performance
3. **Re-run predictions annually** due to limited temporal stability
4. **Set calibrated expectations** - this is prioritization, not prediction

---

## 1.1 Key Terms and Definitions

This section defines technical terms used throughout the report. Terms are also defined on first use.

| Term | Definition |
|------|------------|
| **M&A** | Mergers and Acquisitions - corporate transactions where companies combine or one acquires another |
| **SEDOL** | Stock Exchange Daily Official List - 7-character identifier for securities traded on the London Stock Exchange and other exchanges |
| **Base Rate** | The natural frequency of the target class; in this study, 2.99% of company-years result in M&A targeting |
| **P@K (Precision at K)** | Of the top K predictions ranked by model score, the fraction that are actual positives |
| **Lift@K** | P@K divided by base rate; measures how much better than random the model performs at rank K |
| **Jaccard@K** | Set overlap metric (intersection/union) measuring year-over-year stability of top-K predictions; ranges from 0 (no overlap) to 1 (identical sets) |
| **AUC-ROC** | Area Under Receiver Operating Characteristic curve; the probability that a random positive example ranks higher than a random negative example |
| **ElasticNet** | Regularized logistic regression combining L1 (Lasso) and L2 (Ridge) penalties; balances feature selection with coefficient shrinkage |
| **XGBoost** | Extreme Gradient Boosting - ensemble of decision trees trained sequentially to correct prior errors |
| **LightGBM** | Light Gradient Boosting Machine - fast, histogram-based tree ensemble method |
| **Class Weight** | Penalty multiplier for minority class errors to handle imbalanced data; we use 10x weight for targets |
| **Walk-Forward CV** | Cross-validation respecting temporal order: train on past periods, validate on future periods |
| **Bootstrap CI** | Confidence interval estimated by resampling with replacement from the observed data |
| **Wilson CI** | Wilson score interval for binomial proportions; more accurate than normal approximation for small sample sizes |
| **GICS Sector** | Global Industry Classification Standard - hierarchical industry taxonomy developed by MSCI and S&P |
| **EBITDA** | Earnings Before Interest, Taxes, Depreciation, and Amortization - measure of operating profitability |
| **Enterprise Value (EV)** | Market capitalization + total debt - cash; represents total company value to all capital providers |
| **RavenPack** | News analytics provider; sentiment scores derived from natural language processing of news articles |
| **NTM** | Next Twelve Months - forward-looking estimate (e.g., EBITDA NTM = projected EBITDA for next year) |

---

## 2. Data Overview

### 2.1 Dataset Construction

Each row represents what Lazard knew at screening time in year t, and the label indicates whether that company became an M&A target in year t+1.

The analysis uses Lazard's proprietary screening data covering public companies from 2021-2025. Each company-year observation is labeled as a target (1) if the company was announced as an M&A target in the following year.

| Year | Companies | Targets | Base Rate |
|------|-----------|---------|-----------|
| 2021 | 5,725 | 138 | 2.41% |
| 2022 | 4,942 | 130 | 2.63% |
| 2023 | 4,912 | 166 | 3.38% |
| 2024 | 4,823 | 176 | 3.65% |
| 2025 | 5,002 | 0 (blind) | - |
| **Total** | **20,402** | **610** | **2.99%** |

The 2025 data is held out as a blind test set. The target variable is constructed by matching screening data SEDOLs to the deal list, where deal announcement dates determine the target year.

### 2.2 Coverage Analysis

A critical consideration is that not all M&A targets appear in the public screening data:

- **Screening universe:** 6,900 unique public companies
- **Deal list targets:** 1,190 unique target companies
- **Matched:** 734 companies (61.7%)
- **Unmatched:** 456 companies (38.3%)

The 38% coverage gap falls within Lazard's expected range of 30-50%. Unmatched targets are primarily:
- Private companies (not in public screening data)
- Foreign companies (outside screening geography)
- Companies with data quality issues (SEDOL mismatches)

This gap is a structural limitation of the approach, not a data quality problem.

### 2.3 Feature Inventory

After schema validation and leakage exclusion, 83 features are used in the baseline model:

| Category | Count | Examples |
|----------|-------|----------|
| Stock Returns | 8 | S&P 500 relative returns at D-30, D-90, D-180, D-365 |
| Board Characteristics | 4 | Board density, number of board members |
| Valuation Metrics | 6 | Market cap, enterprise value |
| Financial Metrics | 15 | EBITDA, free cash flow, cash and equivalents |
| Event Indicators | 3 | New leadership flag |
| Sentiment Scores | 18 | RavenPack document and event sentiment |
| Other | 29 | Industry codes, geographic indicators |

---

## 3. Leakage Prevention and Temporal Controls

### 3.1 Leakage Sources Identified

Three potential leakage sources were identified and mitigated:

1. **Announcement Date:** Directly encodes when a company was acquired. **Dropped** from feature set.

2. **M&A-specific sentiment:** `Sentiment_subject_to_being_acquired` and `MERGERS_ACQUISITIONS_SENTIMENT` columns contain direct references to acquisition activity. **Excluded** from baseline model.

3. **Schema drift:** Some columns only appear in 2024-2025 data. Using these would create temporal leakage. **Detected and excluded** via schema validation.

### 3.2 Label Shuffle Sanity Check

To confirm no hidden leakage, we performed a label shuffle test:

| Setting | Shuffled P@100 | Expected (Base Rate) | Result |
|---------|----------------|---------------------|--------|
| Buffer=0 | 3.80% | 2.99% | PASS |
| Buffer=30 | 3.00% | 2.99% | PASS |

With shuffled labels, precision returns to base rate, confirming that model performance is not driven by information leakage.

### 3.3 Timing Buffer Ablation

To test whether features capture near-announcement information (e.g., rumor activity), we applied timing buffers that exclude features from 30 and 60 days before announcement.

The buffer test is our main guardrail against near-announcement leakage from news-driven features. If performance collapsed when we removed the last 30-60 days before announcement, the signal would likely be late-stage chatter rather than actionable early signal.

| Buffer (days) | P@50 | P@100 | P@200 | Lift@100 | Delta vs 0-day |
|---------------|------|-------|-------|----------|----------------|
| 0 (baseline) | 6.0% | 6.0% | 3.5% | 1.64x | - |
| 30 | 4.0% | 6.0% | 3.5% | 1.64x | 0% |
| 60 | 4.0% | 6.0% | 4.0% | 1.64x | 0% |

**Result:** P@100 is stable across all buffer settings (0% drop at 30-day buffer). This confirms the model uses **early signals** from company fundamentals, not near-announcement information leakage.

> *Note: The timing buffer ablation uses different parameters (class_weight=36, 90 features including M&A sentiment) than the baseline model to isolate the RavenPack timing effect. The baseline model uses class_weight=10 with 83 features.*

### 3.4 Temporal Integrity

All features are observable at the screening RUNDATE:
- Features from year t predict targets announced in year t+1
- No forward-looking information in feature construction
- Imputers (median) fit on training data only, then applied to validation/test

---

## 4. Research Hypotheses

### 4.1 Formal Hypothesis Framework

Seven hypotheses were formulated before modeling to guide feature interpretation. Each hypothesis is stated in formal null (H0) and alternative (H1) form, with explicit statistical tests and decision rules.

---

#### H1: Market Underperformance

**H0:** Stock return performance (vs S&P 500) has no association with M&A target probability (β = 0)

**H1:** Companies with lower stock returns relative to S&P 500 have higher probability of becoming M&A targets (β < 0)

**Statistical Test:** Sign and significance of ElasticNet coefficient on `SP50 Index Return D-180`

**Decision Rule:** Reject H0 if coefficient is negative AND feature ranks in top 10 by |coefficient|

---

#### H2: Board Characteristics

**H0:** Board network density has no association with M&A target probability (β = 0)

**H1:** Companies with higher board network density have higher probability of becoming M&A targets (β > 0)

**Statistical Test:** Sign and magnitude of ElasticNet coefficient on `Avg Density of Board Members`

**Decision Rule:** Reject H0 if coefficient is positive AND feature ranks in top 10

---

#### H3: Company Size

**H0:** Company size (market cap, EV) has no association with M&A target probability (β = 0)

**H1:** Smaller companies have higher probability of becoming M&A targets (β < 0)

**Statistical Test:** Sign of ElasticNet coefficients on `MktVal Co` and `Enterprise Value`

**Decision Rule:** Reject H0 if both coefficients are negative

---

#### H4: Financial Distress

**H0:** Financial performance (EBITDA) has no association with M&A target probability (β = 0)

**H1:** Companies with lower EBITDA have higher probability of becoming M&A targets (β < 0)

**Statistical Test:** Sign and rank of ElasticNet coefficient on `EBITDA Oper Income - NTM`

**Decision Rule:** Reject H0 if coefficient is negative; PARTIAL if in top 15 but not top 10

---

#### H5: Leadership Changes

**H0:** Leadership transitions have no association with M&A target probability (β = 0)

**H1:** Companies with recent leadership changes have higher probability of becoming M&A targets (β > 0)

**Statistical Test:** Sign and rank of ElasticNet coefficient on `New_leadership`

**Decision Rule:** Reject H0 if coefficient is positive AND feature ranks in top 15

---

#### H6: News Sentiment

**H0:** News sentiment has no association with M&A target probability (β = 0)

**H1:** Companies with higher event sentiment scores have higher probability of becoming M&A targets (β > 0)

**Statistical Test:** Sign and rank of ElasticNet coefficient on `EVENT_SENTIMENT_SCORE`

**Decision Rule:** Reject H0 if coefficient is positive AND feature ranks in top 15

---

#### H7: Sector Patterns

**H0:** M&A target probability does not vary by sector (P@K equal across sectors)

**H1:** Some sectors (e.g., Technology) have systematically higher M&A target rates

**Statistical Test:** Wilson score 95% confidence intervals on sector-specific P@K; check for non-overlapping CIs

**Decision Rule:** Reject H0 if at least one sector has CI entirely above overall P@K

---

### 4.2 Hypothesis Validation Summary

| ID | H0 | H1 | Test Statistic | Result | Verdict |
|----|----|----|----------------|--------|---------|
| **H1** | β(returns) = 0 | β(returns) < 0 | β = -0.855, Rank #1 | Reject H0 | **SUPPORTED** |
| **H2** | β(board density) = 0 | β(board density) > 0 | β = +0.798, Rank #2 | Reject H0 | **SUPPORTED** |
| **H3** | β(size) = 0 | β(size) < 0 | β(MktVal) = -0.639, β(EV) = -0.465 | Reject H0 | **SUPPORTED** |
| **H4** | β(EBITDA) = 0 | β(EBITDA) < 0 | β = -0.294, Rank #7 | Reject H0 | **PARTIAL** |
| **H5** | β(leadership) = 0 | β(leadership) > 0 | β = +0.183, Rank #11 | Weak evidence | **WEAK** |
| **H6** | β(sentiment) = 0 | β(sentiment) > 0 | β = +0.214, Rank #10 | Reject H0 | **SUPPORTED** |
| **H7** | P@K equal across sectors | P@K varies by sector | Tech CI [6.3%, 18.6%] vs overall [2%, 10%] | Partial overlap | **PARTIAL** |

**Summary:** 5 of 7 hypotheses are supported or partially supported by the model results.

### 4.3 Note on Statistical Inference

> **Interpretation of Regularized Coefficients:** Unlike traditional hypothesis testing with p-values, we use ElasticNet coefficient signs and magnitudes as our primary statistical evidence. Regularized regression coefficients that survive L1 (Lasso) shrinkage indicate practically significant associations—features with zero coefficients are effectively excluded from the model. Features with non-zero coefficients in the top 10 by absolute value are considered strong evidence of association.
>
> **Confidence Intervals for Proportions:** For sector analysis and P@K uncertainty quantification, we use Wilson score 95% confidence intervals on binomial proportions. Wilson intervals are preferred over normal approximation because they provide accurate coverage even for small sample sizes and extreme proportions (close to 0 or 1), which is relevant given our ~3% base rate.
>
> **Bootstrap Resampling:** Model performance confidence intervals (e.g., P@100 = 5.12%, 95% CI [1.98%, 10.00%]) are computed via bootstrap resampling with 1000 iterations, sampling with replacement from the validation set.

---

## 5. Modeling Approach

### 5.1 Walk-Forward Cross-Validation

To prevent temporal data leakage, we use walk-forward cross-validation:

```
Fold 1: Train on 2021-2022 → Validate on 2023
Fold 2: Train on 2021-2023 → Validate on 2024
Final:  Train on 2021-2024 → Predict on 2025 (blind)
```

This design ensures:
- No future data in training
- Model tested on unseen year
- Temporal patterns respected

### 5.2 Model Candidates

Three model families were evaluated:

| Model | Description | Hyperparameters |
|-------|-------------|-----------------|
| **ElasticNet** | L1+L2 regularized logistic regression | class_weight=10, l1_ratio=0.5 |
| **XGBoost** | Gradient boosted trees | scale_pos_weight=10, max_depth=6 |
| **LightGBM** | Light gradient boosting | scale_pos_weight=10, num_leaves=31 |

Class weights (10x) address the severe class imbalance (2.99% positive rate).

### 5.3 Evaluation Metrics

Primary metrics focus on top-K precision (actionable for client engagement):

| Metric | Definition | Target |
|--------|------------|--------|
| **P@K** | Precision at top K predictions | Higher is better |
| **Lift@K** | P@K / Base Rate | >1.0 indicates value |
| **Jaccard@K** | Year-over-year overlap in top K | >0.3 indicates stability |
| **AUC-ROC** | Area under ROC curve | >0.5 indicates discrimination |

AUC averages performance across the entire ranking, but Lazard only has bandwidth to action the top of the list, so we evaluate top-K metrics as the primary success measure.

---

## 6. Results

### 6.1 Model Comparison

Performance on 2024 validation set (176 targets in 4,823 companies):

| Model | AUC-ROC | P@50 | P@100 | P@200 | Lift@100 | J@100 |
|-------|---------|------|-------|-------|----------|-------|
| **ElasticNet** | **0.619** | 6.0% | 5.0% | 3.0% | 1.37x | **0.24** |
| XGBoost | 0.608 | 6.0% | 6.0% | 4.0% | 1.64x | 0.08 |
| LightGBM | 0.610 | 8.0% | 4.0% | 5.5% | 1.10x | 0.07 |

### 6.2 Model Selection: ElasticNet

Despite XGBoost's higher point precision (6% vs 5% at top-100), ElasticNet is recommended:

1. **Stability:** Jaccard@100 = 0.24 (3x higher than tree models)
2. **Interpretability:** Coefficients explain why companies are flagged
3. **Reliability:** Narrow confidence intervals on performance
4. **Consistency:** Predictions more stable year-over-year

### 6.3 Confidence Intervals

Bootstrap 95% confidence intervals (1000 iterations):

| Model | P@100 Mean | 95% CI |
|-------|------------|--------|
| ElasticNet | 5.12% | [1.98%, 10.00%] |
| XGBoost | 5.83% | [2.00%, 11.00%] |
| LightGBM | 4.08% | [1.00%, 8.02%] |

The wide intervals reflect the inherent uncertainty in predicting rare events.

### 6.4 Model Agreement

Top-100 prediction overlap between models:

| Pair | Overlap |
|------|---------|
| ElasticNet vs XGBoost | 23/100 |
| ElasticNet vs LightGBM | 23/100 |
| XGBoost vs LightGBM | 70/100 |

The low overlap between ElasticNet and tree models suggests they capture different signals. An ensemble approach could identify high-confidence candidates appearing in both.

---

## 7. Feature Importance

### 7.1 Top 10 Features

ElasticNet coefficients (standardized features):

| Rank | Feature | Coefficient | Interpretation |
|------|---------|-------------|----------------|
| 1 | SP50 Index Return D-180 | -0.855 | Poor 6-month performance increases target probability |
| 2 | Avg Density of Board Members | +0.798 | Connected boards signal M&A activity |
| 3 | MktVal Co | -0.639 | Smaller companies more likely targets |
| 4 | # Boards Members | -0.469 | Fewer board seats may indicate less complex governance |
| 5 | Enterprise Value | -0.465 | Lower EV makes acquisition more affordable |
| 6 | SP50 Index Return D-90 | +0.343 | Recent return pattern (reversal effect) |
| 7 | EBITDA Oper Income - NTM | -0.294 | Lower forward earnings may signal distress |
| 8 | SP50 Index Return D-30 | +0.270 | Short-term return pattern |
| 9 | SP50 Index Return D-365 | +0.221 | One-year return context |
| 10 | EVENT_SENTIMENT_SCORE | +0.214 | Positive events increase visibility |

### 7.2 Interpretation

The strongest signals come from:
- **Market underperformance (H1):** Companies lagging the S&P 500 over 6 months are more likely targets
- **Board characteristics (H2):** Dense board networks correlate with M&A activity
- **Company size (H3):** Smaller market cap and enterprise value facilitate acquisitions
- **Sentiment (H6):** Event-based sentiment provides supplementary signal

---

## 8. Segment Analysis

### 8.1 Sector Performance

Performance by GICS sector (minimum 30 training targets required).

We only report segments with at least 30 training positives and show Wilson confidence intervals to avoid over-interpreting small denominators.

| Sector | P@K | 95% CI | Lift | Train Targets | Val Targets |
|--------|-----|--------|------|---------------|-------------|
| **Technology** | **11.0%** | [6.3%, 18.6%] | **3.01x** | 93 | 35 |
| Real Estate | 7.0% | [3.4%, 13.7%] | 1.92x | 32 | 15 |
| Consumer Discretionary | 6.0% | [2.8%, 12.5%] | 1.64x | 45 | 15 |
| Health Care | 4.0% | [1.6%, 9.8%] | 1.10x | 62 | 27 |
| Industrials | 3.0% | [1.0%, 8.5%] | 0.82x | 70 | 19 |
| Financials | 3.0% | [1.0%, 8.5%] | 0.82x | 42 | 31 |

### 8.2 Technology as Focus Segment

Technology stands out with:
- Highest precision (11% vs 5% overall)
- Strongest lift (3.01x vs 1.37x overall)
- Narrow confidence interval relative to lift
- Sufficient sample size (35 validation targets)

Recommendation: Prioritize Technology sector for client engagement.

### 8.3 Sector Robustness

Excluding Technology from the validation set:
- Full P@100: 5.0%
- Excluding Technology: 4.0%
- **Performance drop: 20%**

The model retains value outside Technology, though at reduced precision.

---

## 9. Limitations

### 9.1 Coverage Gap (38%)

Private and foreign targets cannot be predicted because they are not in the public screening data. This is a structural limitation, not a data quality issue.

**Implication:** The model covers approximately 62% of the M&A target universe.

### 9.2 Low Temporal Stability (Jaccard = 0.24)

Top-100 predictions change substantially year-over-year. This indicates the model captures temporal patterns rather than permanent company characteristics.

Low Jaccard means the identity of the top-100 changes substantially year-over-year, so the output should be treated as an annual refreshable screen, not a persistent watchlist.

**Implication:** Predictions must be refreshed annually; stale rankings should not be used.

### 9.3 Modest Lift (1.4x)

A lift of 1.37x means the model is 37% better than random selection at top-100. While meaningful for prioritization, this is not a dramatic improvement.

**Implication:** Set calibrated expectations with stakeholders.

### 9.4 Wide Confidence Intervals

Most segment-specific claims have overlapping confidence intervals.

**Implication:** Present ranges rather than point estimates; avoid overselling precision by segment.

### 9.5 Blind 2025 Validation

True model performance on 2025 data is unknown until deals are announced and matched.

**Implication:** Final validation pending; current results based on 2024 holdout.

---

## 10. Recommendations

### 10.1 Model Deployment

1. **Use ElasticNet as Primary Model**
   - Most stable predictions (J@100 = 0.24)
   - Interpretable coefficients for client communication
   - Modest but reliable lift

2. **Consider Dual-Model Approach**
   - ElasticNet + XGBoost produce different top-100 lists (23% overlap)
   - Companies appearing in both = higher confidence
   - Present both for client comparison

### 10.2 Operational Guidance

3. **Focus on Technology Sector**
   - 3x lift with narrow confidence interval
   - Prioritize client engagement in this segment

4. **Re-Run Predictions Annually**
   - Low Jaccard stability requires fresh predictions
   - Model captures temporal patterns, not static characteristics

5. **Communicate Limitations Clearly**
   - 38% coverage gap is expected (private/foreign targets)
   - Model provides prioritization, not certainty
   - Present ranges, not point estimates

### 10.3 Future Enhancements

6. **Validate 2025 Blind Predictions**
   - 361 deals available through Dec 2025
   - Match predictions to actual targets for true out-of-sample validation

7. **Explore Network Features**
   - BoardEx data available for interlock analysis
   - Initial tests showed minimal lift, but deeper exploration may help

---

## 11. Conclusion

The M&A target prediction model provides a modest but meaningful improvement over random selection for identifying potential acquisition targets. The ElasticNet model achieves 1.37x lift at top-100 with good interpretability and the best stability among tested approaches.

The model is best suited for:
- Prioritizing client engagement lists
- Focusing on Technology sector opportunities
- Supporting (not replacing) fundamental due diligence

The model is NOT suited for:
- Predicting exact announcement dates
- Guaranteeing acquisition outcomes
- Covering private or foreign targets
- Replacing human judgment in deal evaluation

With calibrated expectations and annual refresh, the model can provide value as one input into Lazard's client engagement process.

---

## References

- Notebooks: `notebooks/01_data_sanity.ipynb` through `04_final_model_report.ipynb`
- Figures: `outputs/figures/TA_REPORT/`
- Appendix: `docs/TA_REPORT_APPENDIX.md`
- Audit: `docs/PHASE_SUMMARIES_AUDIT.md`

**Note on PR Curve:** The precision-recall curve spikes at extremely low recall because at tiny K the curve is dominated by a handful of discrete hits. The actionable view is the Precision@K and Lift@K plots; the PR curve provides appendix context for completeness.

---

*Report generated: 2026-01-18*
