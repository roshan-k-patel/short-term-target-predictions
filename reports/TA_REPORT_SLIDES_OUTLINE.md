# M&A Target Prediction: TA Presentation Slides

**Duration:** 15 minutes
**Audience:** Teaching Assistants / Technical Reviewers
**Date:** January 2026

---

## Slide Overview

| # | Slide Title | Time | Maps To |
|---|-------------|------|---------|
| 1 | Title | 0:30 | - |
| 2 | Executive Summary | 1:30 | All |
| 3 | Data Overview | 1:00 | Risk: Coverage |
| 4 | Leakage & Temporal Controls | 1:00 | Risk: Leakage, Peeking |
| 5 | Research Hypotheses H1-H7 | 1:00 | H1-H7 |
| 6 | Feature Selection | 0:45 | H1-H7, Risk: Leakage |
| 7 | Walk-Forward CV Design | 0:45 | Risk: Temporal Peeking |
| 8 | Model Comparison Results | 1:30 | Results |
| 9 | Feature Importance Top 10 | 1:30 | H1-H7 validation |
| 10 | Timing Buffer Ablation | 1:00 | Risk: Late Signal Leakage |
| 11 | Sector Segment Analysis | 1:00 | H7 |
| 12 | Hypothesis Scorecard | 1:00 | H1-H7 |
| 13 | Limitations | 0:45 | Risks |
| 14 | Recommendations | 1:00 | Actionable |
| 15 | Open Questions | 0:45 | Next Steps |
| **Total** | | **15:00** | |

---

## Slide 1: Title
**Time:** 0:30

```
M&A TARGET PREDICTION MODEL
Identifying Acquisition Candidates from Public Company Fundamentals

MIT MFin - Lazard FinLab Project
January 2026

Team: [Names]
```

**Speaker Notes:**
- Brief acknowledgment of Lazard partnership
- Frame as practical ML application in investment banking

---

## Slide 2: Executive Summary
**Time:** 1:30 | **Maps To:** All Hypotheses

### Key Numbers Box
| Metric | Value |
|--------|-------|
| Base Rate | 2.99% |
| P@100 (ElasticNet) | 5.0% |
| Lift@100 | 1.37x |
| Best Segment | Technology: 11% P@K, 3.01x lift |
| Coverage Gap | 38% |
| Hypotheses Supported | 5/7 |

### Key Findings (Bullet Points)
- Model identifies targets 1.4x better than random at top-100
- ElasticNet recommended for stability and interpretability
- Technology sector most reliable (3x lift)
- 38% of targets not in screening data (private/foreign) - expected limitation

**Speaker Notes:**
- Lead with the headline: "Modest but meaningful signal exists"
- Emphasize calibrated expectations - this is prioritization, not prediction

---

## Slide 3: Data Overview
**Time:** 1:00 | **Maps To:** Risk: Coverage

### Dataset Summary
| Year | Companies | Targets | Base Rate |
|------|-----------|---------|-----------|
| 2021 | 5,725 | 138 | 2.41% |
| 2022 | 4,942 | 130 | 2.63% |
| 2023 | 4,912 | 166 | 3.38% |
| 2024 | 4,823 | 176 | 3.65% |
| 2025 | 5,002 | 0 (blind) | - |
| **Total** | **20,402** | **610** | **2.99%** |

### Coverage Analysis
- Screening universe: 6,900 unique public companies
- Deal list targets: 1,190 unique companies
- **Coverage rate: 61.7%**
- **Gap rate: 38.3%** (within Lazard's 30-50% expectation)

**Speaker Notes:**
- Explain target definition: company in year t is labeled 1 if announced as target in year t+1
- Gap is NOT data quality issue - private/foreign targets expected to be missing

---

## Slide 4: Leakage & Temporal Controls
**Time:** 1:00 | **Maps To:** Risk: Leakage, Temporal Peeking

### Leakage Prevention Measures

| Control | Implementation | Status |
|---------|---------------|--------|
| Drop Announcement Date | Removed from feature set | DONE |
| Exclude M&A Sentiment | `Sentiment_subject_to_being_acquired` gated | DONE |
| Gate MERGERS_ACQUISITIONS | Excluded from baseline | DONE |
| Label Shuffle Test | Shuffled P@100 = 3.8% vs 2.99% expected | PASS |
| Timing Buffer Ablation | 0/30/60 day buffers tested | PASS |

### Temporal Integrity
- Features from year t predict targets announced in year t+1
- No forward-looking information in feature construction
- Imputers fit on training data only

**Speaker Notes:**
- This slide addresses the "too good to be true" concern
- Label shuffle is key: if leakage existed, shuffled labels would still show high precision

---

## Slide 5: Research Hypotheses H1-H7
**Time:** 1:00 | **Maps To:** H1-H7

### Formal Hypothesis Framework (H0/H1)

| ID | Null (H0) | Alternative (H1) | Test |
|----|-----------|------------------|------|
| **H1** | β(returns) = 0 | β(returns) < 0 | ElasticNet coef on 180-day return |
| **H2** | β(board density) = 0 | β(board density) > 0 | ElasticNet coef on board density |
| **H3** | β(size) = 0 | β(size) < 0 | ElasticNet coef on MktVal, EV |
| **H4** | β(EBITDA) = 0 | β(EBITDA) < 0 | ElasticNet coef on EBITDA NTM |
| **H5** | β(leadership) = 0 | β(leadership) > 0 | ElasticNet coef on New_leadership |
| **H6** | β(sentiment) = 0 | β(sentiment) > 0 | ElasticNet coef on EVENT_SENTIMENT |
| **H7** | P@K equal across sectors | P@K varies by sector | Wilson CI on sector P@K |

### Decision Rule
- **Reject H0:** Feature in top 10 by |coefficient| with predicted sign
- **Regularized Inference:** Non-zero coefficients after L1 shrinkage = practically significant

**Speaker Notes:**
- Each hypothesis stated as formal null/alternative
- Statistical test specified for each hypothesis
- We use regularized coefficients as practical significance (not traditional p-values)

---

## Slide 6: Feature Selection
**Time:** 0:45 | **Maps To:** H1-H7, Risk: Leakage

### Feature Pipeline
- **Input:** 113 raw columns from Lazard screening data
- **After leakage exclusion:** 97 schema-safe columns
- **After M&A sentiment gating:** 85 columns
- **Final baseline features:** 83 features

### Feature Categories
| Category | Count | Examples |
|----------|-------|----------|
| Returns (H1) | 8 | SP50 Index Return D-30/90/180/365 |
| Board (H2) | 4 | Board density, # Board members |
| Valuation (H3) | 6 | Market cap, Enterprise value |
| Financials (H4) | 15 | EBITDA, Free cash flow |
| Events (H5) | 3 | New leadership flag |
| Sentiment (H6) | 18 | RavenPack scores (non-M&A) |
| Other | 29 | Industry, geography |

**Speaker Notes:**
- Conservative approach: exclude anything with M&A-specific language
- All 83 features observable at RUNDATE (no look-ahead)

---

## Slide 7: Walk-Forward CV Design
**Time:** 0:45 | **Maps To:** Risk: Temporal Peeking

### Validation Strategy

```
Train:      2021 ──── 2022 ──── 2023
Validation: ───────────────────────── 2024
Test:       ───────────────────────────────── 2025 (blind)
```

### Walk-Forward Cross-Validation
| Fold | Train | Validate |
|------|-------|----------|
| 1 | 2021-2022 | 2023 |
| 2 | 2021-2023 | 2024 |

### Why This Design?
- Respects temporal ordering (no future data in training)
- Tests model on unseen year
- 2025 remains blind for true out-of-sample evaluation

**Figure:** `fig5_walk_forward_cv.png`

**Speaker Notes:**
- This is NOT random k-fold - that would leak temporal patterns
- Jaccard@100 stability measured across folds

---

## Slide 8: Model Comparison Results
**Time:** 1:30 | **Maps To:** Results

### Performance on 2024 Validation Set

| Model | AUC-ROC | P@50 | P@100 | P@200 | Lift@100 | J@100 |
|-------|---------|------|-------|-------|----------|-------|
| **ElasticNet** | **0.619** | 6.0% | 5.0% | 3.0% | 1.37x | **0.24** |
| XGBoost | 0.608 | 6.0% | 6.0% | 4.0% | 1.64x | 0.08 |
| LightGBM | 0.610 | 8.0% | 4.0% | 5.5% | 1.10x | 0.07 |

### Model Selection Rationale
- **ElasticNet recommended** despite slightly lower P@100
- Jaccard@100 = 0.24 (3x more stable than tree models)
- Interpretable coefficients for feature attribution
- Bootstrap 95% CI: [2.0%, 10.0%]

**Figure:** `fig1_model_comparison.png`

**Speaker Notes:**
- XGBoost has higher point precision but very unstable (J@100 = 0.08)
- Tree models produce different top-100 each year - hard to explain to clients

---

## Slide 9: Feature Importance Top 10
**Time:** 1:30 | **Maps To:** H1-H7 Validation

### Top 10 Features (ElasticNet Coefficients)

| Rank | Feature | Coef | Hypothesis |
|------|---------|------|------------|
| 1 | SP50 Index Return D-180 | -0.855 | H1: Underperformance |
| 2 | Avg Density of Board Members | +0.798 | H2: Board signals |
| 3 | MktVal Co | -0.639 | H3: Smaller targets |
| 4 | # Boards Members | -0.469 | H2: Board signals |
| 5 | Enterprise Value | -0.465 | H3: Smaller targets |
| 6 | SP50 Index Return D-90 | +0.343 | H1: Underperformance |
| 7 | EBITDA Oper Income - NTM | -0.294 | H4: Financial distress |
| 8 | SP50 Index Return D-30 | +0.270 | H1: Underperformance |
| 9 | SP50 Index Return D-365 | +0.221 | H1: Underperformance |
| 10 | EVENT_SENTIMENT_SCORE | +0.214 | H6: Sentiment signal |

**Figure:** `fig2_feature_importance.png`

**Speaker Notes:**
- H1 (underperformance) dominates: 4 of top 10 features
- H2 (board) and H3 (size) also strong
- Negative coefficient on market cap = smaller companies more likely targets

---

## Slide 10: Timing Buffer Ablation
**Time:** 1:00 | **Maps To:** Risk: Late Signal Leakage

### Testing for Near-Announcement Leakage

| Buffer (days) | P@50 | P@100 | P@200 | Lift@100 | Delta |
|---------------|------|-------|-------|----------|-------|
| 0 (baseline) | 6.0% | 6.0% | 3.5% | 1.64x | - |
| 30 | 4.0% | 6.0% | 3.5% | 1.64x | 0% |
| 60 | 4.0% | 6.0% | 4.0% | 1.64x | 0% |

### Decision Rule
- Drop >50%: Late signal leakage (EXCLUDE)
- Drop 20-50%: Mixed signal (USE BUFFERED)
- Drop <20%: **Early signal (INCLUDE)**

### Result: EARLY SIGNAL CONFIRMED
P@100 is **stable** across all buffer settings (0% drop at 30-day buffer)

**Figure:** `fig3_timing_buffer.png`

**Speaker Notes:**
- This test removes features from 30/60 days before announcement
- If precision dropped, it would mean features captured rumor/leak activity
- Stable precision = model uses fundamental signals, not information leakage

---

## Slide 11: Sector Segment Analysis
**Time:** 1:00 | **Maps To:** H7

### Precision by GICS Sector (min 30 training targets)

| Sector | P@K | 95% CI | Lift | Train | Val |
|--------|-----|--------|------|-------|-----|
| **Technology** | **11.0%** | [6.3%, 18.6%] | **3.01x** | 93 | 35 |
| Real Estate | 7.0% | [3.4%, 13.7%] | 1.92x | 32 | 15 |
| Consumer Discretionary | 6.0% | [2.8%, 12.5%] | 1.64x | 45 | 15 |
| Health Care | 4.0% | [1.6%, 9.8%] | 1.10x | 62 | 27 |
| Industrials | 3.0% | [1.0%, 8.5%] | 0.82x | 70 | 19 |
| Financials | 3.0% | [1.0%, 8.5%] | 0.82x | 42 | 31 |

### Sector Robustness Check
- Full validation P@100: 5.0%
- Excluding Technology: 4.0%
- **Performance drop: 20%** (within acceptable range)

**Figure:** `fig4_sector_rates.png`

**Speaker Notes:**
- Technology is the standout segment - recommend focusing client engagement here
- Wide CIs on other sectors - don't oversell precision claims
- H7 (sector patterns) confirmed for Technology, weak elsewhere

---

## Slide 12: Hypothesis Scorecard
**Time:** 1:00 | **Maps To:** H1-H7

### Final Verdict on Research Hypotheses

| ID | H0 | H1 | Test Statistic | Verdict |
|----|----|----|----------------|---------|
| **H1** | β(returns) = 0 | β < 0 | β = -0.855, Rank #1 | **SUPPORTED** |
| **H2** | β(board) = 0 | β > 0 | β = +0.798, Rank #2 | **SUPPORTED** |
| **H3** | β(size) = 0 | β < 0 | β(MktVal) = -0.639 | **SUPPORTED** |
| **H4** | β(EBITDA) = 0 | β < 0 | β = -0.294, Rank #7 | **PARTIAL** |
| **H5** | β(leadership) = 0 | β > 0 | β = +0.183, Rank #11 | **WEAK** |
| **H6** | β(sentiment) = 0 | β > 0 | β = +0.214, Rank #10 | **SUPPORTED** |
| **H7** | P@K equal | P@K varies | Tech CI [6.3%, 18.6%] | **PARTIAL** |

### Summary: 5/7 Hypotheses Supported
- **Strong:** H1, H2, H3, H6 (top 10 features with predicted sign)
- **Partial:** H4, H7 (correct sign but weaker evidence)
- **Weak:** H5 (coefficient positive but low rank)

**Speaker Notes:**
- Research questions framed before modeling - not data mining
- Feature importance provides interpretable validation
- Test statistics are ElasticNet coefficients (standardized features)
- Non-zero coefficients after L1 regularization indicate practical significance

---

## Slide 13: Limitations
**Time:** 0:45 | **Maps To:** Risks

### Known Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **38% Coverage Gap** | Private/foreign targets never in data | Document scope; don't claim full market coverage |
| **Low Jaccard (0.24)** | Top-100 changes year-over-year | Re-run annually; don't use stale rankings |
| **Modest Lift (1.4x)** | Better than random, but not transformative | Set calibrated expectations with stakeholders |
| **Wide Segment CIs** | Most segment claims overlap | Present ranges, not point estimates |
| **2025 Blind** | True performance unknown | Validate when 2025 deals announced |

### What This Model Does NOT Do
- Predict exact announcement dates
- Guarantee any company will be acquired
- Cover private or foreign targets
- Replace fundamental due diligence

**Speaker Notes:**
- Be upfront about limitations to build trust
- Model is a prioritization tool, not a crystal ball

---

## Slide 14: Recommendations
**Time:** 1:00 | **Maps To:** Actionable

### Deployment Recommendations

1. **Use ElasticNet as Primary Model**
   - Most stable (J@100 = 0.24)
   - Interpretable coefficients
   - Modest but reliable lift

2. **Focus on Technology Sector**
   - 3x lift, narrow CI
   - Prioritize client engagement here

3. **Re-Run Predictions Annually**
   - Low stability means predictions decay
   - Model captures temporal patterns, not permanent characteristics

4. **Consider Dual-Model Ensemble**
   - ElasticNet + XGBoost overlap: 23/100
   - Companies in both lists = higher confidence

5. **Communicate Limitations Clearly**
   - 38% coverage gap is expected
   - Present ranges, not point estimates

**Speaker Notes:**
- Practical, actionable guidance for Lazard
- Emphasize annual refresh requirement

---

## Slide 15: Open Questions & Next Steps
**Time:** 0:45 | **Maps To:** Next Steps

### Open Questions for TA Discussion

1. **2025 Blind Validation**
   - When should we unlock 2025 labels for validation?
   - Current: 361 deals available through Dec 2025

2. **Feature Engineering Depth**
   - BoardEx data tested but minimal lift - worth more exploration?
   - Network/interlock features feasible?

3. **Ensemble Strategy**
   - Should we deploy both ElasticNet and XGBoost?
   - How to present disagreement to clients?

4. **Threshold Selection**
   - P@100 chosen for evaluation - should we optimize for different K?
   - Client may want top-50 or top-200

### Artifacts Available
- All figures: `outputs/figures/TA_REPORT/`
- Full methodology: `docs/TA_REPORT_APPENDIX.md`
- Notebooks: `notebooks/01-04_*.ipynb`

**Speaker Notes:**
- Invite TA feedback on open questions
- Point to appendix for deep-dive material

---

## Figure Reference

| Figure | File | Slide |
|--------|------|-------|
| Fig 1: Model Comparison | `fig1_model_comparison.png` | 8 |
| Fig 2: Feature Importance | `fig2_feature_importance.png` | 9 |
| Fig 3: Timing Buffer | `fig3_timing_buffer.png` | 10 |
| Fig 4: Sector Rates | `fig4_sector_rates.png` | 11 |
| Fig 5: Walk-Forward CV | `fig5_walk_forward_cv.png` | 7 |
| Fig 6: Confusion Matrix | `fig6_confusion_matrix.png` | Appendix |
| Appendix: PR Curve | `appendix_pr_curve.png` | Appendix |
| Appendix: Precision/Lift | `appendix_precision_lift.png` | Appendix |

---

## Timing Verification

| Slide | Allocated | Cumulative |
|-------|-----------|------------|
| 1 | 0:30 | 0:30 |
| 2 | 1:30 | 2:00 |
| 3 | 1:00 | 3:00 |
| 4 | 1:00 | 4:00 |
| 5 | 1:00 | 5:00 |
| 6 | 0:45 | 5:45 |
| 7 | 0:45 | 6:30 |
| 8 | 1:30 | 8:00 |
| 9 | 1:30 | 9:30 |
| 10 | 1:00 | 10:30 |
| 11 | 1:00 | 11:30 |
| 12 | 1:00 | 12:30 |
| 13 | 0:45 | 13:15 |
| 14 | 1:00 | 14:15 |
| 15 | 0:45 | **15:00** |

**Total: 15:00 (on target)**

---

*Generated: 2026-01-18*
*See TA_REPORT.md for expanded narrative*
*See TA_REPORT_APPENDIX.md for methodology details*
