# Slide Handover Package

**M&A Target Prediction Model - MIT MFin Lazard FinLab Project**
**Date:** January 2026

---

## Quick Start for Slides Team

1. **Start with:** `reports/TA_REPORT_SLIDES_OUTLINE.md` - 15-slide deck with timings and speaker notes
2. **Reference:** `reports/TA_REPORT.md` - Full technical report (542 lines)
3. **Figures:** Use the 8 curated figures in `figures/slides/` for the presentation

---

## Folder Structure

```
slide_handover/
├── README.md                    <- You are here
├── reports/
│   ├── TA_REPORT.md / .pdf      <- Primary technical report
│   ├── TA_REPORT_SLIDES_OUTLINE.md / .pdf  <- 15-slide deck outline
│   └── TA_REPORT_APPENDIX.md / .pdf    <- Technical deep-dive
├── figures/
│   ├── slides/                  <- 8 curated figures for presentation
│   │   ├── fig1_model_comparison.png    (Slide 8)
│   │   ├── fig2_feature_importance.png  (Slide 9)
│   │   ├── fig3_timing_buffer.png       (Slide 10)
│   │   ├── fig4_sector_rates.png        (Slide 11)
│   │   ├── fig5_walk_forward_cv.png     (Slide 7)
│   │   ├── fig6_confusion_matrix.png    (Appendix)
│   │   ├── appendix_pr_curve.png        (Appendix)
│   │   └── appendix_precision_lift.png  (Appendix)
│   └── eda/                     <- 16 supplementary EDA figures
├── model/
│   ├── model_artifacts.json     <- Hyperparameters, metrics, feature list
│   └── feature_importance.csv   <- 83 features with coefficients
├── data/
│   ├── predictions_2025_blind.csv   <- 2025 predictions (5,002 companies)
│   └── BASELINE_FEATURES.json       <- 83 feature definitions
└── notebooks/
    ├── README.md                <- Setup instructions
    ├── 01_data_sanity.ipynb     <- Data quality checks
    ├── 02_baseline_model.ipynb  <- ElasticNet training
    ├── 03_feature_ablations.ipynb   <- Timing buffer tests
    ├── 04_final_model_report.ipynb  <- Final model + all figures
    └── boardex_employment_analysis.ipynb
```

---

## Key Metrics for Slides

| Metric | Value |
|--------|-------|
| Base Rate | 2.99% (610/20,402) |
| P@100 | 5.0% |
| Lift@100 | 1.37x |
| AUC-ROC | 0.619 |
| Jaccard@100 | 0.24 |
| Best Segment | Tech: 11% P@K (3.01x lift) |
| Features | 83 |
| Coverage Gap | 38% (expected) |

---

## Hypothesis Results Summary

| ID | Hypothesis | Result |
|----|-----------|--------|
| H1 | Market Underperformance | SUPPORTED (Top feature) |
| H2 | Board Connectivity | SUPPORTED (Rank #2) |
| H3 | Company Size | SUPPORTED (Rank #3) |
| H4 | Financial Distress | PARTIAL (Rank #7) |
| H5 | Leadership Changes | WEAK (Rank #11) |
| H6 | News Sentiment | SUPPORTED (Rank #10) |
| H7 | Sector Patterns | PARTIAL (Tech standout) |

---

## Re-generating Figures

If you need to regenerate any figures:
1. See `notebooks/README.md` for setup instructions
2. Run `notebooks/04_final_model_report.ipynb` to regenerate all slide figures

---

*Package created: January 18, 2026*
