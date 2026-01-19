# Notebooks

This directory contains Jupyter notebooks for the M&A target prediction analysis.

## Notebook Status

| Notebook | Description | Status |
|----------|-------------|--------|
| `01_data_sanity.ipynb` | Data quality checks (Phase 0) | Executed |
| `02_baseline_model.ipynb` | Baseline ElasticNet model (Phase 2) | Executed |
| `03_feature_ablations.ipynb` | Timing buffer ablation for RavenPack (Phase 0.7) | Executed |
| `04_final_model_report.ipynb` | Final report with robustness checks (Phase 5) | Executed |

## Setup and Running the Notebooks

### Prerequisites

1. **Python 3.9+** is required

2. **Install all dependencies:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter nbconvert scipy statsmodels xgboost lightgbm openpyxl
   ```

   Or using pip with user install (if you don't have admin rights):
   ```bash
   pip install --user pandas numpy scikit-learn matplotlib seaborn jupyter nbconvert scipy statsmodels xgboost lightgbm openpyxl
   ```

3. **Verify installation:**
   ```bash
   python -c "import pandas, numpy, sklearn, matplotlib, seaborn, xgboost, lightgbm; print('All dependencies installed')"
   ```

### Running Notebooks

**Option 1: Interactive (Jupyter Notebook)**
```bash
cd notebooks
jupyter notebook
```
Then open and run each notebook in order (01 → 02 → 03 → 04).

**Option 2: Command Line (Batch Execution)**
```bash
# From the project root directory
jupyter nbconvert --to notebook --execute notebooks/01_data_sanity.ipynb --output 01_data_sanity.ipynb
jupyter nbconvert --to notebook --execute notebooks/02_baseline_model.ipynb --output 02_baseline_model.ipynb
jupyter nbconvert --to notebook --execute notebooks/03_feature_ablations.ipynb --output 03_feature_ablations.ipynb
jupyter nbconvert --to notebook --execute notebooks/04_final_model_report.ipynb --output 04_final_model_report.ipynb
```

**Option 3: Using Python -m jupyter (if jupyter not in PATH)**
```bash
# From project root
python -m jupyter nbconvert --to notebook --execute notebooks/01_data_sanity.ipynb --output 01_data_sanity.ipynb
```

## Notebook Order and Dependencies

Run notebooks in this order:

1. **01_data_sanity.ipynb** - Data quality checks, return sign verification, extreme value analysis
2. **02_baseline_model.ipynb** - ElasticNet baseline model training with walk-forward CV
3. **03_feature_ablations.ipynb** - RavenPack timing buffer ablation and label shuffle sanity check
4. **04_final_model_report.ipynb** - Final analysis with model comparison, robustness checks, and presentation figures

## Expected Outputs

After execution, outputs are saved to:
- `outputs/figures/` - Visualization PNGs (model comparison, precision-recall curves, etc.)
- `outputs/models/baseline/` - Model artifacts (feature_importance.csv, model_artifacts.json)

## Key Figures Generated

| Figure | Description | Location |
|--------|-------------|----------|
| `walk_forward_cv_results.png` | CV results by class weight | `outputs/figures/` |
| `precision_lift_curves.png` | P@K and Lift@K curves | `outputs/figures/` |
| `feature_importance_baseline.png` | Top 15 feature coefficients | `outputs/figures/` |
| `timing_buffer_ablation.png` | RavenPack timing analysis | `outputs/figures/` |
| `model_comparison_final.png` | ElasticNet vs XGBoost vs LightGBM | `outputs/figures/` |
| `precision_recall_curve.png` | PR curves for all models | `outputs/figures/` |

## Notes

- Notebooks use imports from `src/` via `sys.path.insert(0, str(PROJECT_ROOT))`
- Random seed is set to 42 throughout for reproducibility
- 2025 data is held out as a blind test set (no target labels available)
- Data files must be in `data/original/` directory

## Troubleshooting

**ImportError: No module named 'src'**
- Ensure you're running from the project root or notebooks directory
- Check that `sys.path.insert(0, str(PROJECT_ROOT))` is in the setup cell

**ValueError: Input X contains infinity**
- The src modules handle infinity values, but if you modify code, ensure inf → NaN → imputation

**xgboost/lightgbm not found**
- These are optional; notebook 04 will fail without them
- Install with: `pip install xgboost lightgbm`

---

*Last updated: 2026-01-18*
