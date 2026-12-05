# County Health Outcomes · Machine Learning

Predicting the percentage of adults reporting **fair or poor health** from county-level health, socioeconomic, and environmental indicators.

This Python project compares six regression models using the **2018 County Health Rankings** dataset: **3,142 counties**, **28 predictors**, and an **80/20 train-test split**. It includes fold-local preprocessing, cross-validation, model diagnostics, and the original project report.

**Selected model:** Gradient Boosting · **Test RMSE:** 1.316 percentage points · **Test R²:** 0.929

![Actual versus predicted county health outcomes for six regression models](results/model_comparison.png)

## What this project demonstrates

- Data preparation from a multi-header Excel workbook with explicit schema checks.
- Comparison of Linear Regression, Ridge, Lasso, Elastic Net, Random Forest, and Gradient Boosting.
- Median imputation and regularized-model scaling inside scikit-learn pipelines to prevent preprocessing leakage.
- Five-fold cross-validation for model selection, followed by held-out test evaluation.
- Residual analysis, tree feature importance, and a learning curve restricted to training data.
- Reproducible output files, pinned dependencies, and regression checks for preprocessing isolation.

## Results

Models are ordered by mean **training CV RMSE**, which determines selection. Test RMSE and MAE are in percentage points; R² is unitless. CV standard deviation is across five folds, not a confidence interval.

| Model | CV RMSE ± std | Test RMSE | Test MAE | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Gradient Boosting** | **1.298 ± 0.050** | **1.316** | **0.932** | **0.929** |
| Random Forest | 1.405 ± 0.077 | 1.456 | 1.023 | 0.913 |
| Linear Regression | 1.437 ± 0.056 | 1.600 | 1.139 | 0.895 |
| Ridge Regression | 1.437 ± 0.056 | 1.601 | 1.139 | 0.894 |
| Elastic Net | 1.504 ± 0.064 | 1.715 | 1.155 | 0.879 |
| Lasso Regression | 1.511 ± 0.065 | 1.707 | 1.167 | 0.880 |

Full precision: [`model_results.csv`](results/model_results.csv). Input checksum, split sizes, and package versions: [`run_metadata.json`](results/run_metadata.json).

These are the results of the corrected implementation. The supplied PDF documents an earlier run; see [evaluation notes](docs/evaluation_notes.md) for the changes and original results.

## Run locally

Tested with **Python 3.14.3**. The pinned dependencies require Python 3.11 or newer.

```bash
git clone https://github.com/zaidmountahi05-dev/county-health-machine-learning.git
cd county-health-machine-learning
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Download the **2018 County Health Rankings National Data** `.xls` workbook using the [dataset instructions](data/README.md), then run:

```bash
python health_analysis.py --data "data/2018 County Health Rankings Data.xls"
```

The full run trains all six models and generates four charts, two CSV files, and run metadata in `results/`. It can take several minutes. To keep the committed results separate from a new run:

```bash
python health_analysis.py --data "path/to/workbook.xls" --output-dir "my-results"
```

Run the preprocessing regression checks (no dataset download required):

```bash
python -m unittest discover -s tests -v
```

## Model interpretation

![Gradient Boosting feature importance across the 28 predictors](results/feature_importance.png)

Physically unhealthy days is the strongest feature in the fitted Gradient Boosting model. Because this measure is closely related to self-reported health, its predictive contribution should be interpreted as association. Tree impurity importance is also affected by correlated predictors and is not a causal estimate.

Additional diagnostics: [residual analysis](results/residual_analysis.png) · [learning curve](results/learning_curve.png).

The updated learning curve shows a training-validation gap, suggesting overfitting.
Testing shallower trees or stronger regularization within training-only CV is a useful next step.

## Repository guide

| Path | Contents |
| --- | --- |
| `health_analysis.py` | Data loading, pipelines, evaluation, and plots |
| `requirements.txt` | Tested dependency versions |
| `data/README.md` | Official dataset source and download instructions |
| `results/` | Current metrics, plots, and run metadata |
| `docs/original_report.pdf` | Original project report |
| `docs/original_model_results.csv` | Metric table from the original run |
| `docs/evaluation_notes.md` | Methodology corrections and interpretation limits |
| `tests/` | Checks that held-out values do not affect fitted preprocessing |

## Scope and limitations

This is a county-level regression study, not an individual health prediction tool. A random county split does not establish generalization to unseen states or future years. The predictors combine measurements from different source years, and several are closely related health outcomes. Geographic validation, temporal validation, and permutation importance would be useful extensions.

## Data attribution

Data: **County Health Rankings & Roadmaps**, University of Wisconsin Population Health Institute, supported by the Robert Wood Johnson Foundation. See the [official 2018 data and documentation](https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation/national-data-documentation-2010-2023). The source workbook is downloaded separately and is not included in this repository.
