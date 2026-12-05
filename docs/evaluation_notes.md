# Evaluation and report provenance

[`original_report.pdf`](original_report.pdf) is the supplied project report.
[`original_model_results.csv`](original_model_results.csv) preserves its original run's metric table.
The PDF is historical documentation: its results and code appendix predate the evaluation corrections below.
Use the root README and `results/` for the current implementation and results.

## Corrections in the published implementation

- Split raw observations into 80% training and 20% test data before fitting preprocessing.
- Put median imputation and, for Ridge, Lasso, and Elastic Net, standardization inside each model's scikit-learn pipeline. Each cross-validation fold fits its own preprocessing.
- Select the model with the lowest mean five-fold training CV RMSE. Test metrics are reported for comparison and are not used for this selection.
- Compute the learning curve using only the training partition, with three-fold CV and fold-local preprocessing.
- Use the selected model for residual analysis. The feature-importance chart explicitly describes Gradient Boosting, regardless of which model is selected.
- Add a command-line interface, input validation, an import-safe entry point, dependency versions, and input/run metadata.

The six original estimator configurations and the random split seed (42) are retained.
Five-fold model comparison uses scikit-learn's non-shuffled KFold behavior.
CV RMSE is the mean of each fold's RMSE; CV standard deviation uses `ddof=0`.
The learning curve also averages fold RMSE values.
RMSE and MAE are measured in percentage points of adults reporting fair or poor health.

The original workflow fitted the imputer on the full dataset before splitting,
fitted scaling before cross-validation, and used the full dataset for its learning curve.
That allowed held-out observations to influence preprocessing and diagnostics.
The published metrics therefore should not be presented as an exact reproduction of the PDF's numbers.
The report's 3,143-row description includes one row removed because it has no target.

The regenerated learning curve shows a substantial gap between training and
validation RMSE. This differs from the PDF's interpretation of its earlier plot.
The current curve suggests overfitting; shallower trees or stronger regularization
are candidates for future training-only tuning. The original parameters were
retained here rather than tuned against the reported test partition.

## Interpretation limits

This is a descriptive county-level regression benchmark, not an individual diagnosis
or a causal analysis. Several predictors measure closely related health outcomes,
which can explain strong predictive association without establishing a policy effect.
The random county split does not test transfer to unseen states, future years, or
geographically independent populations. Geographic and temporal validation would
be useful extensions. Tree impurity importance can favor some feature types and
is affected by correlated predictors; it should not be read as causal importance.
