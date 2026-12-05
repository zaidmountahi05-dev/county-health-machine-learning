"""Compare six regressors on county-level population health indicators."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

feature_map = {
    "Premature death_Years of Potential Life Lost Rate": "YPLL_Rate",
    "Poor physical health days_Physically Unhealthy Days": "Physically_Unhealthy_Days",
    "Poor mental health days_Mentally Unhealthy Days": "Mentally_Unhealthy_Days",
    "Low birthweight_% LBW": "Low_Birthweight_Pct",
    "Adult smoking_% Smokers": "Adult_Smoking_Pct",
    "Adult obesity_% Obese": "Adult_Obesity_Pct",
    "Food environment index_Food Environment Index": "Food_Environment_Index",
    "Physical inactivity_% Physically Inactive": "Physical_Inactivity_Pct",
    "Access to exercise opportunities_% With Access": "Exercise_Access_Pct",
    "Excessive drinking_% Excessive Drinking": "Excessive_Drinking_Pct",
    "Teen births_Teen Birth Rate": "Teen_Birth_Rate",
    "Uninsured_% Uninsured": "Uninsured_Pct",
    "Primary care physicians_PCP Rate": "PCP_Rate",
    "Mental health providers_MHP Rate": "MHP_Rate",
    "Preventable hospital stays_Preventable Hosp. Rate": "Preventable_Hosp_Rate",
    "High school graduation_Graduation Rate": "Graduation_Rate",
    "Some college_% Some College": "Some_College_Pct",
    "Unemployment_% Unemployed": "Unemployment_Pct",
    "Children in poverty_% Children in Poverty": "Children_Poverty_Pct",
    "Income inequality_Income Ratio": "Income_Ratio",
    "Children in single-parent households_% Single-Parent Households": "Single_Parent_Pct",
    "Social associations_Association Rate": "Association_Rate",
    "Violent crime_Violent Crime Rate": "Violent_Crime_Rate",
    "Injury deaths_Injury Death Rate": "Injury_Death_Rate",
    "Air pollution - particulate matter_Average Daily PM2.5": "PM25",
    "Severe housing problems_% Severe Housing Problems": "Severe_Housing_Pct",
    "Driving alone to work_% Drive Alone": "Drive_Alone_Pct",
    "Long commute - driving alone_% Long Commute - Drives Alone": "Long_Commute_Pct",
}
target_col = "Poor or fair health_% Fair/Poor"


def flatten_columns(df):
    out = []
    for top, bottom in df.columns:
        top = str(top).strip()
        bottom = str(bottom).strip()
        out.append(bottom if top.startswith("Unnamed") else f"{top}_{bottom}")
    df.columns = out
    return df


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def build_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1, random_state=RANDOM_STATE),
        "Elastic Net": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, random_state=RANDOM_STATE),
    }
    scaled = {"Ridge Regression", "Lasso Regression", "Elastic Net"}
    return {
        name: Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler() if name in scaled else "passthrough"),
            ("model", estimator),
        ])
        for name, estimator in models.items()
    }


def run_analysis(data_path, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    print("LOADING DATA", flush=True)
    df = pd.read_excel(data_path, sheet_name="Ranked Measure Data", header=[0, 1], engine="xlrd")
    df = flatten_columns(df)

    needed = ["FIPS", "State", "County", target_col] + list(feature_map.keys())
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing columns:\n" + "\n".join(missing))

    model_df = df[needed].copy().rename(columns={target_col: "Target", **feature_map})
    model_df = model_df.dropna(subset=["Target"])
    feature_names = list(feature_map.values())
    X = model_df[feature_names]
    y = model_df["Target"]

    print(f"Rows: {len(model_df):,}")
    print(f"Features: {len(feature_names)}")
    print(y.describe().round(3).to_string(), flush=True)

    # Split raw rows first. Every CV fold learns its own preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = build_models()

    results = []
    predictions = {}
    print("\nMODEL RESULTS")
    print(f"{'Model':<20} {'CV RMSE':>10} {'CV Std':>10} {'Test RMSE':>11} {'MAE':>9} {'R2':>9}")
    print("-" * 74, flush=True)

    for name, model in models.items():
        cv = cross_val_score(
            model, X_train, y_train, cv=5,
            scoring="neg_mean_squared_error", error_score="raise"
        )
        cv_rmse = np.sqrt(-cv)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        row = {
            "Model": name,
            "CV_RMSE": cv_rmse.mean(),
            "CV_Std": cv_rmse.std(),
            "Test_RMSE": rmse(y_test, y_pred),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred),
        }
        results.append(row)
        predictions[name] = y_pred
        print(f"{name:<20} {row['CV_RMSE']:>10.4f} {row['CV_Std']:>10.4f} {row['Test_RMSE']:>11.4f} {row['MAE']:>9.4f} {row['R2']:>9.4f}", flush=True)

    results_df = pd.DataFrame(results).sort_values("CV_RMSE")
    results_df.to_csv(output_dir / "model_results.csv", index=False)
    best_name = results_df.iloc[0]["Model"]
    print("\nSelected by training cross-validation:")
    print(results_df.iloc[0].to_string(), flush=True)

    print("\nSAVING PLOTS", flush=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.ravel()
    lo = min(float(y_test.min()), min(float(np.min(p)) for p in predictions.values())) - 1
    hi = max(float(y_test.max()), max(float(np.max(p)) for p in predictions.values())) + 1
    for ax, (name, pred) in zip(axes, predictions.items()):
        row = next(r for r in results if r["Model"] == name)
        ax.scatter(y_test, pred, alpha=0.35, s=18, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "r--", linewidth=1.5)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Actual % Fair/Poor Health")
        ax.set_ylabel("Predicted % Fair/Poor Health")
        ax.set_title(f"{name}\nRMSE={row['Test_RMSE']:.3f}, R2={row['R2']:.3f}")
        ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()

    best_model = models[best_name]
    importance_model = models["Gradient Boosting"].named_steps["model"]
    importance_df = pd.DataFrame({"Feature": feature_names, "Importance": importance_model.feature_importances_}).sort_values("Importance", ascending=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    plot_df = importance_df.sort_values("Importance")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(plot_df["Feature"], plot_df["Importance"])
    ax.set_xlabel("Feature Importance")
    ax.set_title("Gradient Boosting - Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close()

    best_pred = predictions[best_name]
    residuals = y_test.to_numpy() - best_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(best_pred, residuals, alpha=0.45, s=18, edgecolors="none")
    axes[0].axhline(0, linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted % Fair/Poor Health")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title(f"{best_name} - Residuals vs Predictions")
    axes[0].grid(True, alpha=0.25)
    axes[1].hist(residuals, bins=30, edgecolor="black", alpha=0.75)
    axes[1].axvline(0, linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residuals")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Residuals")
    axes[1].grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "residual_analysis.png", dpi=160, bbox_inches="tight")
    plt.close()

    train_sizes, train_scores, val_scores = learning_curve(
        best_model, X_train, y_train, cv=3, train_sizes=np.linspace(0.2, 1.0, 8),
        scoring="neg_mean_squared_error", error_score="raise"
    )
    train_rmse = np.sqrt(-train_scores).mean(axis=1)
    val_rmse = np.sqrt(-val_scores).mean(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_rmse, "o-", label="Training RMSE")
    ax.plot(train_sizes, val_rmse, "o-", label="Validation RMSE")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("RMSE (percentage points)")
    ax.set_title(f"Learning Curve - {best_name}")
    ax.legend()
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png", dpi=160, bbox_inches="tight")
    plt.close()

    print("\nTop 10 feature importances:")
    print(importance_df.head(10).to_string(index=False))
    print(f"\nResiduals: mean={residuals.mean():.4f}, std={residuals.std():.4f}")
    print(f"Outputs saved to: {output_dir}")

    metadata = {
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "sheet": "Ranked Measure Data",
        "rows": len(model_df), "features": len(feature_names),
        "training_rows": len(X_train), "test_rows": len(X_test),
        "random_state": RANDOM_STATE, "test_size": 0.2,
        "selection": "lowest mean 5-fold training CV RMSE",
        "cv_folds": 5, "cv_shuffle": False,
        "learning_curve": "3-fold CV on training partition only",
        "selected_model": best_name,
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=BASE_DIR / "data/2018 County Health Rankings Data.xls",
                        help="Path to the original 2018 National Data .xls workbook")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "results")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error("Data workbook not found. See data/README.md for download instructions.")
    run_analysis(args.data, args.output_dir)


if __name__ == "__main__":
    main()
