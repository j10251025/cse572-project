import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import make_scorer, mean_absolute_error

# utils import
ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test, split_xy, regression_metrics
)

try:
    from xgboost import XGBRegressor  # type: ignore
except Exception:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor  # type: ignore
except Exception:
    LGBMRegressor = None


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)
    Xtr, ytr = split_xy(train, target="pm25")
    Xte, yte = split_xy(test, target="pm25")

    tscv = TimeSeriesSplit(n_splits=5, gap=1)
    scorer = make_scorer(mean_absolute_error, greater_is_better=False)

    results = []

    # ElasticNet
    en = ElasticNet(max_iter=10000, random_state=42)
    en_grid = {"alpha": np.logspace(-3, 1, 20), "l1_ratio": np.linspace(0.1, 0.9, 9)}
    en_cv = RandomizedSearchCV(en, en_grid, n_iter=25, cv=tscv, scoring=scorer, random_state=42, n_jobs=1)
    en_cv.fit(Xtr, ytr)
    en_best = en_cv.best_estimator_
    en_pred = en_best.predict(Xte)
    en_mae, en_rmse, en_r2 = regression_metrics(yte, en_pred)
    results.append({"Model": "ElasticNet Regression (Tuned)", "BestParams": str(en_cv.best_params_), "MAE_Test": en_mae, "RMSE_Test": en_rmse, "R2_Test": en_r2})

    # RandomForest
    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    rf_grid = {
        "n_estimators": [200, 400, 600],
        "max_depth": [None, 8, 12, 16],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }
    rf_cv = RandomizedSearchCV(rf, rf_grid, n_iter=20, cv=tscv, scoring=scorer, random_state=42, n_jobs=1)
    rf_cv.fit(Xtr, ytr)
    rf_best = rf_cv.best_estimator_
    rf_pred = rf_best.predict(Xte)
    rf_mae, rf_rmse, rf_r2 = regression_metrics(yte, rf_pred)
    results.append({"Model": "Random Forest Regressor (Tuned)", "BestParams": str(rf_cv.best_params_), "MAE_Test": rf_mae, "RMSE_Test": rf_rmse, "R2_Test": rf_r2})

    # GradientBoosting (as lightweight boosting baseline)
    gb = GradientBoostingRegressor(random_state=42)
    gb_grid = {
        "n_estimators": [150, 300, 500],
        "learning_rate": [0.03, 0.05, 0.08],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 1.0],
    }
    gb_cv = RandomizedSearchCV(gb, gb_grid, n_iter=20, cv=tscv, scoring=scorer, random_state=42, n_jobs=1)
    gb_cv.fit(Xtr, ytr)
    gb_best = gb_cv.best_estimator_
    gb_pred = gb_best.predict(Xte)
    gb_mae, gb_rmse, gb_r2 = regression_metrics(yte, gb_pred)
    results.append({"Model": "Gradient Boosting Regressor (Tuned)", "BestParams": str(gb_cv.best_params_), "MAE_Test": gb_mae, "RMSE_Test": gb_rmse, "R2_Test": gb_r2})

    # XGBoost (if available)
    if XGBRegressor is not None:
        xgb = XGBRegressor(random_state=42, tree_method="hist")
        xgb_grid = {
            "n_estimators": [300, 500, 700],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [4, 6, 8],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
        xgb_cv = RandomizedSearchCV(xgb, xgb_grid, n_iter=20, cv=tscv, scoring=scorer, random_state=42, n_jobs=1)
        xgb_cv.fit(Xtr, ytr)
        xgb_best = xgb_cv.best_estimator_
        xgb_pred = xgb_best.predict(Xte)
        xgb_mae, xgb_rmse, xgb_r2 = regression_metrics(yte, xgb_pred)
        results.append({"Model": "XGBoost Regressor (Tuned)", "BestParams": str(xgb_cv.best_params_), "MAE_Test": xgb_mae, "RMSE_Test": xgb_rmse, "R2_Test": xgb_r2})

    # LightGBM (if available)
    if LGBMRegressor is not None:
        lgbm = LGBMRegressor(random_state=42, objective="regression")
        lgbm_grid = {
            "n_estimators": [400, 700, 1000],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [31, 63, 127],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.9, 1.0],
            "reg_lambda": [0.5, 1.0, 2.0],
        }
        lgbm_cv = RandomizedSearchCV(lgbm, lgbm_grid, n_iter=20, cv=tscv, scoring= -scorer, random_state=42, n_jobs=1)
        # Note: if scorer sign mismatch occurs, fallback to MAE minimization via custom cv loop (omitted for brevity)
        lgbm_cv.fit(Xtr, ytr)
        lgbm_best = lgbm_cv.best_estimator_
        lgbm_pred = lgbm_best.predict(Xte)
        lgbm_mae, lgbm_rmse, lgbm_r2 = regression_metrics(yte, lgbm_pred)
        results.append({"Model": "LightGBM Regressor (Tuned)", "BestParams": str(lgbm_cv.best_params_), "MAE_Test": lgbm_mae, "RMSE_Test": lgbm_rmse, "R2_Test": lgbm_r2})

    res_df = pd.DataFrame(results).round(4)
    res_df.to_csv(out_dir / "tuned_results.csv", index=False)

    # Bar plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(res_df["Model"], res_df["MAE_Test"])
    ax.set_title("Tuned Models - Test MAE (lower is better)")
    ax.set_xticklabels(res_df["Model"], rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "tuned_mae.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


