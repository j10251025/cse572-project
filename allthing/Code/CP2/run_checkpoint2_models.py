from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None  # type: ignore

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None  # type: ignore


BASE = Path(
    "/Users/zhongzhemin/Library/Mobile Documents/com~apple~CloudDocs/ASU/CSE572/project/test data"
)
CP2_DIR = BASE / "check point 2 需要用到的資料"
OUT_DIR = BASE / "analysis_outputs" / "cp2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_datasets(kind: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if kind == "original":
        train_path = CP2_DIR / "original_train_dataset.csv"
        test_path = CP2_DIR / "original_test_dataset.csv"
    elif kind == "engineered":
        train_path = CP2_DIR / "traindata_with_feature_engineering.csv"
        test_path = CP2_DIR / "testdata_with_feature_engineering.csv"
    else:
        raise ValueError("kind must be 'original' or 'engineered'")

    train = pd.read_csv(train_path, parse_dates=["date"])
    test = pd.read_csv(test_path, parse_dates=["date"])
    return train, test


def prepare_features(
    train: pd.DataFrame, test: pd.DataFrame, kind: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    target_col = "pm25"
    # Define feature columns as intersection (excluding target/date)
    exclude = {"date", target_col}
    feature_cols = [c for c in train.columns if c not in exclude]
    feature_cols = [c for c in feature_cols if c in test.columns]

    X_train = train[feature_cols].copy()
    y_train = train[target_col].copy()
    X_test = test[feature_cols].copy()
    y_test = test[target_col].copy()

    # Impute numeric missing values with train medians
    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    # Build baseline on common evaluation subset
    if "pm25_prev_day" in test.columns:
        baseline_pred_full = test["pm25_prev_day"].copy()
    else:
        # Construct persistence baseline by shifting pm25 within full test (not masked)
        baseline_pred_full = test[target_col].shift(1)

    eval_mask = baseline_pred_full.notna() & y_test.notna()
    return X_train, X_test, y_train, y_test, eval_mask, baseline_pred_full


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def main() -> None:
    results: List[Dict[str, object]] = []
    for kind in ("original", "engineered"):
        train, test = load_datasets(kind)
        X_train, X_test, y_train, y_test, eval_mask, baseline_pred_full = prepare_features(train, test, kind)

        # Baseline on eval subset only (fair comparison)
        baseline_pred = baseline_pred_full.loc[eval_mask].values
        base_metrics = eval_metrics(y_test.loc[eval_mask].values, baseline_pred)
        results.append({"Dataset": kind, "Model": "Baseline(prev-day)", **base_metrics})

        # Define models
        models: List[Tuple[str, object]] = []
        # linear family with scaling
        models.append((
            "LinearRegression",
            Pipeline([
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("reg", LinearRegression()),
            ]),
        ))
        models.append((
            "Ridge",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=1.0, random_state=42)),
            ]),
        ))
        models.append((
            "ElasticNet",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", ElasticNet(alpha=0.05, l1_ratio=0.5, random_state=42, max_iter=10000)),
            ]),
        ))
        models.append((
            "SVR",
            Pipeline([
                ("scaler", StandardScaler()),
                ("reg", SVR(C=3.0, epsilon=0.2, kernel="rbf")),
            ]),
        ))
        # tree family (no scaling)
        models.append((
            "RandomForest",
            RandomForestRegressor(n_estimators=400, max_depth=10, n_jobs=-1, random_state=42),
        ))
        models.append((
            "GradientBoosting",
            GradientBoostingRegressor(random_state=42),
        ))
        if XGBRegressor is not None:
            models.append((
                "XGBoost",
                XGBRegressor(
                    n_estimators=600,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    reg_alpha=0.0,
                    reg_lambda=1.0,
                    tree_method="hist",
                ),
            ))
        if LGBMRegressor is not None:
            models.append((
                "LightGBM",
                LGBMRegressor(
                    n_estimators=1000,
                    num_leaves=63,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                ),
            ))

        # Fit and evaluate on common eval subset
        X_tr = X_train.values
        y_tr = y_train.values
        X_te = X_test.loc[eval_mask].values
        y_te = y_test.loc[eval_mask].values

        for name, model in models:
            try:
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)
                m = eval_metrics(y_te, y_pred)
                results.append({"Dataset": kind, "Model": name, **m})
            except Exception as e:
                results.append({"Dataset": kind, "Model": name, "MAE": np.nan, "RMSE": np.nan, "R2": np.nan, "Error": str(e)})

    df_res = pd.DataFrame(results)
    # Save split and combined
    df_res.to_csv(OUT_DIR / "cp2_model_metrics_all.csv", index=False)
    for kind in df_res["Dataset"].unique():
        df_res[df_res["Dataset"] == kind].to_csv(OUT_DIR / f"cp2_model_metrics_{kind}.csv", index=False)

    # Print short summary
    print(df_res.sort_values(["Dataset", "MAE"]).groupby("Dataset").head(5))


if __name__ == "__main__":
    main()


