import os
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

try:
    from xgboost import XGBRegressor  # type: ignore
except Exception:  # pragma: no cover
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor  # type: ignore
except Exception:  # pragma: no cover
    LGBMRegressor = None


@dataclass
class DatasetPaths:
    train_csv: str
    test_csv: str


def get_default_dataset_paths(root: str) -> DatasetPaths:
    cp3 = os.path.join(root, "check point3", "aqi_dataset")
    return DatasetPaths(
        train_csv=os.path.join(cp3, "train_dataset_optimized.csv"),
        test_csv=os.path.join(cp3, "test_dataset_optimized.csv"),
    )


def load_train_test(paths: DatasetPaths) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(paths.train_csv)
    test = pd.read_csv(paths.test_csv)
    return train, test


def split_xy(df: pd.DataFrame, target: str = "pm25") -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target])
    y = df[target]
    return X, y


def get_models(random_state: int = 42) -> Dict[str, object]:
    models: Dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=random_state),
        "ElasticNet Regression": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=random_state, max_iter=10000),
        "Support Vector Regression (RBF)": SVR(kernel="rbf", C=10.0, gamma="scale"),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=300, max_depth=None, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting Regressor (sklearn)": GradientBoostingRegressor(random_state=random_state),
    }
    if XGBRegressor is not None:
        models["XGBoost Regressor"] = XGBRegressor(
            random_state=random_state,
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
        )
    if LGBMRegressor is not None:
        models["LightGBM Regressor"] = LGBMRegressor(
            random_state=random_state,
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            objective="regression",
        )
    return models


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    mae = mean_absolute_error(y_true, y_pred)
    # Manual RMSE to avoid version differences
    rmse = float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def kfold_cv_scores(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> Tuple[float, float, float]:
    kf = KFold(n_splits=n_splits, shuffle=False)
    maes: List[float] = []
    rmses: List[float] = []
    r2s: List[float] = []
    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model_ = clone_estimator(model)
        model_.fit(X_tr, y_tr)
        pred = model_.predict(X_val)
        m = regression_metrics(y_val, pred)
        maes.append(m[0]); rmses.append(m[1]); r2s.append(m[2])
    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s))


def timeseries_cv_scores(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, gap: int = 1) -> Tuple[float, float, float]:
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=gap)
    maes: List[float] = []
    rmses: List[float] = []
    r2s: List[float] = []
    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        model_ = clone_estimator(model)
        model_.fit(X_tr, y_tr)
        pred = model_.predict(X_val)
        m = regression_metrics(y_val, pred)
        maes.append(m[0]); rmses.append(m[1]); r2s.append(m[2])
    return float(np.mean(maes)), float(np.mean(rmses)), float(np.mean(r2s))


def clone_estimator(model):
    # Simple clone without sklearn.clone to avoid deep copy issues for some libs
    import copy
    return copy.deepcopy(model)


