import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test, split_xy, get_models, regression_metrics
)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)
    Xtr, ytr = split_xy(train)
    Xte, yte = split_xy(test)

    base_models = get_models()
    base_preds = {}

    # Fit all base models on train and predict test
    for name, est in base_models.items():
        est.fit(Xtr, ytr)
        base_preds[name] = est.predict(Xte)

    # Weighted average by simple inverse-MAE weights estimated via TS-CV
    tscv = TimeSeriesSplit(n_splits=5, gap=1)
    weights = {}
    for name, est in base_models.items():
        errs = []
        for tr_idx, va_idx in tscv.split(Xtr):
            est_ = type(est)(**est.get_params())
            est_.fit(Xtr.iloc[tr_idx], ytr.iloc[tr_idx])
            pred = est_.predict(Xtr.iloc[va_idx])
            errs.append(np.mean(np.abs(pred - ytr.iloc[va_idx])))
        mae = float(np.mean(errs))
        weights[name] = 1.0 / (mae + 1e-6)

    # Normalize weights
    ws_sum = sum(weights.values())
    for k in list(weights.keys()):
        weights[k] /= ws_sum

    # Ensemble prediction
    ens_pred = np.zeros_like(yte.values, dtype=float)
    for name, pred in base_preds.items():
        ens_pred += weights[name] * pred

    ens_mae, ens_rmse, ens_r2 = regression_metrics(yte, ens_pred)

    # Stacking with linear meta
    # Build out-of-fold predictions for meta training
    oof = np.zeros((len(ytr), len(base_models)))
    cols = list(base_models.keys())
    for j, (name, est) in enumerate(base_models.items()):
        preds = np.zeros(len(ytr))
        for tr_idx, va_idx in tscv.split(Xtr):
            est_ = type(est)(**est.get_params())
            est_.fit(Xtr.iloc[tr_idx], ytr.iloc[tr_idx])
            preds[va_idx] = est_.predict(Xtr.iloc[va_idx])
        oof[:, j] = preds
    meta = LinearRegression().fit(oof, ytr.values)

    # Meta test features
    base_test_mat = np.column_stack([base_preds[name] for name in cols])
    stack_pred = meta.predict(base_test_mat)
    stack_mae, stack_rmse, stack_r2 = regression_metrics(yte, stack_pred)

    # Save results
    res = pd.DataFrame(
        [
            {"Model": "Weighted Ensemble", "MAE_Test": ens_mae, "RMSE_Test": ens_rmse, "R2_Test": ens_r2},
            {"Model": "Stacking (Linear Meta)", "MAE_Test": stack_mae, "RMSE_Test": stack_rmse, "R2_Test": stack_r2},
        ]
    ).round(4)
    res.to_csv(out_dir / "ensemble_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(res["Model"], res["MAE_Test"])
    ax.set_title("Ensembles - Test MAE")
    ax.set_xticklabels(res["Model"], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "ensemble_mae.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


