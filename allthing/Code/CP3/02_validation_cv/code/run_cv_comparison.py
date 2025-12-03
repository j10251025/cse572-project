import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

# Make common utils importable
ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))

from utils import (  # type: ignore
    get_default_dataset_paths,
    load_train_test,
    split_xy,
    get_models,
    regression_metrics,
    kfold_cv_scores,
    timeseries_cv_scores,
)


def main():
    root = Path(__file__).resolve().parents[3]
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(root))
    train, test = load_train_test(paths)

    Xtr, ytr = split_xy(train, target="pm25")
    Xte, yte = split_xy(test, target="pm25")

    models = get_models()

    # CV run
    rows = []
    for name, est in models.items():
        k_mae, k_rmse, k_r2 = kfold_cv_scores(est, Xtr, ytr, n_splits=5)
        t_mae, t_rmse, t_r2 = timeseries_cv_scores(est, Xtr, ytr, n_splits=5, gap=1)
        # Fit on full train and evaluate test
        est_full = est
        est_full.fit(Xtr, ytr)
        test_pred = est_full.predict(Xte)
        te_mae, te_rmse, te_r2 = regression_metrics(yte, test_pred)

        rows.append(
            {
                "Model": name,
                "KF_MAE": k_mae,
                "KF_RMSE": k_rmse,
                "KF_R2": k_r2,
                "TS_MAE": t_mae,
                "TS_RMSE": t_rmse,
                "TS_R2": t_r2,
                "Test_MAE": te_mae,
                "Test_RMSE": te_rmse,
                "Test_R2": te_r2,
            }
        )

    df = pd.DataFrame(rows)
    df.round(4).to_csv(out_dir / "cv_results.csv", index=False)

    # |CV-Test| closeness
    closeness = []
    for _, r in df.iterrows():
        closeness.append(
            {
                "Model": r["Model"],
                "|MAE_TS-Test|": abs(r["TS_MAE"] - r["Test_MAE"]),
                "|MAE_KF-Test|": abs(r["KF_MAE"] - r["Test_MAE"]),
                "|RMSE_TS-Test|": abs(r["TS_RMSE"] - r["Test_RMSE"]),
                "|RMSE_KF-Test|": abs(r["KF_RMSE"] - r["Test_RMSE"]),
                "|R2_TS-Test|": abs(r["TS_R2"] - r["Test_R2"]),
                "|R2_KF-Test|": abs(r["KF_R2"] - r["Test_R2"]),
            }
        )
    pd.DataFrame(closeness).round(4).to_csv(out_dir / "cv_test_closeness.csv", index=False)

    # Plots
    def barplot(metric_kf, metric_ts, title, fname):
        labels = df["Model"].tolist()
        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width / 2, df[metric_kf], width, label="KFold")
        ax.bar(x + width / 2, df[metric_ts], width, label="TimeSeriesSplit")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)

    barplot("KF_MAE", "TS_MAE", "CV MAE (lower is better)", "cv_mae.png")
    barplot("KF_RMSE", "TS_RMSE", "CV RMSE (lower is better)", "cv_rmse.png")
    # For R2, higher is better
    labels = df["Model"].tolist()
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width / 2, df["KF_R2"], width, label="KFold")
    ax.bar(x + width / 2, df["TS_R2"], width, label="TimeSeriesSplit")
    ax.set_title("CV R2 (higher is better)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "cv_r2.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


