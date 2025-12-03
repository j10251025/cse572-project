import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test, split_xy, regression_metrics
)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)
    Xtr, ytr = split_xy(train)
    Xte, yte = split_xy(test)

    qs = [0.1, 0.5, 0.9]
    models = {}
    for q in qs:
        if q == 0.5:
            m = GradientBoostingRegressor(loss="squared_error", random_state=42)
        else:
            m = GradientBoostingRegressor(loss="quantile", alpha=q, random_state=42)
        m.fit(Xtr, ytr)
        models[q] = m

    pred_p10 = models[0.1].predict(Xte)
    pred_med = models[0.5].predict(Xte)
    pred_p90 = models[0.9].predict(Xte)

    mae, rmse, r2 = regression_metrics(yte, pred_med)

    # Coverage and width
    within = (yte.values >= pred_p10) & (yte.values <= pred_p90)
    coverage = float(np.mean(within))
    width = float(np.mean(pred_p90 - pred_p10))

    pd.DataFrame([{"MAE_Test": mae, "RMSE_Test": rmse, "R2_Test": r2, "Coverage_(P10,P90)": coverage, "Avg_Width": width}]).round(4)\
        .to_csv(out_dir / "intervals_summary.csv", index=False)

    # Plot: time series with intervals (first 120 points)
    n = min(120, len(yte))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(range(n), yte.values[:n], label="Actual", color="black", lw=1.0)
    ax.plot(range(n), pred_med[:n], label="Pred (median)", color="tab:blue", lw=1.0)
    ax.fill_between(range(n), pred_p10[:n], pred_p90[:n], color="tab:blue", alpha=0.2, label="P10-P90")
    ax.set_title(f"Prediction with P10-P90 intervals (coverage={coverage:.2f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "intervals_timeseries.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


