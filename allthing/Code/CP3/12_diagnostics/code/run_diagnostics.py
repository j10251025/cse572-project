import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

    # Use a strong single model for diagnostics
    model = get_models()["Random Forest Regressor"]
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)

    mae, rmse, r2 = regression_metrics(yte, pred)
    pd.DataFrame([{"MAE_Test": mae, "RMSE_Test": rmse, "R2_Test": r2}]).round(4).to_csv(out_dir / "diag_metrics.csv", index=False)

    # Actual vs Predicted scatter
    fig, ax = plt.subplots(figsize=(5,5))
    ax.scatter(yte, pred, s=10, alpha=0.6)
    lims = [min(yte.min(), pred.min()), max(yte.max(), pred.max())]
    ax.plot(lims, lims, 'r--', lw=1)
    ax.set_xlabel("Actual PM2.5")
    ax.set_ylabel("Predicted PM2.5")
    ax.set_title("Actual vs Predicted")
    fig.tight_layout()
    fig.savefig(out_dir / "scatter_actual_vs_pred.png", dpi=200)
    plt.close(fig)

    # Time series lines (first 150)
    n = min(150, len(yte))
    fig, ax = plt.subplots(figsize=(12,4))
    ax.plot(range(n), yte.values[:n], label="Actual")
    ax.plot(range(n), pred[:n], label="Predicted")
    ax.set_title("Time Series - Actual vs Predicted")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "timeseries_actual_pred.png", dpi=200); plt.close(fig)

    # Residuals
    resid = yte.values - pred
    fig, ax = plt.subplots(figsize=(6,4))
    ax.hist(resid, bins=30, alpha=0.8)
    ax.set_title("Residual Histogram")
    fig.tight_layout(); fig.savefig(out_dir / "residual_hist.png", dpi=200); plt.close(fig)

    # QQ plot (manual with normal quantiles)
    sorted_resid = np.sort(resid)
    n = len(sorted_resid)
    probs = (np.arange(1, n + 1) - 0.5) / n

    # Approximate inverse CDF (Acklam's approximation)
    def norm_ppf(p):
        # coefficients
        a = [-3.969683028665376e+01, 2.209460984245205e+02,
             -2.759285104469687e+02, 1.383577518672690e+02,
             -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02,
             -1.556989798598866e+02, 6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
              4.374664141464968e+00,  2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01,
             2.445134137142996e+00, 3.754408661907416e+00]
        plow = 0.02425
        phigh = 1 - plow
        if p < plow:
            q = np.sqrt(-2*np.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if phigh < p:
            q = np.sqrt(-2*np.log(1-p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                    ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        q = p - 0.5
        r = q*q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

    norm_quantiles = np.array([norm_ppf(p) for p in probs])
    # Fit line
    a, b = np.polyfit(norm_quantiles, sorted_resid, 1)
    fig, ax = plt.subplots(figsize=(5,5))
    ax.scatter(norm_quantiles, sorted_resid, s=8, alpha=0.6)
    ax.plot(norm_quantiles, a * norm_quantiles + b, 'r--', lw=1)
    ax.set_title("Residual QQ Plot")
    ax.set_xlabel("Theoretical Quantiles (Normal)")
    ax.set_ylabel("Residuals")
    fig.tight_layout(); fig.savefig(out_dir / "residual_qq.png", dpi=200); plt.close(fig)

    # Residual vs Predicted
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(pred, resid, s=10, alpha=0.6)
    ax.axhline(0, color='r', lw=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Residual")
    ax.set_title("Residual vs Predicted")
    fig.tight_layout(); fig.savefig(out_dir / "residual_vs_pred.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()


