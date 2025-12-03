import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test
)


def psi(expected, actual, buckets=10):
    # Population Stability Index
    quantiles = np.linspace(0, 1, buckets + 1)
    cuts = np.quantile(expected, quantiles)
    e_counts, _ = np.histogram(expected, bins=cuts)
    a_counts, _ = np.histogram(actual, bins=cuts)
    e_perc = (e_counts + 1e-6) / (len(expected) + 1e-6)
    a_perc = (a_counts + 1e-6) / (len(actual) + 1e-6)
    return float(np.sum((a_perc - e_perc) * np.log(a_perc / e_perc)))


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)

    features = ["temp_mean", "wind_mean_kmh", "pressure_mean_hpa", "cloud_mean", "abs_hum_max_gm3", "pm25"]
    feats = [f for f in features if f in train.columns and f in test.columns]

    rows = []
    for f in feats:
        s = psi(train[f].dropna().values, test[f].dropna().values, buckets=10)
        rows.append({"feature": f, "psi": s})

    df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    df.to_csv(out_dir / "psi_summary.csv", index=False)

    # Plot Train vs Test hist for top 3 PSI features
    top3 = df.head(3)["feature"].tolist()
    for f in top3:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(train[f].dropna(), bins=30, alpha=0.6, label="Train")
        ax.hist(test[f].dropna(), bins=30, alpha=0.6, label="Test")
        ax.set_title(f"Distribution Drift: {f}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"dist_{f}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()


