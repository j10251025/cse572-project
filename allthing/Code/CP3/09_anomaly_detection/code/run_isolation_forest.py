import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test
)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)
    df = pd.concat([train, test], ignore_index=True)

    feats = [c for c in df.columns if c != "pm25"]
    X = df[feats].astype(float).fillna(df[feats].median(numeric_only=True))

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    iso = IsolationForest(contamination=0.03, random_state=42)
    scores = iso.fit_predict(Xs)  # -1 anomaly, 1 normal
    df["anomaly"] = (scores == -1).astype(int)

    # Save top anomalies by PM2.5
    top = df[df["anomaly"] == 1].nlargest(10, "pm25") if "pm25" in df.columns else df[df["anomaly"] == 1].head(10)
    top.to_csv(out_dir / "anomalies_top10.csv", index=False)

    # Plot PM2.5 distribution with anomalies highlighted (if pm25 exists)
    if "pm25" in df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(df.loc[df["anomaly"] == 0, "pm25"], bins=30, alpha=0.6, label="Normal")
        ax.hist(df.loc[df["anomaly"] == 1, "pm25"], bins=30, alpha=0.6, label="Anomaly")
        ax.set_title("PM2.5 distribution - anomalies vs normal")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "pm25_anomaly_hist.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()


