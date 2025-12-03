import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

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

    sizes = np.linspace(0.2, 1.0, 9)
    rows = []
    for s in sizes:
        n = int(len(Xtr) * s)
        rf = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=1)
        rf.fit(Xtr.iloc[:n], ytr.iloc[:n])
        pred = rf.predict(Xte)
        mae, rmse, r2 = regression_metrics(yte, pred)
        rows.append({"train_fraction": s, "n_samples": n, "MAE_Test": mae, "RMSE_Test": rmse, "R2_Test": r2})

    df = pd.DataFrame(rows).round(4)
    df.to_csv(out_dir / "learning_curve.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["train_fraction"], df["MAE_Test"], marker="o")
    ax.set_title("Learning Curve (RandomForest) - Test MAE")
    ax.set_xlabel("Train fraction")
    ax.set_ylabel("MAE")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curve_mae.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()


