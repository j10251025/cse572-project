import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

ROOT = Path(__file__).resolve().parents[3]
COMMON = ROOT / "check point3" / "common"
if str(COMMON) not in sys.path:
    sys.path.append(str(COMMON))
from utils import (  # type: ignore
    get_default_dataset_paths, load_train_test, split_xy
)


def main():
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = get_default_dataset_paths(str(ROOT))
    train, test = load_train_test(paths)
    Xtr, ytr = split_xy(train)
    Xte, yte = split_xy(test)

    rf = RandomForestRegressor(n_estimators=600, random_state=42, n_jobs=1)
    rf.fit(Xtr, ytr)

    perm = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=42, n_jobs=1)
    imp_df = (
        pd.DataFrame({"feature": Xte.columns, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    imp_df.to_csv(out_dir / "permutation_importance.csv", index=False)

    # Plot top 20
    top = imp_df.head(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"][::-1], top["importance"][::-1])
    ax.set_title("Permutation Importance (Top 20)")
    fig.tight_layout()
    fig.savefig(out_dir / "permutation_importance_top20.png", dpi=200)
    plt.close(fig)

    # PDP/ICE for top 2
    top2 = top["feature"].head(2).tolist()
    if len(top2) >= 1:
        fig, ax = plt.subplots(figsize=(6, 4))
        PartialDependenceDisplay.from_estimator(rf, Xte, [top2[0]], kind="both", ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / f"pdp_ice_{top2[0]}.png", dpi=200)
        plt.close(fig)
    if len(top2) >= 2:
        fig, ax = plt.subplots(figsize=(6, 4))
        PartialDependenceDisplay.from_estimator(rf, Xte, [top2[1]], kind="both", ax=ax)
        fig.tight_layout()
        fig.savefig(out_dir / f"pdp_ice_{top2[1]}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()


