import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    root = Path(__file__).resolve().parents[3] / "check point 2 需要用到的資料"
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    p_all = root / "compare different model with engineer feature data and original data" / "cp2_nb_all.csv"
    p_eng = root / "compare different model with engineer feature data and original data" / "cp2_nb_engineered.csv"
    p_org = root / "compare different model with engineer feature data and original data" / "cp2_nb_original.csv"

    df_all = pd.read_csv(p_all)
    df_eng = pd.read_csv(p_eng)
    df_org = pd.read_csv(p_org)

    # Join engineered and original on Model
    e = df_eng.copy()
    o = df_org.copy()
    e["Model"] = e["Model"].astype(str)
    o["Model"] = o["Model"].astype(str)

    joined = e.merge(o, on="Model", suffixes=("_eng", "_org"))
    joined["Delta_MAE_Eng-Org"] = joined["MAE_eng"] - joined["MAE_org"]
    joined["Delta_RMSE_Eng-Org"] = joined["RMSE_eng"] - joined["RMSE_org"]
    joined["Delta_R2_Eng-Org"] = joined["R2_eng"] - joined["R2_org"]

    joined.round(4).to_csv(out_dir / "ablation_table.csv", index=False)

    # Plots per metric
    labels = joined["Model"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    def bar2(a, b, a_name, b_name, title, fname):
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(x - width / 2, joined[a], width, label=a_name)
        ax.bar(x + width / 2, joined[b], width, label=b_name)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=200)
        plt.close(fig)

    bar2("MAE_org", "MAE_eng", "Original", "Engineered", "Test MAE", "ablation_mae.png")
    bar2("RMSE_org", "RMSE_eng", "Original", "Engineered", "Test RMSE", "ablation_rmse.png")
    # R2 higher is better
    bar2("R2_org", "R2_eng", "Original", "Engineered", "Test R2", "ablation_r2.png")


if __name__ == "__main__":
    main()


