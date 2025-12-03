import sys
from pathlib import Path
import numpy as np
import pandas as pd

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

    # Discretize selected features into high/low flags
    feats = ["temp_mean", "wind_mean_kmh", "pressure_mean_hpa", "cloud_mean", "abs_hum_max_gm3"]
    feats = [f for f in feats if f in df.columns]
    bins = {}
    for f in feats:
        q = df[f].quantile([0.33, 0.66]).values
        bins[f] = q
        df[f+"_bin"] = pd.cut(df[f], bins=[-np.inf, q[0], q[1], np.inf], labels=["low","mid","high"])

    # Target: high PM2.5 (top 33%)
    pm_th = df["pm25"].quantile(0.66) if "pm25" in df.columns else None
    df["target_high_pm25"] = (df["pm25"] >= pm_th).astype(int) if pm_th is not None else 0

    # Mine pair rules A & B => target_high
    records = []
    N = len(df)
    for a in feats:
        for b in feats:
            if b <= a:
                continue
            for va in ["low","mid","high"]:
                for vb in ["low","mid","high"]:
                    cond = (df[a+"_bin"]==va) & (df[b+"_bin"]==vb)
                    supp = cond.mean()
                    if supp < 0.05:
                        continue
                    conf = (df.loc[cond, "target_high_pm25"].mean()) if "target_high_pm25" in df else np.nan
                    lift = conf / df["target_high_pm25"].mean() if "target_high_pm25" in df else np.nan
                    records.append({"rule": f"{a}:{va} & {b}:{vb} -> high_pm25", "support": supp, "confidence": conf, "lift": lift})

    res = pd.DataFrame(records).sort_values(["lift","confidence"], ascending=False).head(5)
    res.round(4).to_csv(out_dir / "top_rules.csv", index=False)


if __name__ == "__main__":
    main()


