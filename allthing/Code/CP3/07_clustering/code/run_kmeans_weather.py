import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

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

    # Choose a small set of meteorological features (present in optimized dataset)
    features = [
        "temp_mean", "abs_hum_max_gm3", "pressure_mean_hpa", "wind_mean_kmh", "cloud_mean", "stagnation_mean"
    ]
    feats = [f for f in features if f in df.columns]
    X = df[feats].astype(float).fillna(df[feats].median(numeric_only=True))

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = kmeans.fit_predict(Xs)
    df["cluster"] = labels

    # Cluster centers (inverse transform)
    centers = scaler.inverse_transform(kmeans.cluster_centers_)
    centers_df = pd.DataFrame(centers, columns=feats)
    centers_df.to_csv(out_dir / "kmeans_centers.csv", index=False)

    # Radar chart
    categories = feats
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 6))
    ax = plt.subplot(111, polar=True)
    for i in range(centers_df.shape[0]):
        values = centers_df.iloc[i].tolist()
        values += values[:1]
        ax.plot(angles, values, label=f"Cluster {i}")
        ax.fill(angles, values, alpha=0.1)
    ax.set_thetagrids(np.degrees(angles[:-1]), categories)
    ax.set_title("Weather Scenario Centers (KMeans)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.1, 1.1))
    fig.tight_layout()
    fig.savefig(out_dir / "kmeans_radar.png", dpi=200)
    plt.close(fig)

    # PM2.5 by cluster
    if "pm25" in df.columns:
        box = df[["pm25", "cluster"]].copy()
        fig, ax = plt.subplots(figsize=(6, 4))
        box.boxplot(column="pm25", by="cluster", ax=ax)
        ax.set_title("PM2.5 by Cluster")
        ax.figure.suptitle("")
        fig.tight_layout()
        fig.savefig(out_dir / "pm25_by_cluster.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()


