"""K-Means clustering of assets into risk/reward tiers."""

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def cluster_assets(
    metrics: pd.DataFrame,
    n_clusters: int,
    random_state: int,
    labels: dict[int, str],
    features: tuple[str, ...] = ("CAGR", "Volatility"),
) -> pd.DataFrame:
    """Return a copy of `metrics` with `Cluster` and `Cluster_Label` columns.

    Features are standardized first because K-Means is distance-based.
    Cluster IDs (and therefore tier names) are arbitrary, not a ranking.
    """
    scaled = StandardScaler().fit_transform(metrics[list(features)])
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)

    result = metrics.copy()
    result["Cluster"] = kmeans.fit_predict(scaled)
    result["Cluster_Label"] = result["Cluster"].map(labels)
    return result
