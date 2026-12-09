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
    # Fit on alphabetically sorted rows: K-Means numbers its clusters by row order,
    # so this keeps tier names stable no matter how the tickers were listed.
    ordered = metrics.sort_index()
    scaled = StandardScaler().fit_transform(ordered[list(features)])
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    clusters = pd.Series(kmeans.fit_predict(scaled), index=ordered.index)

    result = metrics.copy()
    result["Cluster"] = clusters.reindex(result.index)
    result["Cluster_Label"] = result["Cluster"].map(labels)
    return result
