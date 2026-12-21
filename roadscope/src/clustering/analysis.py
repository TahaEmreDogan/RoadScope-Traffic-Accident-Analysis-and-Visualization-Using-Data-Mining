import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

from src.geospatial.projection import TO_WGS, projected


def spatial_sample(df, limit):
    return df.sample(min(len(df), limit), random_state=42).copy().reset_index(drop=True)


def kmeans_analysis(df, k, max_points=10000):
    sample = spatial_sample(df, max_points)
    if len(sample) <= k:
        raise ValueError("Küme sayısından fazla kayıt gerekli.")
    xy = projected(sample)
    if len(np.unique(xy, axis=0)) < k:
        raise ValueError("Yeterli farklı koordinat yok.")
    with threadpool_limits(limits=2):
        model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(xy)
        elbow = []
        for n in range(1, min(8, len(np.unique(xy, axis=0))) + 1):
            m = KMeans(n_clusters=n, n_init=5, random_state=42).fit(xy)
            elbow.append({"k": n, "inertia": float(m.inertia_)})
        score = silhouette_score(xy, model.labels_, sample_size=min(1500, len(xy)), random_state=42)
    sample["cluster"] = model.labels_.astype(str)
    lon, lat = TO_WGS.transform(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1])
    centers = [{"cluster": str(i), "longitude": float(x), "latitude": float(y)}
               for i, (x, y) in enumerate(zip(lon, lat))]
    return sample, centers, elbow, float(score)


def single_linkage(df, k, max_points=800):
    sample = spatial_sample(df, max_points)
    if len(sample) <= k:
        raise ValueError("Küme sayısından fazla kayıt gerekli.")
    z = linkage(projected(sample), method="single", metric="euclidean")
    sample["cluster"] = (fcluster(z, t=k, criterion="maxclust") - 1).astype(str)
    return sample, z
