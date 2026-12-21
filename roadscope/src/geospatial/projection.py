import numpy as np
from pyproj import Transformer

TO_GRID = Transformer.from_crs("EPSG:4326", "EPSG:27700", always_xy=True)
TO_WGS = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)


def projected(df):
    x, y = TO_GRID.transform(df.longitude.to_numpy(), df.latitude.to_numpy())
    return np.column_stack([x, y])
