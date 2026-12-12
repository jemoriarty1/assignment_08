"""
geo.py — distances, and which ZIP code a point is in.

`haversine_km` is provided. You write `add_zips` and `zip_centers` with GeoPandas
(Lesson 6-4).
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from .settings import LATLON_CRS, METERS_CRS


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line ("as the crow flies") distance in kilometers.  *(Provided.)*

    Works on single numbers or on whole pandas columns at once:

        haversine_km(43.0480, -76.1545, 43.0405, -76.1185)   ->  3.02
        visits["d_home"] = haversine_km(visits["home_lat"], visits["home_lon"],
                                        visits["shop_lat"], visits["shop_lon"])

    A missing coordinate (NaN) gives a missing distance (NaN).
    """
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float))
                              for x in (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    km = 6371.0 * 2 * np.arcsin(np.sqrt(a))
    return km.item() if np.ndim(km) == 0 else km


def points_in_zips(frame: pd.DataFrame, lat: str, lon: str,
                   zips: gpd.GeoDataFrame) -> pd.Series:
    """The ZIP code each row's (`lat`, `lon`) point falls in, as a Series aligned
    with `frame` (missing where the point is missing or outside every ZIP).

        points_in_zips(customers, "home_lat", "home_lon", zips)
        -> 0    13041
           1    13027
           ...
    """
    rows = frame.dropna(subset=[lat, lon])
    points = gpd.GeoDataFrame(
        rows[[lat, lon]],
        geometry=gpd.points_from_xy(rows[lon], rows[lat]),
        crs=LATLON_CRS,
    )
    # Match the polygons' CRS so the spatial join compares like with like.
    if zips.crs is not None and zips.crs != points.crs:
        points = points.to_crs(zips.crs)
    joined = gpd.sjoin(points, zips[["zip", "geometry"]],
                       how="left", predicate="within")
    # A point on a shared border can match two ZIPs, duplicating its row; keep one.
    joined = joined[~joined.index.duplicated(keep="first")]
    return joined["zip"].reindex(frame.index)


def add_zips(customers: pd.DataFrame, zips: gpd.GeoDataFrame) -> pd.DataFrame:
    """`customers` with two new columns, `home_zip` and `work_zip` — the ZIP code
    each member's Home and Work point falls in (missing when there is no point).

    A new DataFrame; `customers` itself is not changed.
    """
    out = customers.copy()
    out["home_zip"] = points_in_zips(out, "home_lat", "home_lon", zips)
    out["work_zip"] = points_in_zips(out, "work_lat", "work_lon", zips)
    return out


def zip_centers(zips: gpd.GeoDataFrame) -> pd.DataFrame:
    """The center of each ZIP code: a DataFrame with columns `zip`, `lat`, `lon`.

    A polygon's center is its *centroid*. Computing it in latitude/longitude gives
    a slightly wrong answer (degrees are not the same size everywhere), so:

    - `zips.to_crs(METERS_CRS).centroid` — the centers, measured in meters;
    - `.to_crs(LATLON_CRS)` — back to latitude/longitude;
    - build the DataFrame from `zips["zip"]`, the points' `.y` (lat) and `.x` (lon).
    """
    centers = zips.to_crs(METERS_CRS).centroid.to_crs(LATLON_CRS)
    return pd.DataFrame({
        "zip": zips["zip"].to_numpy(),
        "lat": centers.y.to_numpy(),
        "lon": centers.x.to_numpy(),
    })
