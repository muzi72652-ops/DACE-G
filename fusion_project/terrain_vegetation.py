from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import xarray as xr

from fusion_project.loaders import nearest_grid_index


def _first_2d(ds: xr.Dataset, name: str, default=None) -> np.ndarray:
    if name not in ds:
        if default is None:
            raise KeyError(f"Required WRF land-surface variable is not available: {name}")
        return np.asarray(default, dtype=float)
    data = ds[name]
    if "Time" in data.dims:
        data = data.isel(Time=0)
    return np.asarray(data.values, dtype=float)


def _lat_lon_spacing_km(lat: np.ndarray, lon: np.ndarray) -> tuple[float, float]:
    lat_values = np.asarray(lat, dtype=float)
    lon_values = np.asarray(lon, dtype=float)
    dy = np.nanmedian(np.abs(np.diff(lat_values, axis=0))) * 111.0 if lat_values.shape[0] > 1 else 1.0
    dx = (
        np.nanmedian(np.abs(np.diff(lon_values, axis=1)))
        * 111.0
        * np.cos(np.deg2rad(float(np.nanmean(lat_values))))
        if lon_values.shape[1] > 1
        else 1.0
    )
    return max(float(dy), 0.001), max(float(dx), 0.001)


def _terrain_relief(values: np.ndarray) -> np.ndarray:
    from scipy.ndimage import maximum_filter, minimum_filter

    return maximum_filter(values, size=3, mode="nearest") - minimum_filter(values, size=3, mode="nearest")


def generate_terrain_vegetation_grid(ds: xr.Dataset) -> xr.Dataset:
    lat = _first_2d(ds, "XLAT")
    lon = _first_2d(ds, "XLONG")
    hgt = _first_2d(ds, "HGT")
    vegetation = _first_2d(ds, "VEGFRA", default=np.full_like(hgt, np.nan))
    land_use = _first_2d(ds, "LU_INDEX", default=np.full_like(hgt, np.nan))

    dy_km, dx_km = _lat_lon_spacing_km(lat, lon)
    grad_y, grad_x = np.gradient(hgt, dy_km * 1000.0, dx_km * 1000.0)
    slope = np.rad2deg(np.arctan(np.sqrt(grad_x**2 + grad_y**2)))
    aspect = (np.rad2deg(np.arctan2(-grad_x, grad_y)) + 360.0) % 360.0
    relief = _terrain_relief(hgt)
    local_anomaly = hgt - pd.DataFrame(hgt).rolling(3, center=True, min_periods=1).mean().T.rolling(3, center=True, min_periods=1).mean().T.to_numpy()

    coords = {
        "south_north": np.arange(hgt.shape[0]),
        "west_east": np.arange(hgt.shape[1]),
    }
    return xr.Dataset(
        {
            "lat": (("south_north", "west_east"), lat),
            "lon": (("south_north", "west_east"), lon),
            "terrain_height": (("south_north", "west_east"), hgt),
            "slope_degree": (("south_north", "west_east"), slope),
            "aspect_degree": (("south_north", "west_east"), aspect),
            "terrain_relief_m": (("south_north", "west_east"), relief),
            "local_elevation_anomaly_m": (("south_north", "west_east"), local_anomaly),
            "vegetation_fraction": (("south_north", "west_east"), vegetation),
            "land_use_index": (("south_north", "west_east"), land_use),
        },
        coords=coords,
        attrs={"description": "Terrain and vegetation features derived from WRF static and land-surface fields."},
    )


def generate_terrain_vegetation_station_features(ds: xr.Dataset, stations: Mapping[str, Mapping]) -> pd.DataFrame:
    grid = generate_terrain_vegetation_grid(ds)
    lat = grid["lat"].values
    lon = grid["lon"].values
    rows = []
    feature_names = [
        "terrain_height",
        "slope_degree",
        "aspect_degree",
        "terrain_relief_m",
        "local_elevation_anomaly_m",
        "vegetation_fraction",
        "land_use_index",
    ]
    for site_id, info in stations.items():
        if info.get("lat") is None or info.get("lon") is None:
            continue
        south_north, west_east = nearest_grid_index(lat, lon, float(info["lat"]), float(info["lon"]))
        row = {
            "site_id": str(site_id),
            "site_name": info.get("name_zh") or info.get("name") or "",
            "role": info.get("role", ""),
            "station_lat": info.get("lat"),
            "station_lon": info.get("lon"),
            "station_elev": info.get("elev", np.nan),
            "grid_lat": float(lat[south_north, west_east]),
            "grid_lon": float(lon[south_north, west_east]),
            "south_north": south_north,
            "west_east": west_east,
        }
        row["grid_match_distance_km"] = float(
            np.sqrt(
                ((float(info["lat"]) - row["grid_lat"]) * 111.0) ** 2
                + ((float(info["lon"]) - row["grid_lon"]) * 111.0 * np.cos(np.deg2rad(row["grid_lat"]))) ** 2
            )
        )
        for name in feature_names:
            row[name] = float(grid[name].values[south_north, west_east])
        row["station_minus_grid_elev_m"] = float(row["station_elev"]) - row["terrain_height"] if pd.notna(row["station_elev"]) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def write_terrain_vegetation_products(ds: xr.Dataset, stations: Mapping[str, Mapping], output_dir: Path | str) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = generate_terrain_vegetation_grid(ds)
    station_features = generate_terrain_vegetation_station_features(ds, stations)

    grid_path = output_dir / "terrain_vegetation_grid.nc"
    station_path = output_dir / "terrain_vegetation_station_features.csv"
    grid.to_netcdf(grid_path, engine="scipy")
    station_features.to_csv(station_path, index=False, encoding="utf-8-sig")
    return {"grid": grid_path, "station_features": station_path}
