from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import xarray as xr

from fusion_project.loaders import nearest_grid_index
from fusion_project.wrf_utils import interp_to_agl, lat_lon, mass_agl_heights, terrain


def _first_or_all(ds: xr.Dataset, name: str) -> np.ndarray:
    if name not in ds:
        raise KeyError(f"Required WRF boundary-layer variable is not available: {name}")
    return np.asarray(ds[name].values, dtype=float)


def _surface(ds: xr.Dataset, name: str, default=None) -> np.ndarray:
    if name not in ds:
        if default is None:
            raise KeyError(f"Required WRF surface variable is not available: {name}")
        return np.asarray(default, dtype=float)
    data = ds[name]
    if "Time" not in data.dims:
        data = data.expand_dims(Time=ds.sizes.get("Time", 1))
    return np.asarray(data.values, dtype=float)


def _destagger_to_mass(values: np.ndarray, axis: int) -> np.ndarray:
    if values.shape[axis] <= 1:
        return values
    left = [slice(None)] * values.ndim
    right = [slice(None)] * values.ndim
    left[axis] = slice(0, -1)
    right[axis] = slice(1, None)
    return 0.5 * (values[tuple(left)] + values[tuple(right)])


def _wind_components(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    u = _first_or_all(ds, "U")
    v = _first_or_all(ds, "V")
    if u.shape[-1] == ds.sizes.get("west_east_stag", -1):
        u = _destagger_to_mass(u, -1)
    if v.shape[-2] == ds.sizes.get("south_north_stag", -1):
        v = _destagger_to_mass(v, -2)
    return u, v


def _vertical_velocity_mass(ds: xr.Dataset, target_shape: tuple[int, int, int, int]) -> np.ndarray:
    if "W" not in ds:
        return np.zeros(target_shape, dtype=float)
    w = _first_or_all(ds, "W")
    if w.shape[1] == target_shape[1] + 1:
        w = _destagger_to_mass(w, 1)
    return w[:, : target_shape[1], : target_shape[2], : target_shape[3]]


def generate_boundary_layer_grid(ds: xr.Dataset, target_levels_m: Iterable[float] = (0, 100, 300, 1000)) -> xr.Dataset:
    levels = [float(level) for level in target_levels_m]
    lat_arr, lon_arr = lat_lon(ds)
    terrain_arr = terrain(ds)
    u, v = _wind_components(ds)
    heights = mass_agl_heights(ds, terrain_2d=terrain_arr)
    wind_speed = np.sqrt(u**2 + v**2)
    wind_on_levels = interp_to_agl(wind_speed, heights, levels)
    w_mass = _vertical_velocity_mass(ds, wind_speed.shape)
    w_on_levels = interp_to_agl(w_mass, heights, levels)

    coords = {
        "Time": np.arange(wind_speed.shape[0]),
        "south_north": np.arange(lat_arr.shape[0]),
        "west_east": np.arange(lat_arr.shape[1]),
    }
    result = xr.Dataset(coords=coords)
    result["lat"] = (("south_north", "west_east"), lat_arr)
    result["lon"] = (("south_north", "west_east"), lon_arr)
    result["terrain_height"] = (("south_north", "west_east"), terrain_arr)

    for index, level in enumerate(levels):
        label = f"{int(level)}m"
        result[f"wind_speed_{label}"] = (("Time", "south_north", "west_east"), wind_on_levels[:, index])

    base = wind_on_levels[:, 0]
    for index, level in enumerate(levels[1:], start=1):
        label = f"0_{int(level)}m"
        result[f"wind_shear_{label}"] = (("Time", "south_north", "west_east"), (wind_on_levels[:, index] - base) / max(level, 1.0))
    upper_idx = max(1, len(levels) - 1)
    result["vertical_velocity_0_1000m_mean"] = (
        ("Time", "south_north", "west_east"),
        np.nanmean(w_on_levels[:, : upper_idx + 1], axis=1),
    )

    surface_map = {
        "PBLH": "pblh",
        "HFX": "sensible_heat_flux",
        "LH": "latent_heat_flux",
        "UST": "friction_velocity",
        "QFX": "moisture_flux",
    }
    for wrf_name, output_name in surface_map.items():
        result[output_name] = (("Time", "south_north", "west_east"), _surface(ds, wrf_name, default=np.full_like(base, np.nan)))
    return result


def generate_boundary_layer_station_features(
    ds: xr.Dataset,
    stations: Mapping[str, Mapping],
    target_levels_m: Iterable[float] = (0, 100, 300, 1000),
) -> pd.DataFrame:
    grid = generate_boundary_layer_grid(ds, target_levels_m=target_levels_m)
    lat = grid["lat"].values
    lon = grid["lon"].values
    feature_names = [name for name in grid.data_vars if name not in {"lat", "lon", "terrain_height"}]
    rows = []
    for site_id, info in stations.items():
        if info.get("lat") is None or info.get("lon") is None:
            continue
        south_north, west_east = nearest_grid_index(lat, lon, float(info["lat"]), float(info["lon"]))
        base = {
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
        for time_index in range(grid.sizes.get("Time", 1)):
            row = dict(base)
            row["time_index"] = time_index
            for name in feature_names:
                row[name] = float(grid[name].values[time_index, south_north, west_east])
            rows.append(row)
    return pd.DataFrame(rows)


def write_boundary_layer_products(
    ds: xr.Dataset,
    stations: Mapping[str, Mapping],
    output_dir: Path | str,
    target_levels_m: Iterable[float] = (0, 100, 300, 1000),
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grid = generate_boundary_layer_grid(ds, target_levels_m=target_levels_m)
    station_features = generate_boundary_layer_station_features(ds, stations, target_levels_m=target_levels_m)
    grid_path = output_dir / "boundary_layer_features_grid.nc"
    station_path = output_dir / "boundary_layer_features_station.csv"
    grid.to_netcdf(grid_path, engine="scipy")
    station_features.to_csv(station_path, index=False, encoding="utf-8-sig")
    return {"grid": grid_path, "station_features": station_path}
