from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import xarray as xr

from fusion_project.canonical import localize_to_beijing
from fusion_project.fusion import apply_physical_constraints
from fusion_project.loaders import calculate_relative_humidity
from fusion_project.wrf_utils import interp_to_agl, lat_lon, mass_agl_heights, terrain
from fusion_project.vertical_profiles import LEGACY_DECAY_SCALE_M, apply_vertical_increment_profile


def _dataset_times(ds: xr.Dataset, wrf_timezone: str = "UTC") -> pd.Series:
    if "Time" in ds.coords:
        values = pd.to_datetime(ds["Time"].values, errors="coerce")
    elif "XTIME" in ds:
        values = pd.to_datetime(ds["XTIME"].values, errors="coerce")
    else:
        values = pd.date_range("1970-01-01", periods=int(ds.sizes.get("Time", 1)), freq="h")
    if pd.isna(values).all():
        values = pd.date_range("1970-01-01", periods=int(ds.sizes.get("Time", 1)), freq="h")
    return localize_to_beijing(values, wrf_timezone)


def _surface_array(ds: xr.Dataset, name: str) -> np.ndarray:
    data = ds[name]
    if "Time" not in data.dims:
        data = data.expand_dims(Time=ds.sizes.get("Time", 1))
    return np.asarray(data.values, dtype=float)


def wrf_surface_values(ds: xr.Dataset, variable: str) -> np.ndarray:
    if variable == "temperature" and "T2" in ds:
        return _surface_array(ds, "T2") - 273.15
    if variable == "relative_humidity" and {"T2", "PSFC", "Q2"}.issubset(ds.variables):
        temperature = _surface_array(ds, "T2") - 273.15
        return calculate_relative_humidity(temperature, _surface_array(ds, "PSFC") / 100.0, _surface_array(ds, "Q2"))
    if variable == "specific_humidity" and "Q2" in ds:
        return _surface_array(ds, "Q2")
    if variable == "station_pressure" and "PSFC" in ds:
        return _surface_array(ds, "PSFC") / 100.0
    if variable == "wind_speed_10min_avg" and {"U10", "V10"}.issubset(ds.variables):
        return np.sqrt(_surface_array(ds, "U10") ** 2 + _surface_array(ds, "V10") ** 2)
    raise KeyError(f"WRF surface variable is not available: {variable}")


def _station_increment_grid(
    comparisons: pd.DataFrame,
    *,
    variable: str,
    time_bjt: pd.Timestamp,
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    radius_km: float,
    matching_window_minutes: float = 31.0,
) -> tuple[np.ndarray, np.ndarray]:
    if comparisons.empty or not {"target_variable", "lat", "lon", "wrf_value", "fusion_value"}.issubset(comparisons.columns):
        return np.zeros_like(lat_grid, dtype=float), np.zeros_like(lat_grid, dtype=float)
    data = comparisons[comparisons["target_variable"].eq(variable)].copy()
    if data.empty:
        return np.zeros_like(lat_grid, dtype=float), np.zeros_like(lat_grid, dtype=float)
    data["time_bjt"] = pd.to_datetime(data["time_bjt"], errors="coerce")
    window = data[(data["time_bjt"] - time_bjt).abs() <= pd.Timedelta(minutes=matching_window_minutes)].copy()
    if window.empty:
        nearest = (data["time_bjt"] - time_bjt).abs().idxmin()
        window = data.loc[[nearest]].copy()
    window["increment"] = pd.to_numeric(window["fusion_value"], errors="coerce") - pd.to_numeric(window["wrf_value"], errors="coerce")
    window = window.dropna(subset=["lat", "lon", "increment"])
    if window.empty:
        return np.zeros_like(lat_grid, dtype=float), np.zeros_like(lat_grid, dtype=float)

    # Vectorised IDW via numpy broadcasting: (N_stations, SN, WE)
    station_lats = window["lat"].values.astype(float)[:, np.newaxis, np.newaxis]
    station_lons = window["lon"].values.astype(float)[:, np.newaxis, np.newaxis]
    increments = window["increment"].values.astype(float)[:, np.newaxis, np.newaxis]

    dlat = (lat_grid[np.newaxis, :, :] - station_lats) * 111.0
    dlon = (lon_grid[np.newaxis, :, :] - station_lons) * 111.0 * np.cos(np.deg2rad(lat_grid[np.newaxis, :, :]))
    distances = np.sqrt(dlat ** 2 + dlon ** 2)

    mask = distances <= radius_km
    weights = np.where(mask, 1.0 / np.maximum(distances, 0.1) ** 2, 0.0)

    numerator = np.sum(weights * increments, axis=0)
    denominator = np.sum(weights, axis=0)

    if "uncertainty" in window.columns:
        unc_vals = pd.to_numeric(window["uncertainty"], errors="coerce").fillna(0.0).values.astype(float)
        uncertainty = np.sum(weights * unc_vals[:, np.newaxis, np.newaxis], axis=0)
    else:
        uncertainty = np.sum(weights * np.abs(increments), axis=0)

    increment_grid = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    uncertainty_grid = np.divide(uncertainty, denominator, out=np.zeros_like(uncertainty), where=denominator > 0)
    return increment_grid, uncertainty_grid


def generate_surface_field(
    ds: xr.Dataset,
    comparisons: pd.DataFrame,
    *,
    variables: Iterable[str],
    radius_km: float = 30.0,
    matching_window_minutes: float = 31.0,
    wrf_timezone: str = "UTC",
) -> xr.Dataset:
    lat, lon = lat_lon(ds)
    hgt = terrain(ds)
    times = _dataset_times(ds, wrf_timezone=wrf_timezone)
    coords = {
        "Time": list(times),
        "south_north": np.arange(lat.shape[0]),
        "west_east": np.arange(lat.shape[1]),
    }
    result = xr.Dataset(coords=coords)
    result["lat"] = (("south_north", "west_east"), lat)
    result["lon"] = (("south_north", "west_east"), lon)
    result["terrain_height"] = (("south_north", "west_east"), hgt)

    for variable in variables:
        try:
            wrf = wrf_surface_values(ds, variable)
        except KeyError:
            continue
        increments = []
        uncertainties = []
        for time_bjt in times:
            increment, uncertainty = _station_increment_grid(
                comparisons,
                variable=variable,
                time_bjt=pd.Timestamp(time_bjt),
                lat_grid=lat,
                lon_grid=lon,
                radius_km=radius_km,
                matching_window_minutes=matching_window_minutes,
            )
            increments.append(increment)
            uncertainties.append(uncertainty)
        increment_arr = np.stack(increments, axis=0)
        uncertainty_arr = np.stack(uncertainties, axis=0)
        fusion = apply_physical_constraints(variable, wrf + increment_arr, base=wrf)
        result[f"{variable}_wrf"] = (("Time", "south_north", "west_east"), wrf)
        result[f"{variable}_fusion"] = (("Time", "south_north", "west_east"), fusion)
        result[f"{variable}_increment"] = (("Time", "south_north", "west_east"), fusion - wrf)
        result[f"{variable}_uncertainty"] = (("Time", "south_north", "west_east"), uncertainty_arr)
    return result


def _wrf_temperature_3d(ds: xr.Dataset, surface: xr.Dataset) -> np.ndarray:
    if {"T", "P", "PB"}.issubset(ds.variables):
        theta = np.asarray(ds["T"].values, dtype=float) + 300.0
        pressure = np.asarray(ds["P"].values, dtype=float) + np.asarray(ds["PB"].values, dtype=float)
        return theta * np.power(np.maximum(pressure, 1.0) / 100000.0, 0.286) - 273.15
    base = np.asarray(surface["temperature_wrf"].values, dtype=float)
    return base[:, None, :, :]



def generate_volume_0_3km_field(
    ds: xr.Dataset,
    surface: xr.Dataset,
    *,
    variables: Iterable[str],
    agl_levels_m: Iterable[float],
    increment_profile: pd.DataFrame | None = None,
) -> xr.Dataset:
    """Build the 0-3 km product.

    ``increment_profile`` comes from
    ``vertical_profiles.fit_vertical_increment_profile`` and decides how the surface
    increment is carried upward. Without it the old ``exp(-z/1500)`` decay is used, which
    forces the correction to keep the surface sign at every height -- the measured bias
    profiles reverse sign between the surface and 1-2 km, so that decay makes the error
    aloft worse. See docs/vertical_validation_results.md.
    """
    levels = [float(level) for level in agl_levels_m]
    coords = {
        "Time": surface["Time"].values,
        "height_agl": levels,
        "south_north": surface["south_north"].values,
        "west_east": surface["west_east"].values,
    }
    result = xr.Dataset(coords=coords)
    if "lat" in surface:
        result["lat"] = surface["lat"]
    if "lon" in surface:
        result["lon"] = surface["lon"]
    if "terrain_height" in surface:
        result["terrain_height"] = surface["terrain_height"]

    for variable in variables:
        if f"{variable}_wrf" not in surface:
            try:
                surface_wrf_fallback = wrf_surface_values(ds, variable)
                surface[f"{variable}_wrf"] = (("Time", "south_north", "west_east"), surface_wrf_fallback)
            except KeyError:
                continue
        if f"{variable}_uncertainty" not in surface:
            surface[f"{variable}_uncertainty"] = (("Time", "south_north", "west_east"), np.zeros_like(surface[f"{variable}_wrf"].values))
        if f"{variable}_increment" not in surface:
            surface[f"{variable}_increment"] = (("Time", "south_north", "west_east"), np.zeros_like(surface[f"{variable}_wrf"].values))
        if variable == "temperature":
            wrf3d = _wrf_temperature_3d(ds, surface)
            terrain_2d = np.asarray(surface["terrain_height"].values, dtype=float) if "terrain_height" in surface else terrain(ds)
            heights = mass_agl_heights(ds, terrain_2d=terrain_2d)
            wrf_on_levels = interp_to_agl(wrf3d, heights, levels)
        else:
            surface_wrf = np.asarray(surface[f"{variable}_wrf"].values, dtype=float)
            wrf_on_levels = np.broadcast_to(surface_wrf[:, None, :, :], (surface_wrf.shape[0], len(levels), surface_wrf.shape[1], surface_wrf.shape[2])).copy()

        surface_increment = np.asarray(surface[f"{variable}_increment"].values, dtype=float)
        surface_uncertainty = np.asarray(surface[f"{variable}_uncertainty"].values, dtype=float)
        decay = np.exp(-np.asarray(levels, dtype=float) / LEGACY_DECAY_SCALE_M).reshape(1, len(levels), 1, 1)
        if increment_profile is not None and not increment_profile.empty:
            increment = apply_vertical_increment_profile(surface_increment, increment_profile, variable, levels)
        else:
            increment = surface_increment[:, None, :, :] * decay
        uncertainty = surface_uncertainty[:, None, :, :] * (0.5 + 0.5 * decay)
        fusion = apply_physical_constraints(variable, wrf_on_levels + increment, base=wrf_on_levels)
        result[f"{variable}_wrf"] = (("Time", "height_agl", "south_north", "west_east"), wrf_on_levels)
        result[f"{variable}_fusion"] = (("Time", "height_agl", "south_north", "west_east"), fusion)
        result[f"{variable}_increment"] = (("Time", "height_agl", "south_north", "west_east"), fusion - wrf_on_levels)
        result[f"{variable}_uncertainty"] = (("Time", "height_agl", "south_north", "west_east"), uncertainty)
    return result


def write_field_outputs(
    ds: xr.Dataset,
    comparisons: pd.DataFrame,
    *,
    output_dir: Path | str,
    variables: Iterable[str],
    agl_levels_m: Iterable[float],
    radius_km: float = 30.0,
    matching_window_minutes: float = 31.0,
    wrf_timezone: str = "UTC",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    surface = generate_surface_field(ds, comparisons, variables=variables, radius_km=radius_km, matching_window_minutes=matching_window_minutes, wrf_timezone=wrf_timezone)
    volume = generate_volume_0_3km_field(ds, surface, variables=variables, agl_levels_m=agl_levels_m)
    first_time = pd.Timestamp(surface["Time"].values[0]).strftime("%Y%m%d%H%M")
    surface_path = output_dir / f"surface_field_{first_time}.nc"
    volume_path = output_dir / f"volume_0_3km_field_{first_time}.nc"
    surface.to_netcdf(surface_path, engine="scipy")
    volume.to_netcdf(volume_path, engine="scipy")
    index = pd.DataFrame([_field_index_row(surface, surface_path, volume_path)])
    index_path = output_dir / "surface_field_index.csv"
    index.to_csv(index_path, index=False, encoding="utf-8-sig")
    return {
        "surface": surface,
        "volume": volume,
        "surface_index": index_path,
        "surface_files": [surface_path],
        "volume_files": [volume_path],
    }


def _field_index_row(surface: xr.Dataset, surface_path: Path, volume_path: Path) -> dict:
    return {
        "time_bjt": str(pd.Timestamp(surface["Time"].values[0])),
        "surface_file": str(surface_path),
        "volume_file": str(volume_path),
    }


def write_field_output_collection(
    datasets: Iterable[xr.Dataset],
    comparisons: pd.DataFrame,
    *,
    output_dir: Path | str,
    variables: Iterable[str],
    agl_levels_m: Iterable[float],
    radius_km: float = 30.0,
    matching_window_minutes: float = 31.0,
    wrf_timezone: str = "UTC",
    increment_profile: pd.DataFrame | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    first_surface = None
    first_volume = None
    surface_files: list[Path] = []
    volume_files: list[Path] = []
    index_rows: list[dict] = []

    for ds in datasets:
        surface = generate_surface_field(ds, comparisons, variables=variables, radius_km=radius_km, matching_window_minutes=matching_window_minutes, wrf_timezone=wrf_timezone)
        volume = generate_volume_0_3km_field(
            ds, surface, variables=variables, agl_levels_m=agl_levels_m,
            increment_profile=increment_profile,
        )
        first_time = pd.Timestamp(surface["Time"].values[0]).strftime("%Y%m%d%H%M")
        surface_path = output_dir / f"surface_field_{first_time}.nc"
        volume_path = output_dir / f"volume_0_3km_field_{first_time}.nc"
        surface.to_netcdf(surface_path, engine="scipy")
        volume.to_netcdf(volume_path, engine="scipy")

        if first_surface is None:
            first_surface = surface
            first_volume = volume
        surface_files.append(surface_path)
        volume_files.append(volume_path)
        index_rows.append(_field_index_row(surface, surface_path, volume_path))

    index_path = output_dir / "surface_field_index.csv"
    pd.DataFrame(index_rows).to_csv(index_path, index=False, encoding="utf-8-sig")
    return {
        "surface": first_surface,
        "volume": first_volume,
        "surface_index": index_path,
        "surface_files": surface_files,
        "volume_files": volume_files,
    }
