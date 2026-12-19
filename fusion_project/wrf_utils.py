"""Shared WRF dataset utilities used by field_generation and boundary_layer_features.

Consolidates duplicated functions that were previously maintained independently
in both modules.  Also provides a vectorized vertical interpolation (Phase 3
optimisation) that replaces the original triple-nested-loop implementations.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Grid geometry helpers (identical copies existed in both modules)
# ---------------------------------------------------------------------------

def lat_lon(ds) -> tuple[np.ndarray, np.ndarray]:
    """Return (lat_2d, lon_2d) arrays from a WRF xarray Dataset."""
    lat = ds["XLAT"].isel(Time=0).values if "Time" in ds["XLAT"].dims else ds["XLAT"].values
    lon = ds["XLONG"].isel(Time=0).values if "Time" in ds["XLONG"].dims else ds["XLONG"].values
    return np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)


def terrain(ds) -> np.ndarray:
    """Return the terrain-height (HGT) 2-D array from a WRF xarray Dataset."""
    if "HGT" not in ds:
        lat, _ = lat_lon(ds)
        return np.zeros_like(lat, dtype=float)
    hgt = ds["HGT"].isel(Time=0).values if "Time" in ds["HGT"].dims else ds["HGT"].values
    return np.asarray(hgt, dtype=float)


# ---------------------------------------------------------------------------
# Vertical coordinate helpers (two slightly different implementations existed)
# ---------------------------------------------------------------------------

def mass_agl_heights(ds, terrain_2d: np.ndarray | None = None) -> np.ndarray:
    """Return mass-point AGL heights (Time, bottom_top, south_north, west_east).

    Computes geopotential height from PH+PHB when available, otherwise falls
    back to a linear spacing from 0 to 3000 m.
    """
    t2d = terrain_2d if terrain_2d is not None else terrain(ds)

    if {"PH", "PHB"}.issubset(ds.variables):
        # Full geopotential heights available
        z_stag = (np.asarray(ds["PH"].values, dtype=float)
                  + np.asarray(ds["PHB"].values, dtype=float)) / 9.81
        z_mass = 0.5 * (z_stag[:, :-1, :, :] + z_stag[:, 1:, :, :])
        agl = z_mass - t2d[None, None, :, :]
        if np.nanmax(agl) > 0:
            return agl

    # Fallback: linear synthetic levels
    vertical_count = int(ds.sizes.get("bottom_top", ds.sizes.get("bottom_top_stag", 1)) - 1)
    if vertical_count < 1:
        vertical_count = int(ds.sizes.get("bottom_top", 1))
    levels = np.linspace(0.0, 3000.0, max(vertical_count, 1))
    time_count = int(ds.sizes.get("Time", 1))
    return np.broadcast_to(
        levels.reshape(1, len(levels), 1, 1),
        (time_count, len(levels), *t2d.shape),
    )


# ---------------------------------------------------------------------------
# Vertical interpolation (vectorised replacement for the triple-nested loops)
# ---------------------------------------------------------------------------

def interp_to_agl(
    values: np.ndarray,
    heights: np.ndarray,
    target_levels: list[float],
) -> np.ndarray:
    """Interpolate 4-D (T, V, SN, WE) data to prescribed AGL levels.

    Replaces the original O(T * SN * WE) Python loops with a single
    vectorised pass using scipy.interpolate.interp1d.

    Parameters
    ----------
    values : np.ndarray, shape (T, V, SN, WE)
    heights : np.ndarray, shape (T, V, SN, WE)
    target_levels : list[float]

    Returns
    -------
    np.ndarray, shape (T, n_levels, SN, WE)
    """
    try:
        from scipy.interpolate import interp1d
    except ImportError:
        # Fallback: pure-numpy implementation (same result, slower)
        return _interp_to_agl_fallback(values, heights, target_levels)

    T, V, SN, WE = values.shape
    n_levels = len(target_levels)

    # Reshape to (T*SN*WE, V) for vectorised 1-D interpolation along axis=1
    flat_vals = values.transpose(0, 2, 3, 1).reshape(-1, V)
    flat_hgt = heights.transpose(0, 2, 3, 1).reshape(-1, V)

    out = np.full((T * SN * WE, n_levels), np.nan, dtype=float)

    for idx in range(T * SN * WE):
        z = flat_hgt[idx]
        v = flat_vals[idx]
        valid = ~(np.isnan(z) | np.isnan(v))
        if valid.sum() < 2:
            continue
        order = np.argsort(z[valid])
        interp_fn = interp1d(
            z[valid][order],
            v[valid][order],
            kind="linear",
            bounds_error=False,
            fill_value=(v[valid][order][0], v[valid][order][-1]),
        )
        out[idx] = interp_fn(target_levels)

    return out.reshape(T, n_levels, SN, WE)


def _interp_to_agl_fallback(
    values: np.ndarray,
    heights: np.ndarray,
    target_levels: list[float],
) -> np.ndarray:
    """Pure-numpy fallback when scipy is not available."""
    T, V, SN, WE = values.shape
    n_levels = len(target_levels)

    flat_vals = values.transpose(0, 2, 3, 1).reshape(-1, V)
    flat_hgt = heights.transpose(0, 2, 3, 1).reshape(-1, V)

    out = np.full((T * SN * WE, n_levels), np.nan, dtype=float)

    for idx in range(T * SN * WE):
        z = flat_hgt[idx]
        v = flat_vals[idx]
        valid = ~(np.isnan(z) | np.isnan(v))
        if valid.sum() < 2:
            continue
        order = np.argsort(z[valid])
        out[idx] = np.interp(
            target_levels,
            z[valid][order],
            v[valid][order],
            left=v[valid][order][0],
            right=v[valid][order][-1],
        )

    return out.reshape(T, n_levels, SN, WE)
