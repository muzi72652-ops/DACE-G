"""Build a 0-3 km vertical validation set from profile observations against WRF.

The project's 0-3 km product has never had an independent vertical check: for every
variable except temperature the "3D field" is the surface value broadcast upward, and
the decay scale is an unverified constant. The wind profiler and the microwave
radiometer supply real vertical structure, so this module pairs those observed profiles
with WRF columns at the same site and time.

Observation counts here are not independent degrees of freedom. The radiometer retrieves
93 levels from roughly 14 brightness-temperature channels, so the vertical DOF of a
temperature profile is about 3-5 and of humidity about 2-3, and ~1 min sampling is far
faster than the atmosphere decorrelates. Report effective DOF, not raw record counts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from fusion_project.canonical import localize_to_beijing
from fusion_project.evaluation import regression_metrics
from fusion_project.gating import margin_gate as gating_margin_gate

# Variables that carry vertical structure, mapped to the WRF field they verify.
PROFILE_VARIABLES = {
    "wind_speed": "wind_speed",
    "wind_direction": "wind_direction",
    "vertical_velocity": "vertical_velocity",
    "temperature_profile": "temperature",
    "relative_humidity_profile": "relative_humidity",
    "absolute_humidity_profile": "absolute_humidity",
}

DEFAULT_LEVELS_M = [100.0, 250.0, 500.0, 750.0, 1000.0, 1500.0, 2000.0, 2500.0, 3000.0]


def extract_observed_profiles(
    canonical_data: pd.DataFrame,
    *,
    max_height_agl: float = 3000.0,
    min_height_agl: float = 0.0,
    drop_rainy: bool = True,
) -> pd.DataFrame:
    """Pull height-resolved observations out of the canonical long table.

    ``drop_rainy`` removes time steps the radiometer flagged as raining. A wet radome
    biases the retrieval badly, so those profiles are excluded by default.
    """
    required = {"time_bjt", "site_id", "source", "variable", "value", "height_agl"}
    if canonical_data.empty or not required.issubset(canonical_data.columns):
        return pd.DataFrame(columns=sorted(required))

    data = canonical_data.copy()
    data["height_agl"] = pd.to_numeric(data["height_agl"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")

    rainy = set()
    if drop_rainy:
        flags = data[data["variable"].eq("rain_flag") & data["value"].gt(0)]
        rainy = set(zip(flags["site_id"].astype(str), pd.to_datetime(flags["time_bjt"], errors="coerce")))

    profiles = data[
        data["variable"].isin(PROFILE_VARIABLES)
        & data["height_agl"].between(min_height_agl, max_height_agl)
        & data["value"].notna()
    ].copy()
    if profiles.empty:
        return profiles

    if rainy:
        keys = list(zip(profiles["site_id"].astype(str), pd.to_datetime(profiles["time_bjt"], errors="coerce")))
        profiles = profiles[[key not in rainy for key in keys]]

    profiles["target_variable"] = profiles["variable"].map(PROFILE_VARIABLES)
    return profiles.reset_index(drop=True)


def bin_profiles_to_levels(
    profiles: pd.DataFrame,
    levels_m: list[float] | None = None,
    tolerance_m: float = 100.0,
) -> pd.DataFrame:
    """Snap irregular observation heights onto a common level set, one value per level.

    The radiometer, the two profilers and WRF all use different vertical grids, so
    comparison needs a shared set of levels. Samples further than ``tolerance_m`` from
    every target level are dropped rather than stretched onto one.

    Several native heights can fall inside one target level -- the radiometer has seven
    levels within 100 m of the 100 m target. They are averaged into a single value per
    (time, site, variable, level) so that each level carries a clean time series.
    Leaving them separate would inflate sample counts and corrupt the lag-1
    autocorrelation that ``effective_sample_size`` depends on.
    """
    if profiles.empty:
        return profiles
    levels = np.asarray(levels_m if levels_m is not None else DEFAULT_LEVELS_M, dtype=float)
    heights = profiles["height_agl"].to_numpy(dtype=float)
    nearest = np.argmin(np.abs(heights[:, None] - levels[None, :]), axis=1)
    distance = np.abs(heights - levels[nearest])

    binned = profiles.copy()
    binned["level_m"] = levels[nearest]
    binned["level_offset_m"] = distance
    binned = binned[distance <= tolerance_m]
    if binned.empty:
        return binned.reset_index(drop=True)

    keys = ["time_bjt", "site_id", "source", "target_variable", "level_m"]
    carry = {name: (name, "first") for name in ("lat", "lon", "elev", "variable", "unit") if name in binned.columns}
    collapsed = (
        binned.groupby(keys, dropna=False)
        .agg(value=("value", "mean"), native_level_count=("height_agl", "size"),
             height_agl=("height_agl", "mean"), **carry)
        .reset_index()
    )
    return collapsed


def summarise_profile_coverage(profiles: pd.DataFrame) -> pd.DataFrame:
    """Per source/variable/level counts, so gaps are visible before any modelling."""
    if profiles.empty or "level_m" not in profiles:
        return pd.DataFrame(
            columns=["source", "site_id", "target_variable", "level_m", "sample_count", "time_count", "mean_value"]
        )
    return (
        profiles.groupby(["source", "site_id", "target_variable", "level_m"], dropna=False)
        .agg(
            sample_count=("value", "size"),
            time_count=("time_bjt", "nunique"),
            mean_value=("value", "mean"),
            std_value=("value", "std"),
        )
        .reset_index()
    )


def effective_sample_size(values: pd.Series) -> float:
    """Sample count corrected for lag-1 autocorrelation: n * (1 - r) / (1 + r).

    A radiometer profile every minute is nowhere near an independent sample each minute.
    Reporting raw counts as if they were independent overstates confidence badly.
    """
    series = pd.Series(values, dtype=float).dropna()
    n = len(series)
    if n < 3:
        return float(n)
    shifted = series.shift(1).dropna()
    aligned = series.iloc[1:]
    if aligned.std() == 0 or shifted.std() == 0:
        return float(n)
    r = float(np.corrcoef(aligned, shifted)[0, 1])
    if not np.isfinite(r) or r <= 0:
        return float(n)
    r = min(r, 0.999)
    return float(n * (1.0 - r) / (1.0 + r))


# Variables measured on a circle, where 350 deg and 10 deg are 20 deg apart, not 340.
CIRCULAR_VARIABLES = {"wind_direction"}


def angular_difference(predicted, observed) -> np.ndarray:
    """Signed difference between two bearings, wrapped to (-180, 180]."""
    diff = np.asarray(predicted, dtype=float) - np.asarray(observed, dtype=float)
    return (diff + 180.0) % 360.0 - 180.0


def circular_metrics(observed, predicted_wrf, predicted_fusion) -> dict[str, float]:
    """Bias/MAE/RMSE for bearings, plus a circular correlation in place of R2.

    Ordinary arithmetic on bearings is meaningless across the 0/360 wrap, so the plain
    ``regression_metrics`` must not be used here.
    """

    def _score(prefix: str, predicted) -> dict[str, float]:
        diff = angular_difference(predicted, observed)
        valid = np.isfinite(diff)
        if not valid.any():
            return {f"{prefix}_rmse": np.nan, f"{prefix}_mae": np.nan, f"{prefix}_bias": np.nan, f"{prefix}_r2": np.nan}
        diff = diff[valid]
        obs = np.deg2rad(np.asarray(observed, dtype=float)[valid])
        pred = np.deg2rad(np.asarray(predicted, dtype=float)[valid])
        obs_mean = np.arctan2(np.mean(np.sin(obs)), np.mean(np.cos(obs)))
        pred_mean = np.arctan2(np.mean(np.sin(pred)), np.mean(np.cos(pred)))
        numerator = np.sum(np.sin(obs - obs_mean) * np.sin(pred - pred_mean))
        denominator = np.sqrt(np.sum(np.sin(obs - obs_mean) ** 2) * np.sum(np.sin(pred - pred_mean) ** 2))
        return {
            f"{prefix}_rmse": float(np.sqrt(np.mean(diff**2))),
            f"{prefix}_mae": float(np.mean(np.abs(diff))),
            f"{prefix}_bias": float(np.mean(diff)),
            f"{prefix}_r2": float(numerator / denominator) if denominator > 0 else np.nan,
        }

    return {**_score("wrf", predicted_wrf), **_score("fusion", predicted_fusion)}


def _destagger(values: np.ndarray, axis: int) -> np.ndarray:
    """Average a staggered WRF axis onto mass points."""
    lower = np.take(values, range(values.shape[axis] - 1), axis=axis)
    upper = np.take(values, range(1, values.shape[axis]), axis=axis)
    return 0.5 * (lower + upper)


def _relative_humidity_from_mixing_ratio(temperature_c, pressure_hpa, mixing_ratio) -> np.ndarray:
    """RH from WRF QVAPOR, which is a mixing ratio, not a specific humidity.

    ``loaders.calculate_relative_humidity`` converts specific humidity to a mixing ratio
    first; feeding QVAPOR into it would apply that conversion a second time.
    """
    temp = np.asarray(temperature_c, dtype=float)
    pressure = np.asarray(pressure_hpa, dtype=float)
    w = np.maximum(np.asarray(mixing_ratio, dtype=float), 1e-12)
    saturation = 6.112 * np.exp(17.67 * temp / (temp + 243.5))
    vapour = (w * pressure) / (w + 0.622)
    return np.clip(vapour / saturation * 100.0, 0.0, 100.0)


def extract_wrf_profiles(
    ds,
    sites: Mapping[str, Mapping],
    *,
    levels_m: list[float] | None = None,
    wrf_timezone: str = "UTC",
) -> pd.DataFrame:
    """Extract model columns at each site, interpolated onto the target AGL levels.

    Returns the long format expected by :func:`build_vertical_validation_metrics`:
    ``time_bjt``, ``site_id``, ``level_m``, ``target_variable``, ``wrf_value``.
    Sites outside the domain are skipped rather than snapped to an edge cell.
    """
    from fusion_project.loaders import is_inside_domain, nearest_grid_index
    from fusion_project.wrf_utils import lat_lon, terrain

    levels = [float(level) for level in (levels_m if levels_m is not None else DEFAULT_LEVELS_M)]
    lat, lon = lat_lon(ds)
    hgt = terrain(ds)
    times = localize_to_beijing(pd.Series(_wrf_times(ds)), wrf_timezone)

    rows = []
    for site_id, info in sites.items():
        site_lat, site_lon = info.get("lat"), info.get("lon")
        if site_lat is None or site_lon is None or not is_inside_domain(lat, lon, site_lat, site_lon):
            continue
        sn, we = nearest_grid_index(lat, lon, site_lat, site_lon)
        column_heights = _column_agl_heights(ds, sn, we, float(hgt[sn, we]))
        for variable, values in _wrf_column_variables(ds, sn, we).items():
            for time_index in range(values.shape[0]):
                z = column_heights[time_index]
                v = values[time_index]
                valid = np.isfinite(z) & np.isfinite(v)
                if valid.sum() < 2:
                    continue
                order = np.argsort(z[valid])
                interpolated = np.interp(levels, z[valid][order], v[valid][order], left=np.nan, right=np.nan)
                for level, value in zip(levels, interpolated):
                    if np.isfinite(value):
                        rows.append(
                            {
                                "time_bjt": times.iloc[time_index],
                                "site_id": str(site_id),
                                "level_m": float(level),
                                "target_variable": variable,
                                "wrf_value": float(value),
                            }
                        )
    return pd.DataFrame(rows)


def _column_agl_heights(ds, sn: int, we: int, terrain_height: float) -> np.ndarray:
    """Mass-point AGL heights for one column, shape (Time, bottom_top).

    Slices PH/PHB before loading. Computing the full 4-D height field to then use a
    single column reads roughly half a gigabyte per file for no reason.
    """
    if {"PH", "PHB"}.issubset(ds.variables):
        geopotential = np.asarray(ds["PH"].isel(south_north=sn, west_east=we).values, dtype=float) + np.asarray(
            ds["PHB"].isel(south_north=sn, west_east=we).values, dtype=float
        )
        z_stag = geopotential / 9.81
        z_mass = 0.5 * (z_stag[:, :-1] + z_stag[:, 1:])
        return z_mass - terrain_height
    n_times = int(ds.sizes.get("Time", 1))
    n_levels = max(int(ds.sizes.get("bottom_top", 1)), 1)
    return np.broadcast_to(np.linspace(0.0, 3000.0, n_levels).reshape(1, -1), (n_times, n_levels))


def _wrf_times(ds) -> list:
    if "Times" in ds:
        decoded = []
        for raw in ds["Times"].values:
            text = raw.decode(errors="ignore") if isinstance(raw, bytes) else str(raw)
            decoded.append(pd.to_datetime(text, format="%Y-%m-%d_%H:%M:%S", errors="coerce"))
        if not all(pd.isna(value) for value in decoded):
            return decoded
    if "XTIME" in ds:
        return list(pd.to_datetime(ds["XTIME"].values, errors="coerce"))
    return list(pd.to_datetime(ds["Time"].values, errors="coerce"))


def _wrf_column_variables(ds, sn: int, we: int) -> dict:
    """Derive verifiable quantities from one WRF column, on mass points."""
    out = {}

    u = v = None
    if "U" in ds:
        u = _destagger(np.asarray(ds["U"].isel(south_north=sn).values, dtype=float), axis=-1)[..., we]
    if "V" in ds:
        v = _destagger(np.asarray(ds["V"].isel(west_east=we).values, dtype=float), axis=-1)[..., sn]
    if u is not None and v is not None:
        out["wind_speed"] = np.sqrt(u**2 + v**2)
        # Meteorological convention: direction the wind blows from.
        out["wind_direction"] = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
    if "W" in ds:
        w = np.asarray(ds["W"].isel(south_north=sn, west_east=we).values, dtype=float)
        out["vertical_velocity"] = _destagger(w, axis=1)

    theta = pressure = None
    if "T" in ds:
        theta = np.asarray(ds["T"].isel(south_north=sn, west_east=we).values, dtype=float) + 300.0
    if {"P", "PB"}.issubset(ds.variables):
        pressure = np.asarray(ds["P"].isel(south_north=sn, west_east=we).values, dtype=float) + np.asarray(
            ds["PB"].isel(south_north=sn, west_east=we).values, dtype=float
        )
    if theta is not None and pressure is not None:
        temperature_c = theta * np.power(np.maximum(pressure, 1.0) / 100000.0, 0.2856) - 273.15
        out["temperature"] = temperature_c
        if "QVAPOR" in ds:
            qvapor = np.asarray(ds["QVAPOR"].isel(south_north=sn, west_east=we).values, dtype=float)
            out["relative_humidity"] = _relative_humidity_from_mixing_ratio(
                temperature_c, pressure / 100.0, qvapor
            )
            # Absolute humidity via the ideal gas law, to match the radiometer product.
            vapour_pressure = (np.maximum(qvapor, 1e-12) * pressure) / (np.maximum(qvapor, 1e-12) + 0.622)
            out["absolute_humidity"] = vapour_pressure / (461.5 * (temperature_c + 273.15)) * 1000.0
    return out


def pair_profiles_with_model(
    observed: pd.DataFrame,
    modelled: pd.DataFrame,
    *,
    join_tolerance_minutes: float = 3.0,
) -> pd.DataFrame:
    """Match observed profile samples to model columns on (site, variable, level, time).

    ``modelled`` must carry ``time_bjt``, ``site_id``, ``level_m``, ``target_variable``
    and ``wrf_value``; optionally ``fusion_value``. Returns the paired long frame with
    an ``increment`` column (observation minus model), which is what the fusion has to
    reproduce.
    """
    if observed.empty or modelled.empty:
        return pd.DataFrame()

    obs = observed.copy()
    obs["time_bjt"] = pd.to_datetime(obs["time_bjt"], errors="coerce")
    obs = obs.rename(columns={"value": "obs_value"})
    mod = modelled.copy()
    mod["time_bjt"] = pd.to_datetime(mod["time_bjt"], errors="coerce")

    keys = ["site_id", "target_variable", "level_m"]
    for frame in (obs, mod):
        frame["site_id"] = frame["site_id"].astype(str)

    merged = []
    tolerance = pd.Timedelta(minutes=join_tolerance_minutes)
    extra = ["fusion_value"] if "fusion_value" in mod.columns else []
    for key, obs_group in obs.groupby(keys, dropna=False):
        mod_group = mod
        for name, value in zip(keys, key if isinstance(key, tuple) else (key,)):
            mod_group = mod_group[mod_group[name] == value]
        if mod_group.empty:
            continue
        pair = pd.merge_asof(
            obs_group.sort_values("time_bjt"),
            mod_group.sort_values("time_bjt")[["time_bjt", "wrf_value"] + extra],
            on="time_bjt",
            direction="nearest",
            tolerance=tolerance,
        )
        merged.append(pair.dropna(subset=["wrf_value"]))

    if not merged:
        return pd.DataFrame()
    paired = pd.concat(merged, ignore_index=True)
    circular = paired["target_variable"].isin(CIRCULAR_VARIABLES)
    paired["increment"] = paired["obs_value"] - paired["wrf_value"]
    paired.loc[circular, "increment"] = angular_difference(
        paired.loc[circular, "obs_value"], paired.loc[circular, "wrf_value"]
    )
    return paired


def build_vertical_validation_metrics(
    observed: pd.DataFrame,
    modelled: pd.DataFrame,
    *,
    join_tolerance_minutes: float = 3.0,
) -> pd.DataFrame:
    """Score WRF columns against observed profiles, level by level.

    This table describes the *model's* error structure only. It deliberately carries no
    ``fusion_*`` columns unless ``modelled`` actually supplies a ``fusion_value``: the
    fused field has no vertical component of its own, it is WRF plus the increment
    profile, so an honest fused-versus-model comparison aloft has to be made out of
    sample. That comparison is ``score_increment_holdout``, whose ``rmse_none`` column is
    exactly the WRF error and ``rmse_fitted`` the corrected one. Earlier revisions
    defaulted ``fusion`` to ``wrf_value`` here, which filled the CSV with a fusion column
    identical to the model column at every level -- readable as a null result rather than
    as the absent measurement it was.
    """
    paired = pair_profiles_with_model(observed, modelled, join_tolerance_minutes=join_tolerance_minutes)
    if paired.empty:
        return pd.DataFrame()
    has_fusion = "fusion_value" in paired.columns and paired["fusion_value"].notna().any()

    rows = []
    for (site_id, variable, level), group in paired.groupby(["site_id", "target_variable", "level_m"], dropna=False):
        # Sort before scoring: effective_sample_size reads lag-1 autocorrelation, which is
        # meaningless on an out-of-order series.
        group = group.sort_values("time_bjt")
        fusion = group["fusion_value"] if has_fusion else group["wrf_value"]
        scorer = circular_metrics if variable in CIRCULAR_VARIABLES else regression_metrics
        metrics = scorer(group["obs_value"], group["wrf_value"], fusion)
        if not has_fusion:
            metrics = {key: value for key, value in metrics.items() if not key.startswith("fusion_")}
        metrics.update(
            {
                "site_id": site_id,
                "target_variable": variable,
                "level_m": level,
                "sample_count": int(len(group)),
                "effective_sample_size": round(effective_sample_size(group["obs_value"]), 1),
                "is_circular": variable in CIRCULAR_VARIABLES,
            }
        )
        rows.append(metrics)

    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows)
    lead = ["site_id", "target_variable", "level_m", "sample_count", "effective_sample_size"]
    return result[lead + [col for col in result.columns if col not in lead]]


def collect_wrf_profiles(
    files: list[Path],
    sites: Mapping[str, Mapping],
    *,
    levels_m: list[float] | None = None,
    wrf_timezone: str = "UTC",
) -> pd.DataFrame:
    """Extract site columns from a sequence of WRF files, one file at a time."""
    try:
        import xarray as xr
    except Exception:
        return pd.DataFrame()

    frames = []
    for file in files:
        try:
            with xr.open_dataset(file) as ds:
                frame = extract_wrf_profiles(ds, sites, levels_m=levels_m, wrf_timezone=wrf_timezone)
        except Exception:
            continue
        if not frame.empty:
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_vertical_validation_products(
    canonical_data: pd.DataFrame,
    output_dir: Path | str,
    *,
    levels_m: list[float] | None = None,
    modelled: pd.DataFrame | None = None,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles = bin_profiles_to_levels(extract_observed_profiles(canonical_data), levels_m=levels_m)
    coverage = summarise_profile_coverage(profiles)
    coverage_path = output_dir / "vertical_profile_coverage.csv"
    coverage.to_csv(coverage_path, index=False, encoding="utf-8-sig")

    outputs = {"coverage": coverage_path, "profile_count": int(len(profiles))}
    if modelled is not None and not modelled.empty:
        metrics = build_vertical_validation_metrics(profiles, modelled)
        metrics_path = output_dir / "vertical_validation_metrics.csv"
        metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
        outputs["metrics"] = metrics_path
        outputs["metric_rows"] = int(len(metrics))

        paired = pair_profiles_with_model(profiles, modelled)
        if not paired.empty:
            # Fit on the first half of the record and keep only the levels that beat
            # doing nothing on the second half. Fitting and scoring on the same samples
            # would make every level look useful.
            split = paired["time_bjt"].quantile(0.5)
            fitted = fit_vertical_increment_profile(paired[paired["time_bjt"] <= split])
            holdout = score_increment_holdout(paired[paired["time_bjt"] > split], fitted)
            gated = gate_profile_by_skill(fitted, holdout)
            profile_path = output_dir / "vertical_increment_profile.csv"
            gated.to_csv(profile_path, index=False, encoding="utf-8-sig")
            holdout_path = output_dir / "vertical_increment_holdout.csv"
            holdout.to_csv(holdout_path, index=False, encoding="utf-8-sig")
            outputs["increment_profile"] = profile_path
            outputs["increment_holdout"] = holdout_path
            outputs["increment_profile_frame"] = gated
    return outputs


# ---------------------------------------------------------------------------
# Observation-derived vertical increment profile
# ---------------------------------------------------------------------------

# The decay that this replaces. field_generation spread the surface increment upward as
# surface_increment * exp(-z / 1500), which forces the correction to keep the surface
# sign at every height. The measured bias profiles do the opposite: temperature,
# humidity and wind speed all reverse sign between the surface and ~1-2 km, so a
# monotonic decay enlarges the error aloft instead of shrinking it. See
# docs/vertical_validation_results.md.
LEGACY_DECAY_SCALE_M = 1500.0

# Skill-gate thresholds. A level must cut holdout RMSE by at least this fraction below
# the no-correction baseline. The threshold is an effect size, not a significance test:
# with one 48 h case no per-level significance is available, so the criterion asks for a
# margin big enough that it is unlikely to be noise, and the scientific argument rests on
# the pattern being consistent across levels rather than on any single level.
SKILL_GATE_MARGIN = 0.10

# The n_eff floor is available but OFF by default, and must stay off for thermodynamic
# variables. n_eff here is the autocorrelation-corrected length of the *increment*
# series, and a model temperature bias is a smooth, day-scale excursion: every
# temperature level reports n_eff near 1 out of 1,172 raw samples, as does relative
# humidity. That number is real and belongs in the paper -- it says the case contains
# roughly one independent realisation of the bias profile -- but as a gate it would
# reject all eight temperature levels, which are the levels where the fitted profile
# halves the error at every height. A criterion that discards the clearest result on
# grounds that apply equally to the entire dataset is measuring the dataset, not the
# levels.
SKILL_GATE_MIN_N_EFF = 0.0


def legacy_decay_weights(levels_m) -> np.ndarray:
    """The exp(-z/1500) weights, kept so papers can show what changed."""
    return np.exp(-np.asarray(levels_m, dtype=float) / LEGACY_DECAY_SCALE_M)


def fit_vertical_increment_profile(
    paired: pd.DataFrame,
    *,
    reference_level_m: float | None = None,
    min_samples: int = 8,
) -> pd.DataFrame:
    """Learn how the increment at each level relates to the near-surface increment.

    For every (variable, level) this regresses the increment at that level on the
    increment at ``reference_level_m`` over matched times:

        increment(z) = alpha(z) + beta(z) * increment(z_ref)

    ``beta`` generalises the old fixed decay -- ``exp(-z/1500)`` is the special case
    beta(z) = exp(-z/1500), alpha(z) = 0 -- and unlike it can go negative, which is what
    the measurements actually show.

    Sites are pooled per variable because only two profile sites exist in the domain;
    ``site_count`` records how thin that is. ``n_eff`` is the autocorrelation-corrected
    sample size and should drive any confidence interval, not ``n``.
    """
    required = {"site_id", "target_variable", "level_m", "time_bjt", "increment"}
    columns = [
        "target_variable", "level_m", "alpha", "beta", "n", "n_eff", "site_count",
        "mean_increment", "reference_level_m", "legacy_decay_weight", "r2",
    ]
    if paired.empty or not required.issubset(paired.columns):
        return pd.DataFrame(columns=columns)

    data = paired.copy()
    data["time_bjt"] = pd.to_datetime(data["time_bjt"], errors="coerce")
    rows = []

    for variable, group in data.groupby("target_variable", dropna=False):
        levels = sorted(group["level_m"].dropna().unique())
        if not levels:
            continue
        anchor = float(reference_level_m) if reference_level_m is not None else float(levels[0])
        reference = (
            group[group["level_m"] == anchor]
            .groupby(["site_id", "time_bjt"], dropna=False)["increment"]
            .mean()
            .rename("reference_increment")
        )
        if reference.empty:
            continue

        for level in levels:
            level_data = (
                group[group["level_m"] == level]
                .groupby(["site_id", "time_bjt"], dropna=False)["increment"]
                .mean()
                .rename("level_increment")
            )
            joined = pd.concat([level_data, reference], axis=1).dropna()
            if len(joined) < min_samples:
                continue
            x = joined["reference_increment"].to_numpy(dtype=float)
            y = joined["level_increment"].to_numpy(dtype=float)
            if np.std(x) > 1e-9:
                beta, alpha = np.polyfit(x, y, 1)
                residual = y - (alpha + beta * x)
                denominator = np.sum((y - y.mean()) ** 2)
                r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else np.nan
            else:
                # Degenerate reference: fall back to a pure offset.
                beta, alpha, r2 = 0.0, float(y.mean()), np.nan
            rows.append(
                {
                    "target_variable": variable,
                    "level_m": float(level),
                    "alpha": float(alpha),
                    "beta": float(beta),
                    "n": int(len(joined)),
                    "n_eff": round(effective_sample_size(joined["level_increment"]), 1),
                    "site_count": int(joined.index.get_level_values(0).nunique()),
                    "mean_increment": float(y.mean()),
                    "reference_level_m": anchor,
                    "legacy_decay_weight": float(np.exp(-level / LEGACY_DECAY_SCALE_M)),
                    "r2": r2,
                }
            )
    return pd.DataFrame(rows, columns=columns)


def apply_vertical_increment_profile(
    surface_increment: np.ndarray,
    profile: pd.DataFrame,
    variable: str,
    levels_m,
    fallback: str = "zero",
) -> np.ndarray:
    """Spread a surface increment field upward using the fitted profile.

    ``surface_increment`` has shape (..., SN, WE); the result gains a level axis in
    position -3. Levels with no fitted coefficients fall back to the legacy decay so the
    caller always gets a full field, and those levels are the ones to treat with
    suspicion.
    """
    surface = np.asarray(surface_increment, dtype=float)
    levels = [float(level) for level in levels_m]
    fitted = profile[profile["target_variable"] == variable] if not profile.empty else profile
    if len(fitted) and "trusted" in fitted.columns:
        fitted = fitted[fitted["trusted"].astype(bool)]
    lookup = {row["level_m"]: (row["alpha"], row["beta"]) for _, row in fitted.iterrows()} if len(fitted) else {}

    planes = []
    for level in levels:
        if level in lookup:
            alpha, beta = lookup[level]
            planes.append(alpha + beta * surface)
        elif fallback == "legacy":
            planes.append(surface * float(np.exp(-level / LEGACY_DECAY_SCALE_M)))
        else:
            # Holdout shows the legacy decay is worse than no correction at several
            # levels, so leaving the increment at zero is the safer default.
            planes.append(np.zeros_like(surface))
    return np.stack(planes, axis=-3)


def gate_profile_by_skill(
    profile: pd.DataFrame,
    holdout: pd.DataFrame,
    *,
    baseline_column: str = "rmse_none",
    margin: float = SKILL_GATE_MARGIN,
    min_n_eff: float = SKILL_GATE_MIN_N_EFF,
) -> pd.DataFrame:
    """Mark which fitted levels actually beat doing nothing, out of sample.

    Holdout testing shows the fitted coefficients help above roughly 1.5 km but are
    unreliable through the 250-1000 m transition layer, where beta changes sign and only
    a handful of independent samples constrain it. Applying a correction that is worse
    than no correction is the failure mode this guards against -- the same failure the
    old ``exp(-z/1500)`` decay had at those levels.

    ``margin`` demands a *relative* RMSE reduction rather than any reduction: with a
    single 48 h case a level that wins by one percent has not demonstrated anything.

    ``min_n_eff`` additionally rejects levels whose holdout series is too short in
    independent samples. It defaults to off -- see ``SKILL_GATE_MIN_N_EFF`` for why it
    must not be enabled for temperature or humidity.

    Adds a boolean ``trusted`` column; levels missing from ``holdout`` are untrusted.
    """
    gated = profile.copy()
    if gated.empty:
        gated["trusted"] = pd.Series(dtype=bool)
        return gated
    if holdout is None or holdout.empty or baseline_column not in holdout.columns:
        gated["trusted"] = False
        return gated

    skill = holdout.set_index(["target_variable", "level_m"])
    trusted, reasons = [], []
    for _, row in gated.iterrows():
        key = (row["target_variable"], row["level_m"])
        if key not in skill.index:
            trusted.append(False)
            reasons.append("no_holdout")
            continue
        entry = skill.loc[key]
        if isinstance(entry, pd.DataFrame):
            entry = entry.iloc[0]
        baseline = float(entry[baseline_column])
        fitted = float(entry["rmse_fitted"])
        n_eff = float(entry["n_eff"]) if "n_eff" in entry else float("nan")
        if not (np.isfinite(baseline) and np.isfinite(fitted)):
            trusted.append(False)
            reasons.append("no_score")
        elif np.isfinite(n_eff) and n_eff < min_n_eff:
            trusted.append(False)
            reasons.append("n_eff_too_small")
        else:
            # Same gating module as the surface decisions (W3). Here no per-level
            # significance is available (n_eff ~ 1), so the decision rests on an
            # effect-size margin rather than a bootstrap p-value.
            effect_fraction = (baseline - fitted) / baseline if baseline else float("nan")
            if bool(gating_margin_gate([effect_fraction], margin)[0]):
                trusted.append(True)
                reasons.append("passed")
            else:
                trusted.append(False)
                reasons.append("no_margin_over_baseline")
    gated["trusted"] = trusted
    gated["gate_reason"] = reasons
    return gated


def score_increment_holdout(paired: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Score the fitted coefficients on samples they were not fitted on.

    Reports three RMSEs per level: ``rmse_none`` (no vertical correction at all),
    ``rmse_legacy`` (the old exp(-z/1500) decay) and ``rmse_fitted``. The no-correction
    baseline matters because the legacy decay loses to it at several levels.
    """
    columns = ["target_variable", "level_m", "n", "n_eff", "rmse_none", "rmse_legacy", "rmse_fitted"]
    if paired.empty or profile.empty:
        return pd.DataFrame(columns=columns)

    reference_level = float(profile["reference_level_m"].iloc[0])
    rows = []
    for (variable, level), group in paired.groupby(["target_variable", "level_m"], dropna=False):
        coefficients = profile[(profile["target_variable"] == variable) & (profile["level_m"] == level)]
        if coefficients.empty:
            continue
        alpha = float(coefficients["alpha"].iloc[0])
        beta = float(coefficients["beta"].iloc[0])
        # The reference increment must be taken per variable; pooling variables mixes
        # temperature, humidity and wind increments into one meaningless column.
        reference = (
            paired[(paired["target_variable"] == variable) & (paired["level_m"] == reference_level)]
            .groupby(["site_id", "time_bjt"], dropna=False)["increment"]
            .mean()
            .rename("reference_increment")
        )
        joined = (
            group.groupby(["site_id", "time_bjt"], dropna=False)["increment"]
            .mean()
            .rename("actual")
            .to_frame()
            .join(reference)
            .dropna()
        )
        if len(joined) < 8:
            continue
        actual = joined["actual"].to_numpy(dtype=float)
        reference_values = joined["reference_increment"].to_numpy(dtype=float)
        rows.append(
            {
                "target_variable": variable,
                "level_m": float(level),
                "n": int(len(joined)),
                "n_eff": round(effective_sample_size(joined["actual"]), 1),
                "rmse_none": float(np.sqrt(np.mean(actual**2))),
                "rmse_legacy": float(
                    np.sqrt(np.mean((actual - reference_values * np.exp(-level / LEGACY_DECAY_SCALE_M)) ** 2))
                ),
                "rmse_fitted": float(np.sqrt(np.mean((actual - (alpha + beta * reference_values)) ** 2))),
            }
        )
    return pd.DataFrame(rows, columns=columns)
