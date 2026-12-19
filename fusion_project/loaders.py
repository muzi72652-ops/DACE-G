from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from fusion_project.canonical import ensure_canonical_columns, localize_to_beijing
from fusion_project.config import ProjectConfig, resolve_path


def station_info(stations: Mapping, site_id: str) -> Mapping:
    return stations.get(str(site_id), {})


def path_date(path: Path) -> pd.Timestamp | None:
    """Recover the observation date encoded in a device data path.

    Instrument archives are laid out one directory or file per day
    (``.../隆德/20220702/...``, ``.../M07/D02/220702.TPC.ASC``). Without this, a
    ``max_files`` cap takes the alphabetically first files -- always the earliest date --
    so a run windowed on a later day silently loads nothing at all.
    """
    for part in reversed(path.parts):
        match = re.search(r"(20\d{6})", part)
        if match:
            return pd.to_datetime(match.group(1), format="%Y%m%d", errors="coerce")
        match = re.search(r"\b(\d{6})\b", part)
        if match:
            parsed = pd.to_datetime(match.group(1), format="%y%m%d", errors="coerce")
            if parsed is not None and not pd.isna(parsed):
                return parsed
    return None


def filter_files_by_date(files: list[Path], start=None, end=None) -> list[Path]:
    """Keep files whose encoded date falls in [start, end]; undated files are kept."""
    if start is None and end is None:
        return files
    start_day = pd.Timestamp(start).normalize() if start is not None else None
    end_day = pd.Timestamp(end).normalize() if end is not None else None
    kept = []
    for file in files:
        day = path_date(file)
        if day is None:
            kept.append(file)
            continue
        if start_day is not None and day < start_day:
            continue
        if end_day is not None and day > end_day:
            continue
        kept.append(file)
    return kept


def nearest_grid_index(lat2d, lon2d, target_lat: float, target_lon: float) -> tuple[int, int]:
    lat_arr = np.asarray(lat2d, dtype=float)
    lon_arr = np.asarray(lon2d, dtype=float)
    distance = (lat_arr - target_lat) ** 2 + (lon_arr - target_lon) ** 2
    idx = np.unravel_index(np.nanargmin(distance), distance.shape)
    return int(idx[0]), int(idx[1])


def is_inside_domain(lat2d, lon2d, target_lat: float, target_lon: float) -> bool:
    """Reject points outside the model domain.

    ``nearest_grid_index`` silently clamps to an edge cell for outside points, which
    would pair a station with model data from a different location entirely. Callers
    must check this first. See data_registry/coordinate_provenance.md.
    """
    lat_arr = np.asarray(lat2d, dtype=float)
    lon_arr = np.asarray(lon2d, dtype=float)
    if target_lat is None or target_lon is None:
        return False
    if not (np.isfinite(target_lat) and np.isfinite(target_lon)):
        return False
    return bool(
        np.nanmin(lat_arr) <= target_lat <= np.nanmax(lat_arr)
        and np.nanmin(lon_arr) <= target_lon <= np.nanmax(lon_arr)
    )


def calculate_relative_humidity(temperature_c, pressure_hpa, specific_humidity):
    """Calculate RH from WRF temperature, pressure, and water-vapor mixing ratio.

    The historical argument name ``specific_humidity`` is retained for API
    compatibility. WRF ``Q2``/``QVAPOR`` are mixing ratios, so no additional
    ``q/(1-q)`` conversion is applied here.
    """
    temp = np.clip(np.asarray(temperature_c, dtype=float), -80.0, 60.0)
    pressure = np.clip(np.asarray(pressure_hpa, dtype=float), 400.0, 1100.0)
    mixing_ratio = np.maximum(np.asarray(specific_humidity, dtype=float), 1e-12)
    saturation_vapor_pressure = 6.112 * np.exp(17.67 * temp / (temp + 243.5))
    vapor_pressure = (mixing_ratio * pressure) / (mixing_ratio + 0.622)
    return np.clip((vapor_pressure / saturation_vapor_pressure) * 100.0, 0.0, 100.0)


def canonical_records(
    df: pd.DataFrame,
    *,
    source: str,
    site_id: str,
    variable_columns: Mapping[str, tuple[str, str]],
    time_column: str,
    timezone_name: str,
    raw_path: str,
    stations: Mapping,
    height_agl: float = 0.0,
) -> pd.DataFrame:
    if df.empty:
        return ensure_canonical_columns(pd.DataFrame())
    info = station_info(stations, site_id)
    times = localize_to_beijing(df[time_column], timezone_name)
    rows = []
    for raw_column, (variable, unit) in variable_columns.items():
        if raw_column not in df.columns:
            continue
        part = pd.DataFrame(
            {
                "time_bjt": times,
                "source": source,
                "site_id": str(site_id),
                "lat": info.get("lat", np.nan),
                "lon": info.get("lon", np.nan),
                "elev": info.get("elev", np.nan),
                "height_agl": height_agl,
                "variable": variable,
                "value": pd.to_numeric(df[raw_column], errors="coerce"),
                "unit": unit,
                "raw_path": raw_path,
            }
        )
        rows.append(part)
    return ensure_canonical_columns(pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


class DisasterObsLoader:
    """Loader for the Liupan disaster-prevention station Excel files."""

    def __init__(self, config: ProjectConfig):
        self.config = config
        source = config.sources.get("obs_disaster", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "Asia/Shanghai")

    def load(self, start=None, end=None, station_ids: list[str] | None = None, max_files: int | None = None) -> pd.DataFrame:
        station_ids = station_ids or sorted([path.name for path in self.root.iterdir() if path.is_dir()])
        frames = []
        for site_id in station_ids:
            files = sorted((self.root / site_id).glob("*.xls*"))
            if max_files is not None:
                files = files[:max_files]
            for file in files:
                frame = self._read_one_excel(file, site_id)
                if not frame.empty:
                    frames.append(frame)
        if not frames:
            return ensure_canonical_columns(pd.DataFrame())
        data = pd.concat(frames, ignore_index=True)
        if start is not None:
            data = data[data["time_bjt"] >= pd.Timestamp(start)]
        if end is not None:
            data = data[data["time_bjt"] <= pd.Timestamp(end)]
        return ensure_canonical_columns(data)

    def _read_one_excel(self, file: Path, site_id: str) -> pd.DataFrame:
        raw = None
        for header in [1, 0, 2]:
            try:
                candidate = pd.read_excel(file, header=header)
            except Exception:
                continue
            candidate.columns = [str(col).strip().replace("\n", "").replace("\r", "") for col in candidate.columns]
            if "时间" in candidate.columns or len(candidate.columns) >= 12:
                raw = candidate
                break
        if raw is None or raw.empty:
            return ensure_canonical_columns(pd.DataFrame())
        column_map = {}
        index_map = {
            0: "time",
            4: "station_pressure",
            8: "wind_speed_10min_avg",
            9: "temperature",
            10: "relative_humidity",
            11: "precipitation",
        }
        for idx, name in index_map.items():
            if idx < len(raw.columns):
                column_map[raw.columns[idx]] = name
        raw = raw.rename(columns=column_map)
        raw["time"] = pd.to_datetime(raw["time"].astype(str), format="%Y%m%d%H%M%S", errors="coerce")
        raw = raw.dropna(subset=["time"])
        variable_columns = {
            "temperature": ("temperature", "degC"),
            "relative_humidity": ("relative_humidity", "%"),
            "station_pressure": ("station_pressure", "hPa"),
            "wind_speed_10min_avg": ("wind_speed_10min_avg", "m s-1"),
            "precipitation": ("precipitation", "mm"),
        }
        return canonical_records(
            raw,
            source="obs_disaster",
            site_id=site_id,
            variable_columns=variable_columns,
            time_column="time",
            timezone_name=self.timezone,
            raw_path=str(file),
            stations=self.config.stations,
        )


class WindProfilerLoader:
    """Load wind profiler radar profiles from all configured sites.

    The radar writes three products per day: ``OOBS`` hourly, ``HOBS`` half-hourly and
    ``ROBS`` every 6 minutes. ``ROBS`` is the default because its interval matches the
    WRF_LES_256 output interval exactly, so profiles pair with model time steps without
    any temporal interpolation. See docs/profile_data_survey.md.
    """

    DEFAULT_SITES = {"隆德": "53914", "大湾": "dawan_site"}

    def __init__(
        self,
        config: ProjectConfig,
        site_map: Mapping[str, str] | None = None,
        product: str | None = None,
    ):
        self.config = config
        source = config.sources.get("wind_profiler", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "Asia/Shanghai")
        self.product = (product or source.get("product") or "ROBS").upper()
        self.site_map = dict(site_map or source.get("sites") or self.DEFAULT_SITES)
        self.time_range = config.time_range

    def load(self, max_files: int | None = None) -> pd.DataFrame:
        frames = []
        for site_name, site_id in self.site_map.items():
            files = sorted((self.root / site_name).glob(f"*/WNDOBS/{self.product}/*.TXT"))
            files = filter_files_by_date(files, self.time_range.get("start_bjt"), self.time_range.get("end_bjt"))
            if max_files is not None:
                files = files[:max_files]
            for file in files:
                frame = self._read_one(file, site_id)
                if not frame.empty:
                    frames.append(frame)
        return ensure_canonical_columns(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())

    def _read_one(self, file: Path, site_id: str) -> pd.DataFrame:
        rows = []
        try:
            lines = file.read_text(encoding="gb18030", errors="ignore").splitlines()
        except Exception:
            return ensure_canonical_columns(pd.DataFrame())
        if len(lines) < 4:
            return ensure_canonical_columns(pd.DataFrame())
        parts = lines[1].split()
        if len(parts) < 6:
            return ensure_canonical_columns(pd.DataFrame())
        record_time = pd.to_datetime(parts[5], format="%Y%m%d%H%M%S", errors="coerce")
        if pd.isna(record_time):
            return ensure_canonical_columns(pd.DataFrame())
        time_bjt = localize_to_beijing(pd.Series([record_time]), self.timezone).iloc[0]
        info = station_info(self.config.site_registry, site_id)
        for line in lines[3:]:
            if line.strip() == "NNNN":
                break
            values = line.split()
            if len(values) < 4:
                continue
            height = _safe_float(values[0])
            if np.isnan(height):
                continue
            for raw_value, variable, unit in [
                (values[1], "wind_direction", "degree"),
                (values[2], "wind_speed", "m s-1"),
                (values[3], "vertical_velocity", "m s-1"),
            ]:
                value = _safe_float(raw_value)
                rows.append(
                    {
                        "time_bjt": time_bjt,
                        "source": "wind_profiler",
                        "site_id": str(site_id),
                        "lat": info.get("lat", np.nan),
                        "lon": info.get("lon", np.nan),
                        "elev": info.get("elev", np.nan),
                        "height_agl": height,
                        "variable": variable,
                        "value": value,
                        "unit": unit,
                        "raw_path": str(file),
                    }
                )
        return ensure_canonical_columns(pd.DataFrame(rows))


def _safe_float(value) -> float:
    text = str(value)
    if "/" in text or "9999" in text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


class WRFPointLoader:
    """Extract WRF-LES nearest-grid station values into canonical long-table records."""

    def __init__(self, config: ProjectConfig):
        self.config = config
        source = config.sources.get("wrf_les", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "UTC")
        self.pattern = source.get("file_pattern", "wrfout_d05_*")

    def load(self, station_ids: list[str] | None = None, max_files: int | None = None) -> pd.DataFrame:
        try:
            import xarray as xr
        except Exception:
            return ensure_canonical_columns(pd.DataFrame())

        station_ids = station_ids or sorted(self.config.stations.keys())
        files = sorted(self.root.glob(self.pattern))
        if max_files is not None:
            files = files[:max_files]
        frames = []
        for file in files:
            try:
                with xr.open_dataset(file) as ds:
                    frames.extend(self._extract_dataset(ds, file, station_ids))
            except Exception:
                continue
        return ensure_canonical_columns(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())

    @staticmethod
    def valid_time_mask(ds) -> np.ndarray:
        """Flag time steps that actually contain model output.

        A WRF run killed mid-write leaves trailing time steps filled with zeros and a
        garbage ``Times`` string. Those slices decode as -273.15 degC and would poison
        the residual tables, so they are dropped at load time rather than relying on
        downstream QC to catch them.
        """
        n_times = int(ds.sizes.get("Time", 1))
        mask = np.ones(n_times, dtype=bool)
        reference = None
        for name in ("T2", "PSFC"):
            if name in ds:
                reference = np.asarray(ds[name].values, dtype=float)
                break
        if reference is None:
            return mask
        flat = reference.reshape(reference.shape[0], -1)
        with np.errstate(invalid="ignore"):
            means = np.nanmean(flat, axis=1)
        # Absolute temperature / pressure in Pa are never near zero in a valid field.
        mask[: len(means)] = np.isfinite(means) & (means > 100.0)
        return mask

    def _extract_dataset(self, ds, file: Path, station_ids: list[str]) -> list[pd.DataFrame]:
        if "XLAT" not in ds or "XLONG" not in ds:
            return []
        lat = ds["XLAT"].isel(Time=0).values if "Time" in ds["XLAT"].dims else ds["XLAT"].values
        lon = ds["XLONG"].isel(Time=0).values if "Time" in ds["XLONG"].dims else ds["XLONG"].values
        times = self._dataset_times(ds)
        frames = []
        for site_id in station_ids:
            info = station_info(self.config.stations, site_id)
            if info.get("use_for_wrf_pairing") is False:
                continue
            if info.get("lat") is None or info.get("lon") is None:
                continue
            if not is_inside_domain(lat, lon, info["lat"], info["lon"]):
                continue
            sn, we = nearest_grid_index(lat, lon, info["lat"], info["lon"])
            frames.append(self._extract_station(ds, times, file, site_id, sn, we))
        return frames

    def _dataset_times(self, ds) -> pd.Series:
        if "XTIME" in ds:
            raw_times = pd.to_datetime(ds["XTIME"].values, errors="coerce")
        elif "Time" in ds.coords:
            raw_times = pd.to_datetime(ds["Time"].values, errors="coerce")
        else:
            raw_times = pd.Series(range(int(ds.sizes.get("Time", 1))))
        return localize_to_beijing(pd.Series(raw_times), self.timezone)

    def _point_values(self, ds, name: str, sn: int, we: int):
        if name not in ds:
            return None
        data = ds[name]
        selectors = {}
        if "south_north" in data.dims:
            selectors["south_north"] = sn
        if "west_east" in data.dims:
            selectors["west_east"] = we
        return data.isel(**selectors).values

    def _extract_station(self, ds, times: pd.Series, file: Path, site_id: str, sn: int, we: int) -> pd.DataFrame:
        info = station_info(self.config.stations, site_id)
        records = []
        t2 = self._point_values(ds, "T2", sn, we)
        psfc = self._point_values(ds, "PSFC", sn, we)
        q2 = self._point_values(ds, "Q2", sn, we)
        u10 = self._point_values(ds, "U10", sn, we)
        v10 = self._point_values(ds, "V10", sn, we)
        hgt = self._point_values(ds, "HGT", sn, we)
        hgt_scalar = float(np.ravel(hgt)[0]) if hgt is not None else np.nan

        variables = {}
        if t2 is not None:
            temperature = np.asarray(t2, dtype=float) - 273.15
            variables["temperature"] = (temperature, "degC")
            if q2 is not None:
                # Retain Q2 as an explicit physical-context variable. Q2 is a
                # water-vapor mixing ratio, not a default deployment predictor;
                # the optional thermodynamic pilot consumes it for the physics loss.
                variables["specific_humidity"] = (np.asarray(q2, dtype=float), "kg kg-1")
            if psfc is not None and q2 is not None:
                variables["relative_humidity"] = (
                    calculate_relative_humidity(temperature, np.asarray(psfc) / 100.0, q2),
                    "%",
                )
        if psfc is not None:
            variables["station_pressure"] = (np.asarray(psfc, dtype=float) / 100.0, "hPa")
        if u10 is not None and v10 is not None:
            variables["wind_speed_10min_avg"] = (np.sqrt(np.asarray(u10) ** 2 + np.asarray(v10) ** 2), "m s-1")

        valid_mask = self.valid_time_mask(ds)
        for variable, (values, unit) in variables.items():
            values = np.ravel(values)
            for idx, value in enumerate(values[: len(times)]):
                if idx < len(valid_mask) and not valid_mask[idx]:
                    continue
                records.append(
                    {
                        "time_bjt": times.iloc[idx],
                        "source": "wrf_les",
                        "site_id": site_id,
                        "lat": info.get("lat", np.nan),
                        "lon": info.get("lon", np.nan),
                        "elev": info.get("elev", np.nan),
                        "height_agl": 2.0 if variable in {"temperature", "relative_humidity"} else 10.0,
                        "variable": variable,
                        "value": value,
                        "unit": unit,
                        "uncertainty": abs(float(info.get("elev", np.nan)) - hgt_scalar) if not np.isnan(hgt_scalar) else np.nan,
                        "raw_path": str(file),
                    }
                )
        return ensure_canonical_columns(pd.DataFrame(records))
