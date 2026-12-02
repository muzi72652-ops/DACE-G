from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from fusion_project.canonical import ensure_canonical_columns, localize_to_beijing
from fusion_project.config import ProjectConfig, resolve_path
from fusion_project.loaders import filter_files_by_date


def _station_info(stations: Mapping, site_id: str) -> Mapping:
    return stations.get(str(site_id), {})


def _read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            return data.decode(encoding).replace("\x00", "")
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore").replace("\x00", "")


def _to_float(value) -> float:
    text = str(value).strip().strip('"')
    if not text or text.upper() in {"NAN", "NA", "NULL", "9999", "9999.0"}:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _record(
    *,
    time_bjt,
    source: str,
    site_id: str,
    stations: Mapping,
    height_agl: float,
    variable: str,
    value,
    unit: str,
    raw_path: Path,
) -> dict:
    info = _station_info(stations, site_id)
    return {
        "time_bjt": time_bjt,
        "source": source,
        "site_id": str(site_id),
        "lat": info.get("lat", np.nan),
        "lon": info.get("lon", np.nan),
        "elev": info.get("elev", np.nan),
        "height_agl": height_agl,
        "variable": variable,
        "value": value,
        "unit": unit,
        "raw_path": str(raw_path),
    }


def _normalise_temperature(value: float) -> float:
    return value - 273.15 if value > 150.0 else value


def _parse_altitude_line(line: str) -> list[float]:
    clean = line.split("#", 1)[0]
    values = []
    for token in clean.split(","):
        number = _to_float(token)
        if not np.isnan(number):
            values.append(float(number))
    return values


# RPG radiometer ASCII products, identified by the file suffix rather than by anything
# inside the file. Without this a HPC humidity profile is ingested as temperature.
RPG_PRODUCTS = {"TPC", "HPC", "LPR"}

# A single file may hold several data blocks, each introduced by its own "# Ye , Mo ..."
# header and sharing one altitude-level line. HPC in particular stores absolute humidity
# first and relative humidity second, distinguishable only by the unit in the header.
RPG_BLOCK_VARIABLES = {
    ("TPC", "K"): ("temperature_profile", "degC"),
    ("HPC", "G/M^3"): ("absolute_humidity_profile", "g m-3"),
    ("HPC", ""): ("relative_humidity_profile", "%"),
    ("LPR", "G/M^3"): ("liquid_water_profile", "g m-3"),
}


def rpg_product_of(path: Path) -> str | None:
    """Return the RPG product code of a file such as ``220702.CMP.TPC.ASC``.

    ``CMP.TPC`` is reported separately from ``TPC``: the composite product merges the
    elevation-scanning boundary-layer retrieval into the zenith retrieval, so the two
    files hold *different* temperatures for the same timestamps (on 2022-07-02 the file
    maxima differ by 5 K). Loading both would silently average two retrievals together.
    """
    tokens = [token.upper() for token in path.name.split(".")]
    for index, token in enumerate(tokens):
        if token in RPG_PRODUCTS:
            if token == "TPC" and index > 0 and tokens[index - 1] == "CMP":
                return "CMP.TPC"
            return token
    return None


def _rpg_header_unit(header: str) -> str:
    """Extract the unit from a block header, e.g. ``T(H1) [K]`` -> ``K``."""
    match = re.search(r"\[([^\]]+)\]", header.split("Rain Flag", 1)[-1])
    return match.group(1).strip().upper() if match else ""


def _read_microwave_ascii(path: Path, site_id: str, stations: Mapping, timezone_name: str) -> pd.DataFrame:
    product = rpg_product_of(path)
    if product is None:
        return ensure_canonical_columns(pd.DataFrame())
    # The composite file has the same block layout as the plain product it derives from.
    product = product.rsplit(".", 1)[-1]

    lines = [line.strip() for line in _read_text(path).splitlines() if line.strip()]
    altitude_levels: list[float] = []
    for line in lines:
        if "Altitude Levels" in line and "Number" not in line:
            altitude_levels = _parse_altitude_line(line)
            break
    if not altitude_levels:
        return ensure_canonical_columns(pd.DataFrame())

    rows = []
    variable = unit = None
    block_index = -1
    for line in lines:
        if line.startswith("# Ye"):
            block_index += 1
            spec = RPG_BLOCK_VARIABLES.get((product, _rpg_header_unit(line)))
            variable, unit = spec if spec else (None, None)
            # The rain flag repeats in every block; keep it once.
            emit_rain_flag = block_index == 0
            continue
        if variable is None or not re.match(r"^\d{2,4}\s*,", line):
            continue
        parts = [part.strip().strip(";") for part in line.split(",")]
        if len(parts) < 7 + len(altitude_levels):
            continue
        year = int(_to_float(parts[0]))
        year = 2000 + year if year < 100 else year
        try:
            timestamp = pd.Timestamp(
                year=year,
                month=int(_to_float(parts[1])),
                day=int(_to_float(parts[2])),
                hour=int(_to_float(parts[3])),
                minute=int(_to_float(parts[4])),
                second=int(_to_float(parts[5])),
            )
        except (ValueError, TypeError):
            continue
        time_bjt = localize_to_beijing([timestamp], timezone_name).iloc[0]
        for height, raw_value in zip(altitude_levels, parts[7 : 7 + len(altitude_levels)]):
            value = _to_float(raw_value)
            if variable == "temperature_profile":
                value = _normalise_temperature(value)
            rows.append(
                _record(
                    time_bjt=time_bjt,
                    source="microwave",
                    site_id=site_id,
                    stations=stations,
                    height_agl=height,
                    variable=variable,
                    value=value,
                    unit=unit,
                    raw_path=path,
                )
            )
        if emit_rain_flag:
            # Column 7 is the rain flag; a wet radome badly degrades the retrieval, so it
            # is carried through as its own record for downstream clear-sky screening.
            rows.append(
                _record(
                    time_bjt=time_bjt,
                    source="microwave",
                    site_id=site_id,
                    stations=stations,
                    height_agl=0.0,
                    variable="rain_flag",
                    value=_to_float(parts[6]),
                    unit="",
                    raw_path=path,
                )
            )
    return ensure_canonical_columns(pd.DataFrame(rows))


def _read_microwave_csv(path: Path, site_id: str, stations: Mapping, timezone_name: str) -> pd.DataFrame:
    text = _read_text(path)
    lines = [line.strip().strip(";") for line in text.splitlines() if line.strip()]
    header_idx = next((idx for idx, line in enumerate(lines) if line.startswith("年,月,日")), None)
    if header_idx is None:
        return ensure_canonical_columns(pd.DataFrame())
    columns = [col.strip() for col in lines[header_idx].split(",")]
    heights = []
    value_positions = []
    for idx, column in enumerate(columns):
        match = re.match(r"(\d+(?:\.\d+)?)-温度廓线值", column)
        if match:
            heights.append(float(match.group(1)))
            value_positions.append(idx)
    rows = []
    for line in lines[header_idx + 1 :]:
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < max(value_positions, default=0) + 1:
            continue
        try:
            timestamp = pd.Timestamp(
                year=int(parts[0]),
                month=int(parts[1]),
                day=int(parts[2]),
                hour=int(parts[3]),
                minute=int(parts[4]),
                second=int(parts[5]),
            )
        except Exception:
            continue
        time_bjt = localize_to_beijing([timestamp], timezone_name).iloc[0]
        for height, pos in zip(heights, value_positions):
            rows.append(
                _record(
                    time_bjt=time_bjt,
                    source="microwave",
                    site_id=site_id,
                    stations=stations,
                    height_agl=height,
                    variable="temperature_profile",
                    value=_normalise_temperature(_to_float(parts[pos])),
                    unit="degC",
                    raw_path=path,
                )
            )
    return ensure_canonical_columns(pd.DataFrame(rows))


def read_microwave_profile_file(
    path: str | Path,
    *,
    site_id: str,
    stations: Mapping,
    timezone_name: str = "Asia/Shanghai",
) -> pd.DataFrame:
    path = Path(path)
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".csv"):
        return _read_microwave_csv(path, site_id, stations, timezone_name)
    return _read_microwave_ascii(path, site_id, stations, timezone_name)


def _read_toa5(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, skiprows=[0, 2, 3], low_memory=False)
    except Exception:
        return pd.DataFrame()


def _toa5_records(
    raw: pd.DataFrame,
    *,
    path: Path,
    site_id: str,
    stations: Mapping,
    source: str,
    variable_map: Mapping[str, tuple[str, str, float, float]],
    timezone_name: str,
) -> pd.DataFrame:
    if raw.empty or "TIMESTAMP" not in raw:
        return ensure_canonical_columns(pd.DataFrame())
    times = localize_to_beijing(pd.to_datetime(raw["TIMESTAMP"], errors="coerce"), timezone_name)
    rows = []
    for column, (variable, unit, height_agl, factor) in variable_map.items():
        if column not in raw:
            continue
        values = pd.to_numeric(raw[column].replace("NAN", np.nan), errors="coerce") * factor
        for time_bjt, value in zip(times, values):
            rows.append(
                _record(
                    time_bjt=time_bjt,
                    source=source,
                    site_id=site_id,
                    stations=stations,
                    height_agl=height_agl,
                    variable=variable,
                    value=value,
                    unit=unit,
                    raw_path=path,
                )
            )
    return ensure_canonical_columns(pd.DataFrame(rows))


def read_sonic_file(
    path: str | Path,
    *,
    site_id: str,
    stations: Mapping,
    timezone_name: str = "Asia/Shanghai",
) -> pd.DataFrame:
    path = Path(path)
    variable_map = {
        "wind_Magnitude_WVT": ("sonic_wind_speed", "m s-1", 3.0, 1.0),
        "wind_Direction_WVT": ("sonic_wind_direction", "degree", 3.0, 1.0),
        "wind_W_Avg": ("sonic_vertical_velocity", "m s-1", 3.0, 1.0),
        "wind_T_Avg": ("sonic_temperature", "degC", 3.0, 1.0),
    }
    return _toa5_records(
        _read_toa5(path),
        path=path,
        site_id=site_id,
        stations=stations,
        source="sonic",
        variable_map=variable_map,
        timezone_name=timezone_name,
    )


def read_flux_file(
    path: str | Path,
    *,
    site_id: str,
    stations: Mapping,
    timezone_name: str = "Asia/Shanghai",
) -> pd.DataFrame:
    path = Path(path)
    variable_map = {
        "Hs": ("sensible_heat_flux", "W m-2", 3.0, 1.0),
        "LE_wpl": ("latent_heat_flux", "W m-2", 3.0, 1.0),
        "u_star": ("friction_velocity", "m s-1", 3.0, 1.0),
        "t_hmp_Avg": ("temperature", "degC", 2.0, 1.0),
        "rh_hmp_Avg": ("relative_humidity", "%", 2.0, 100.0),
        "press_Avg": ("station_pressure", "hPa", 2.0, 10.0),
        "wnd_spd": ("flux_wind_speed", "m s-1", 3.0, 1.0),
        "wnd_dir_compass": ("flux_wind_direction", "degree", 3.0, 1.0),
    }
    frame = _toa5_records(
        _read_toa5(path),
        path=path,
        site_id=site_id,
        stations=stations,
        source="flux",
        variable_map=variable_map,
        timezone_name=timezone_name,
    )
    humidity = frame["variable"].eq("relative_humidity") & frame["value"].le(1.5)
    frame.loc[humidity, "value"] = frame.loc[humidity, "value"] * 100.0
    return ensure_canonical_columns(frame)


class MicrowaveRadiometerLoader:
    """Load RPG radiometer retrieved profiles.

    Only 隆德 is enabled by default: the 泾源 instrument sits at 53916, which falls
    ~6 km outside the d05 domain and so cannot be paired with model grid points.
    """

    DEFAULT_SITES = {"隆德": "53914"}
    # TPC (temperature) and HPC (humidity) are what the 0-3 km validation consumes. LPR
    # is a valid product but no downstream step reads liquid water, and at ~58 MB per day
    # it dominates the load time, so it is opt-in via ``sources.microwave.products``.
    DEFAULT_PRODUCTS = ("CMP.TPC", "HPC")

    def __init__(
        self,
        config: ProjectConfig,
        site_map: Mapping[str, str] | None = None,
        products: tuple[str, ...] | None = None,
    ):
        self.config = config
        source = config.sources.get("microwave", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "Asia/Shanghai")
        self.site_map = dict(site_map or source.get("sites") or self.DEFAULT_SITES)
        self.products = {p.upper() for p in (products or source.get("products") or self.DEFAULT_PRODUCTS)}
        self.time_range = config.time_range

    def _candidate_files(self) -> list[tuple[Path, str]]:
        # The archive is one directory per day (``M07/D02/220702.TPC.ASC``) covering a
        # whole month. Without the date filter a ``max_files`` cap keeps the
        # alphabetically first files -- always D01 -- and a run windowed on any later day
        # loads nothing at all.
        start = self.time_range.get("start_bjt")
        end = self.time_range.get("end_bjt")
        found = []
        for site_name, site_id in self.site_map.items():
            site_root = self.root / site_name
            if not site_root.exists():
                continue
            paths = [
                path
                for path in sorted(site_root.rglob("*"))
                if path.is_file()
                and (
                    path.suffix.lower() == ".csv"
                    or (path.suffix.lower() == ".asc" and rpg_product_of(path) in self.products)
                )
            ]
            found.extend((path, site_id) for path in filter_files_by_date(paths, start, end))
        return found

    def load(self, max_files: int | None = None) -> pd.DataFrame:
        files = self._candidate_files()
        if max_files is not None:
            files = files[:max_files]
        frames = []
        for file, site_id in files:
            frame = read_microwave_profile_file(
                file,
                site_id=site_id,
                stations=self.config.site_registry,
                timezone_name=self.timezone,
            )
            if not frame.empty:
                frames.append(frame)
        return ensure_canonical_columns(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())


class SonicAnemometerLoader:
    """Load 10 m sonic anemometer records, one directory per site.

    Sites are matched on the exact directory name rather than a substring, because
    「六盘山气象站」 and 「六盘山梯度」 are different points 1 km apart at 2842 m and
    2600 m. 「东坡山腰」/「东坡山顶」 are omitted until their coordinates are confirmed
    against the proposal figure — see data_registry/coordinate_provenance.md.
    """

    DEFAULT_SITES = {
        "六盘山气象站": "53910",
        "峰台林场": "Y3227",
        "杨家店": "Y3228",
        "六盘山梯度": "liupanshan_gradient",
    }

    def __init__(self, config: ProjectConfig, site_map: Mapping[str, str] | None = None):
        self.config = config
        source = config.sources.get("sonic", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "Asia/Shanghai")
        self.site_map = dict(site_map or source.get("sites") or self.DEFAULT_SITES)

    def _site_of(self, file: Path) -> str | None:
        try:
            parts = file.relative_to(self.root).parts
        except ValueError:
            return None
        return next((self.site_map[part] for part in parts if part in self.site_map), None)

    def load(self, max_files: int | None = None) -> pd.DataFrame:
        files = sorted(self.root.rglob("*.dat"))
        if max_files is not None:
            files = files[:max_files]
        frames = []
        for file in files:
            site_id = self._site_of(file)
            if site_id is None:
                continue
            frame = read_sonic_file(
                file,
                site_id=site_id,
                stations=self.config.site_registry,
                timezone_name=self.timezone,
            )
            if not frame.empty:
                frames.append(frame)
        return ensure_canonical_columns(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())


class FluxTowerLoader:
    def __init__(self, config: ProjectConfig, site_id: str = "Y3301"):
        self.config = config
        source = config.sources.get("flux", {})
        self.root = resolve_path(config.root, source.get("path", ""))
        self.timezone = source.get("timezone", "Asia/Shanghai")
        self.site_id = site_id

    def load(self, max_files: int | None = None) -> pd.DataFrame:
        files = sorted(self.root.rglob("*flux*.dat"))
        if max_files is not None:
            files = files[:max_files]
        frames = [
            read_flux_file(file, site_id=self.site_id, stations=self.config.site_registry, timezone_name=self.timezone)
            for file in files
        ]
        frames = [frame for frame in frames if not frame.empty]
        return ensure_canonical_columns(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
