from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    root: Path
    experiment: Mapping[str, Any]
    stations: Mapping[str, Any]
    variables: Mapping[str, Any]
    instrument_sites: Mapping[str, Any] = field(default_factory=dict)

    @property
    def time_range(self) -> Mapping[str, Any]:
        return self.experiment.get("time_range", {})

    @property
    def sources(self) -> Mapping[str, Any]:
        return self.experiment.get("sources", {})

    @property
    def site_registry(self) -> Mapping[str, Any]:
        """Stations plus instrument-only sites, for coordinate lookup.

        Profilers and flux towers sit at points that are not AWS stations, so loaders
        need somewhere to resolve their lat/lon. Station entries win on key collision.
        """
        merged = dict(self.instrument_sites)
        merged.update(self.stations)
        return merged


def read_yaml(path: str | Path) -> Mapping[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_project_config(
    experiment_path: str | Path = "configs/liupan_les256_48h.yaml",
    station_path: str | Path = "data_registry/station_metadata.yaml",
    variable_path: str | Path = "data_registry/variable_mapping.yaml",
    root: str | Path | None = None,
) -> ProjectConfig:
    project_root = Path(root or ".").resolve()
    experiment = read_yaml(project_root / experiment_path)
    registry = read_yaml(project_root / station_path)
    stations = registry.get("stations", {})
    instrument_sites = registry.get("instrument_sites", {})
    variables = read_yaml(project_root / variable_path).get("variables", {})
    return ProjectConfig(project_root, experiment, stations, variables, instrument_sites)


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (root / path).resolve()
