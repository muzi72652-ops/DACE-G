from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import pandas as pd

from fusion_project.canonical import (
    QC_ERROR,
    QC_FILLED,
    QC_GOOD,
    QC_SUSPECT,
    ensure_canonical_columns,
)


@dataclass(frozen=True)
class VariableRule:
    min_value: float | None = None
    max_value: float | None = None
    max_step: float | None = None
    persistence_count: int = 6


DEFAULT_RULES = {
    "temperature": VariableRule(-80.0, 60.0, 12.0, 6),
    "relative_humidity": VariableRule(0.0, 100.0, 35.0, 6),
    "station_pressure": VariableRule(400.0, 1100.0, 15.0, 6),
    "pressure": VariableRule(400.0, 1100.0, 15.0, 6),
    "wind_speed": VariableRule(0.0, 75.0, 25.0, 6),
    "wind_speed_10min_avg": VariableRule(0.0, 75.0, 25.0, 6),
    "wind_direction": VariableRule(0.0, 360.0, None, 12),
    "vertical_velocity": VariableRule(-20.0, 20.0, 10.0, 6),
    "precipitation": VariableRule(0.0, 300.0, 100.0, 12),
}


@dataclass
class QualityController:
    rules: Mapping[str, VariableRule] = field(default_factory=lambda: DEFAULT_RULES)

    @classmethod
    def default(cls) -> "QualityController":
        return cls()

    @classmethod
    def from_variable_registry(cls, variables: Mapping[str, Mapping]) -> "QualityController":
        rules = dict(DEFAULT_RULES)
        for name, spec in variables.items():
            qc = spec.get("qc", {}) if isinstance(spec, Mapping) else {}
            rules[name] = VariableRule(
                min_value=qc.get("min", rules.get(name, VariableRule()).min_value),
                max_value=qc.get("max", rules.get(name, VariableRule()).max_value),
                max_step=qc.get("max_step", rules.get(name, VariableRule()).max_step),
                persistence_count=qc.get(
                    "persistence_count",
                    rules.get(name, VariableRule()).persistence_count,
                ),
            )
        return cls(rules)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        checked = ensure_canonical_columns(df)
        checked["qc_flag"] = QC_GOOD
        checked["qc_score"] = 1.0
        checked["qc_reason"] = ""

        self._flag_missing(checked)
        self._flag_physical_ranges(checked)
        self._flag_temporal_spikes(checked)
        self._flag_persistence(checked)
        return checked

    def _append_reason(self, df: pd.DataFrame, mask: pd.Series, reason: str) -> None:
        current = df.loc[mask, "qc_reason"].fillna("").astype(str)
        df.loc[mask, "qc_reason"] = current.apply(lambda text: reason if not text else f"{text};{reason}")

    def _mark(self, df: pd.DataFrame, mask: pd.Series, flag: int, score: float, reason: str) -> None:
        if not mask.any():
            return
        can_update = mask & (df["qc_flag"] != QC_ERROR)
        if flag == QC_ERROR:
            can_update = mask
        df.loc[can_update, "qc_flag"] = flag
        df.loc[can_update, "qc_score"] = score
        self._append_reason(df, can_update, reason)

    def _flag_missing(self, df: pd.DataFrame) -> None:
        missing = df["time_bjt"].isna() | df["value"].isna() | df["variable"].isna()
        self._mark(df, missing, QC_FILLED, 0.0, "missing_or_unparseable")

    def _flag_physical_ranges(self, df: pd.DataFrame) -> None:
        for variable, rule in self.rules.items():
            mask = df["variable"].eq(variable) & df["value"].notna()
            if rule.min_value is not None:
                self._mark(df, mask & (df["value"] < rule.min_value), QC_ERROR, 0.0, "physical_range")
            if rule.max_value is not None:
                self._mark(df, mask & (df["value"] > rule.max_value), QC_ERROR, 0.0, "physical_range")

    def _flag_temporal_spikes(self, df: pd.DataFrame) -> None:
        sortable = df.sort_values(["source", "site_id", "variable", "height_agl", "time_bjt"])
        for variable, rule in self.rules.items():
            if rule.max_step is None:
                continue
            subset = sortable[sortable["variable"].eq(variable)]
            if subset.empty:
                continue
            diffs = subset.groupby(["source", "site_id", "variable", "height_agl"], dropna=False)["value"].diff().abs()
            spike_index = diffs[diffs > rule.max_step].index
            self._mark(df, df.index.isin(spike_index), QC_SUSPECT, 0.5, "temporal_spike")

    def _flag_persistence(self, df: pd.DataFrame) -> None:
        sortable = df.sort_values(["source", "site_id", "variable", "height_agl", "time_bjt"])
        suspect = []
        for key, group in sortable.groupby(["source", "site_id", "variable", "height_agl"], dropna=False):
            variable = key[2]
            rule = self.rules.get(variable)
            if rule is None or len(group) < rule.persistence_count:
                continue
            run_id = group["value"].ne(group["value"].shift()).cumsum()
            run_size = group.groupby(run_id)["value"].transform("size")
            suspect.extend(group.index[(run_size >= rule.persistence_count) & group["value"].notna()].tolist())
        self._mark(df, df.index.isin(suspect), QC_SUSPECT, 0.6, "persistence")
