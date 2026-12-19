"""DACE-G evaluator (W7): one callable that runs the deployment-aware, leakage-controlled
evaluation and risk-based gating protocol end to end.

This wraps the three protocol stages into a single object with a *fixed* search space and an
explicit data-split manifest, so the evaluation is reproducible and auditable:

  W1  feature contract  -- which predictors are deployment-available under target tau
  W2  factorial evaluation + estimands -- nested LOSO gain (G_cond) with paired-RMSE CIs,
      the 2x2 spatial/selection ablation, per-station and block-length breakdowns
  W3  risk-based gating -- BY/BH-controlled enable decisions on G_cond

The point estimate, its interval and every gating decision are produced by the same code
that the paper and the W4 synthetic validation use; nothing here re-derives a simplified
version. See docs/evaluator_README.md for usage and the W4 reproduction manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from fusion_project.cross_validation import (
    _candidate_combos,
    _combo_label,
    block_length_sensitivity_table,
    build_cv_ablation,
    nested_loso_predictions,
    per_station_nested_metrics,
    phase_subset_metrics,
    summarise_nested_loso,
)
from fusion_project.gating import GatingConfig, enable_summary, risk_based_gate
from fusion_project.station_fusion import (
    DEFAULT_DEPLOYMENT_TARGET,
    DEPLOYMENT_TARGETS,
    build_feature_contract_frame,
)

DEFAULT_MODEL_TYPES = ("random_forest", "mean", "passthrough")


@dataclass(frozen=True)
class EvaluatorConfig:
    """Frozen evaluation configuration -- the search space and gating are fixed up front."""
    model_types: tuple[str, ...] = DEFAULT_MODEL_TYPES
    deployment_target: str = DEFAULT_DEPLOYMENT_TARGET
    snap_minutes: float | None = None
    n_boot: int = 1000
    gating: GatingConfig = field(default_factory=GatingConfig)
    phases: tuple[dict, ...] = ()
    min_phase_samples: int = 50
    block_sensitivity_n_boot: int = 500

    def __post_init__(self):
        if self.deployment_target not in DEPLOYMENT_TARGETS:
            raise ValueError(
                f"Unknown deployment_target {self.deployment_target!r}; expected one of {DEPLOYMENT_TARGETS}"
            )


@dataclass
class EvaluatorResult:
    feature_contract: pd.DataFrame
    nested_summary: pd.DataFrame
    per_station: pd.DataFrame
    ablation: pd.DataFrame
    block_sensitivity: pd.DataFrame
    phase_subsets: pd.DataFrame
    gating_decisions: pd.DataFrame
    predictions: pd.DataFrame
    manifest: dict

    def as_dict(self) -> dict:
        return {
            "feature_contract": self.feature_contract,
            "nested_summary": self.nested_summary,
            "per_station": self.per_station,
            "ablation": self.ablation,
            "block_sensitivity": self.block_sensitivity,
            "phase_subsets": self.phase_subsets,
            "gating_decisions": self.gating_decisions,
            "manifest": self.manifest,
        }


class DACEGEvaluator:
    """Callable DACE-G protocol evaluator with a fixed, inspectable search space."""

    def __init__(self, config: EvaluatorConfig | None = None):
        self.config = config or EvaluatorConfig()

    # -- reproducibility surface -------------------------------------------------
    def search_space(self) -> pd.DataFrame:
        """The fixed (model, feature-set) candidate list the inner selection ranges over."""
        combos = _candidate_combos(list(self.config.model_types))
        return pd.DataFrame(
            [{"model_type": m, "feature_set": fs, "label": _combo_label(m, fs)} for m, fs in combos]
        )

    def data_split_manifest(self, sites) -> pd.DataFrame:
        """Leave-one-station-out split listing: each station is the held-out fold exactly once,
        trained on all the others -- the honest reference for deployment target new_station."""
        site_list = sorted({str(s) for s in sites})
        rows = []
        for i, held in enumerate(site_list):
            train = [s for s in site_list if s != held]
            rows.append({
                "fold": i, "held_out_site": held,
                "train_sites": "|".join(train), "n_train_sites": len(train),
            })
        return pd.DataFrame(rows, columns=["fold", "held_out_site", "train_sites", "n_train_sites"])

    def manifest(self, sites) -> dict:
        cfg = self.config
        return {
            "deployment_target": cfg.deployment_target,
            "model_types": list(cfg.model_types),
            "search_space": self.search_space().to_dict(orient="records"),
            "data_splits": self.data_split_manifest(sites).to_dict(orient="records"),
            "n_boot": cfg.n_boot,
            "snap_minutes": cfg.snap_minutes,
            "gating": {
                "delta": cfg.gating.delta, "alpha": cfg.gating.alpha, "method": cfg.gating.method,
                "n_boot": cfg.gating.n_boot, "random_state": cfg.gating.random_state,
            },
            "phases": list(cfg.phases),
            "min_phase_samples": cfg.min_phase_samples,
        }

    # -- the protocol ------------------------------------------------------------
    def evaluate(
        self,
        canonical_data: pd.DataFrame,
        *,
        target_variables: list[str],
        sites: list[str],
        station_features: pd.DataFrame | None = None,
    ) -> EvaluatorResult:
        cfg = self.config
        contract = build_feature_contract_frame(
            canonical_data, target_variables, station_features=station_features,
            snap_minutes=cfg.snap_minutes, active_target=cfg.deployment_target,
        )
        predictions = nested_loso_predictions(
            canonical_data, target_variables=target_variables, sites=sites,
            model_types=list(cfg.model_types), station_features=station_features,
            snap_minutes=cfg.snap_minutes,
        )
        summary = summarise_nested_loso(predictions, n_boot=cfg.n_boot)
        per_station = per_station_nested_metrics(
            predictions, expected_sites={v: sorted(str(s) for s in sites) for v in target_variables}
        )
        ablation = build_cv_ablation(
            canonical_data, target_variables=target_variables, sites=sites,
            model_types=list(cfg.model_types), station_features=station_features,
            snap_minutes=cfg.snap_minutes,
        )
        block_sensitivity = block_length_sensitivity_table(
            predictions, n_boot=cfg.block_sensitivity_n_boot
        )
        phase_subsets = phase_subset_metrics(
            predictions, phases=list(cfg.phases), min_samples=cfg.min_phase_samples
        )
        gating_decisions = risk_based_gate(predictions, config=cfg.gating)

        manifest = self.manifest(sites)
        manifest["enable_summary"] = enable_summary(gating_decisions)
        return EvaluatorResult(
            feature_contract=contract, nested_summary=summary, per_station=per_station,
            ablation=ablation, block_sensitivity=block_sensitivity, phase_subsets=phase_subsets,
            gating_decisions=gating_decisions, predictions=predictions, manifest=manifest,
        )
