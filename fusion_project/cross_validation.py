"""Nested leave-one-station-out cross-validation with block-bootstrap intervals.

Two problems this exists to fix.

*Selection bias.* ``station_fusion.run_station_model_suite`` picks the model with the
lowest RMSE on the validation stations and then reports that same RMSE as the result.
``stability_validation`` repeats the mistake inside each fold, choosing the best model on
the very fold it is scoring. Taking the minimum of several candidates and reporting the
minimum is optimistic by construction. Here model choice happens in an inner loop over
training stations only, so the held-out station never influences which model it scores.

*Overstated confidence.* With five stations and strongly autocorrelated series, an
ordinary standard error implies far more precision than the data support. Intervals come
from a moving block bootstrap, and station-level spread is reported separately because
with five sites the between-station variation usually dominates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fusion_project.evaluation import regression_metrics
from fusion_project.features import build_station_residual_table
from fusion_project.fusion import ResidualFusionModel
from fusion_project.station_fusion import feature_columns

DEFAULT_MODEL_TYPES = ["random_forest", "mean", "passthrough"]

# The minimal set uses coordinates and model terrain height. The full set uses
# deployment-available numeric predictors. This choice is made within each training
# fold; neither station identifiers nor observation-derived columns are predictors.
BASIC_FEATURES = ["lat", "lon", "terrain_height"]  # §三.2：用格点地形高，不用站点实测 elev
PHYSICS_CONTEXT_FEATURES = [
    "wrf_les_temperature",
    "wrf_les_station_pressure",
    "wrf_les_specific_humidity",
]


def _feature_set_columns(table: pd.DataFrame, feature_set) -> list[str]:
    if isinstance(feature_set, (tuple, frozenset)):
        # Explicit subsets must obey the same source contract as the full set.
        allowed = set(feature_columns(table))
        invalid = [c for c in feature_set if c not in allowed]
        if invalid:
            raise ValueError(f"Unavailable or disallowed predictor columns: {invalid}")
        cols = list(feature_set)
    elif feature_set == "minimal":
        cols = [c for c in BASIC_FEATURES if c in table.columns]
    elif feature_set == "full":
        cols = feature_columns(table)
    else:
        raise ValueError(f"Unknown feature set: {feature_set!r}")
    if not cols:
        raise ValueError("No deployment-available predictors; check the input feature schema")
    return cols


def _budget_feature_sets(table: pd.DataFrame, tuning_budget: int | None, *, seed: int = 0) -> list:
    """Extra candidate feature subsets so ``tuning_budget`` genuinely widens the inner search
    (a larger search budget = more candidate configurations = more selection surface). Returns
    up to ``tuning_budget - 2`` deterministic random subsets of the deployable columns, on top
    of the always-present 'full' and 'minimal' sets. ``None``/<=2 keeps the current two-set
    behaviour, so real-data runs (which never pass a budget) are unchanged."""
    if not tuning_budget or tuning_budget <= 2:
        return []
    pool = feature_columns(table)
    if len(pool) < 2:
        return []
    rng = np.random.default_rng(seed)
    subsets, seen = [], {"full", "minimal"}
    for _ in range(int(tuning_budget) - 2):
        k = int(rng.integers(1, len(pool) + 1))
        subset = tuple(sorted(rng.choice(pool, size=k, replace=False).tolist()))
        key = "|".join(subset)
        if key not in seen:
            seen.add(key)
            subsets.append(subset)
    return subsets


def _candidate_combos(model_types: list[str]) -> list[tuple[str, str]]:
    """(model, feature-set) candidates. The feature choice only bites for the random forest;
    mean and passthrough ignore predictors, so each appears once."""
    combos: list[tuple[str, str]] = []
    for model_type in model_types:
        if model_type == "random_forest":
            combos.append((model_type, "full"))
            combos.append((model_type, "minimal"))
        else:
            combos.append((model_type, "full"))
    return combos


def _combo_label(model_type: str, feature_set) -> str:
    if model_type != "random_forest":
        return model_type
    if isinstance(feature_set, (tuple, frozenset)):
        return f"random_forest[subset{len(feature_set)}]"
    return f"random_forest[{feature_set}]"


def _fit_predict(table, train_sites, test_sites, variable, model_type, feature_set="full", *, rf_n_jobs: int = -1,
                 physics_lambda: float = 0.1, random_state: int = 42, physics_epochs: int = 200):
    train = table[table["site_id"].isin(train_sites)].dropna(subset=["obs_value", "wrf_value"])
    test = table[table["site_id"].isin(test_sites)].dropna(subset=["obs_value", "wrf_value"])
    if train.empty or test.empty:
        return None

    columns = _feature_set_columns(table, feature_set)
    if model_type.startswith("physics_informed_mlp"):
        # The pilot receives explicit WRF thermodynamic state variables in addition
        # to the deployment-available predictors.  These context fields are marked
        # ``physics_context`` in the feature contract and are never selected by the
        # frozen RF/mean/passthrough candidate pool.
        columns = list(dict.fromkeys(columns + [c for c in PHYSICS_CONTEXT_FEATURES if c in table.columns]))
    model = ResidualFusionModel(variable, model_type=model_type, n_jobs=rf_n_jobs,
                                physics_lambda=physics_lambda, physics_epochs=physics_epochs,
                                random_state=random_state)
    model.fit(train[columns], train["obs_value"], train["wrf_value"], sample_weight=train.get("qc_weight"))
    predicted = model.predict(test[columns], test["wrf_value"])

    result = test[["time_bjt", "site_id", "obs_value", "wrf_value"]].reset_index(drop=True)
    result["fusion_value"] = predicted["fusion_value"].values
    result["model_type"] = model_type
    if model_type.startswith("physics_informed_mlp"):
        result["training_backend"] = model.model._backend_
        result["training_optimizer"] = model.model.optimizer_name_
        result["training_feature_count"] = len(columns)
    return result


def _inner_select_combo(table, train_sites, variable, combos, *, rf_n_jobs: int = -1,
                        physics_lambda: float = 0.1, random_state: int = 42, physics_epochs: int = 200):
    """Choose (model, feature-set) using only the training stations, by leave-one-out.

    The outer held-out station takes no part -- and now neither the model nor the feature
    set is chosen with any knowledge of it, closing the leak documented above.
    """
    scores: dict[tuple[str, str], list[float]] = {combo: [] for combo in combos}
    for inner_site in train_sites:
        inner_train = [site for site in train_sites if site != inner_site]
        if not inner_train:
            continue
        for combo in combos:
            prediction = _fit_predict(table, inner_train, [inner_site], variable, combo[0], combo[1],
                                      rf_n_jobs=rf_n_jobs, physics_lambda=physics_lambda,
                                      random_state=random_state, physics_epochs=physics_epochs)
            if prediction is None or prediction.empty:
                continue
            error = prediction["fusion_value"] - prediction["obs_value"]
            scores[combo].append(float(np.sqrt(np.nanmean(error**2))))

    averaged = {combo: float(np.mean(values)) for combo, values in scores.items() if values}
    if not averaged:
        return combos[0]
    return min(averaged, key=averaged.get)


def nested_loso_predictions(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    tuning_budget: int | None = None,
    rf_n_jobs: int = -1,
    physics_lambda: float = 0.1,
    random_state: int = 42,
    physics_epochs: int = 200,
) -> pd.DataFrame:
    """Out-of-sample predictions for every station, with nested model selection.

    ``tuning_budget`` (optional) widens the inner search with extra candidate feature subsets,
    so a larger search budget genuinely increases the selection surface (W4). ``None`` keeps the
    current model/feature-set candidates, so real-data runs are unchanged. ``rf_n_jobs`` sets the
    random-forest thread count (default -1 = all cores; W4 passes 1 so outer-loop parallelism
    does not oversubscribe via inner tree parallelism)."""
    base_combos = _candidate_combos(list(model_types or DEFAULT_MODEL_TYPES))
    site_list = sorted({str(site) for site in sites})
    frames = []

    for variable in target_variables:
        table = build_station_residual_table(
            canonical_data, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if table.empty:
            continue
        table = table.copy()
        table["site_id"] = table["site_id"].astype(str)
        available = [site for site in site_list if site in set(table["site_id"])]
        if len(available) < 3:
            # Nested selection needs at least one inner split inside the training set.
            continue
        combos = base_combos + [("random_forest", fs)
                                for fs in _budget_feature_sets(table, tuning_budget)]

        for held_out in available:
            train_sites = [site for site in available if site != held_out]
            model_type, feature_set = _inner_select_combo(
                table, train_sites, variable, combos, rf_n_jobs=rf_n_jobs,
                physics_lambda=physics_lambda, random_state=random_state,
                physics_epochs=physics_epochs,
            )
            prediction = _fit_predict(
                table, train_sites, [held_out], variable, model_type, feature_set,
                rf_n_jobs=rf_n_jobs, physics_lambda=physics_lambda,
                random_state=random_state, physics_epochs=physics_epochs,
            )
            if prediction is None or prediction.empty:
                continue
            prediction["target_variable"] = variable
            prediction["held_out_site"] = held_out
            prediction["selected_model"] = _combo_label(model_type, feature_set)
            frames.append(prediction)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fit_predict_external(train_table, test_table, train_sites, held_out, variable, model_type, feature_set, *, rf_n_jobs: int = -1):
    """Fit the (model, feature-set) on ``train_table`` train stations, then predict the
    held-out station's rows in a SEPARATE ``test_table``. Used by the W4 conditional-
    performance oracle: it evaluates the TRUE skill of the D_r-fitted models on an independent
    large test sequence, so the framework's time-block CI can be scored for coverage of that
    true conditional performance."""
    train = train_table[train_table["site_id"].isin(train_sites)].dropna(subset=["obs_value", "wrf_value"])
    test = test_table[test_table["site_id"] == held_out].dropna(subset=["obs_value", "wrf_value"])
    if train.empty or test.empty:
        return None
    columns = _feature_set_columns(train_table, feature_set)
    columns = [c for c in columns if c in train.columns and c in test.columns] or ["wrf_value"]
    model = ResidualFusionModel(variable, model_type=model_type, n_jobs=rf_n_jobs)
    model.fit(train[columns], train["obs_value"], train["wrf_value"], sample_weight=train.get("qc_weight"))
    predicted = model.predict(test[columns], test["wrf_value"])
    result = test[["time_bjt", "site_id", "obs_value", "wrf_value"]].reset_index(drop=True)
    result["fusion_value"] = predicted["fusion_value"].values
    result["held_out_site"] = held_out
    result["target_variable"] = variable
    return result


def loso_external_test_predictions(
    train_canonical: pd.DataFrame,
    test_canonical: pd.DataFrame,
    *,
    target_variables: list[str],
    sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    tuning_budget: int | None = None,
    rf_n_jobs: int = -1,
) -> pd.DataFrame:
    """Fit the nested-LOSO procedure on ``train_canonical`` (the finite sample D_r) and apply
    each held-out station's fitted model to that station's rows in ``test_canonical`` (a large
    independent sample T_r). Inner model/feature selection uses ONLY the training sample.

    Returns pooled out-of-sample predictions on the external test. The paired RMSE difference of
    these predictions is the TRUE conditional performance of the D_r-fitted procedure -- the
    fixed target the framework's D_r time-block CI should cover (W4 correction, Codex req. 1).
    ``tuning_budget`` matches the search budget used in ``nested_loso_predictions``."""
    base_combos = _candidate_combos(list(model_types or DEFAULT_MODEL_TYPES))
    site_list = sorted({str(s) for s in sites})
    frames = []
    for variable in target_variables:
        train_tbl = build_station_residual_table(
            train_canonical, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        test_tbl = build_station_residual_table(
            test_canonical, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if train_tbl.empty or test_tbl.empty:
            continue
        train_tbl = train_tbl.copy(); train_tbl["site_id"] = train_tbl["site_id"].astype(str)
        test_tbl = test_tbl.copy(); test_tbl["site_id"] = test_tbl["site_id"].astype(str)
        available = [s for s in site_list
                     if s in set(train_tbl["site_id"]) and s in set(test_tbl["site_id"])]
        if len(available) < 3:
            continue
        combos = base_combos + [("random_forest", fs)
                                for fs in _budget_feature_sets(train_tbl, tuning_budget)]
        for held_out in available:
            train_sites = [s for s in available if s != held_out]
            model_type, feature_set = _inner_select_combo(train_tbl, train_sites, variable, combos, rf_n_jobs=rf_n_jobs)
            pred = _fit_predict_external(train_tbl, test_tbl, train_sites, held_out, variable, model_type, feature_set, rf_n_jobs=rf_n_jobs)
            if pred is not None and not pred.empty:
                pred["selected_model"] = _combo_label(model_type, feature_set)
                frames.append(pred)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def moving_block_bootstrap_ci(
    errors,
    *,
    statistic: str = "rmse",
    block_size: int | None = None,
    n_boot: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Confidence interval that respects serial correlation.

    Resampling individual time steps would treat a 6-minute series as if every step were
    independent and produce intervals several times too narrow. Blocks preserve the local
    correlation structure; the default block length follows the usual n**(1/3) rule.
    """
    values = pd.Series(errors, dtype=float).dropna().to_numpy()
    n = len(values)
    if n < 4:
        return (float("nan"), float("nan"))
    if block_size is None:
        block_size = max(1, int(round(n ** (1.0 / 3.0))))
    block_size = min(block_size, n)

    def _statistic(sample: np.ndarray) -> float:
        if statistic == "rmse":
            return float(np.sqrt(np.mean(sample**2)))
        if statistic == "mae":
            return float(np.mean(np.abs(sample)))
        return float(np.mean(sample))

    rng = np.random.default_rng(random_state)
    n_blocks = int(np.ceil(n / block_size))
    starts_max = n - block_size + 1
    estimates = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        starts = rng.integers(0, starts_max, size=n_blocks)
        sample = np.concatenate([values[start : start + block_size] for start in starts])[:n]
        estimates[index] = _statistic(sample)

    alpha = (1.0 - confidence) / 2.0
    return (float(np.quantile(estimates, alpha)), float(np.quantile(estimates, 1.0 - alpha)))


# --------------------------------------------------------------------------- #
# Paired, within-station uncertainty (Issue 2 remediation).
#
# 旧做法只对融合误差做 bootstrap 得到融合 RMSE 区间，再与 WRF 的一个点值比较——这不是 WRF 与融合
# 之间"配对技巧差"的置信区间，不能当显著性；且先跨站拼接再抽块会跨站取连续块，破坏时间块含义。
# 这里：(a) 直接对配对技巧增益 gain=(RMSE_wrf-RMSE_fus)/RMSE_wrf 做 bootstrap；(b) 每个站保持
# 独立时间序列、块只在站内抽取；(c) 单独用"重采样站点(整群 bootstrap)"刻画站点抽样不确定性，与
# 时间不确定性分开;(d) 报告块长与块长敏感性。
# --------------------------------------------------------------------------- #
def _rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(x**2))) if len(x) else float("nan")


def _station_error_series(group: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    out = []
    for _, g in group.groupby("held_out_site", dropna=False):
        g = g.sort_values("time_bjt")
        we = (g["wrf_value"] - g["obs_value"]).to_numpy(dtype=float)
        fe = (g["fusion_value"] - g["obs_value"]).to_numpy(dtype=float)
        if len(we):
            out.append((we, fe))
    return out


def synchronized_error_matrix(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Align the paired errors on a COMMON time axis: rows = unique times, cols = stations.

    Returns (we_mat, fe_mat) of shape (n_times, n_stations), NaN where a station has no record
    at a time. Resampling whole ROWS (times) keeps every station's error at a resampled time
    together, so the cross-station common weather process is preserved -- unlike per-station
    independent block resampling, which pretends stations vary independently and yields
    temporal intervals that are too narrow (Codex req. 2)."""
    g = group.copy()
    g["_we"] = g["wrf_value"] - g["obs_value"]
    g["_fe"] = g["fusion_value"] - g["obs_value"]
    we = g.pivot_table(index="time_bjt", columns="held_out_site", values="_we", aggfunc="mean").sort_index()
    fe = g.pivot_table(index="time_bjt", columns="held_out_site", values="_fe", aggfunc="mean").reindex(
        index=we.index, columns=we.columns)
    return we.to_numpy(dtype=float), fe.to_numpy(dtype=float)


def paired_skill_ci(group, *, n_boot=1000, confidence=0.95, block_size=None, random_state=42):
    """Bootstrap CI for the paired skill gain, resampling CROSS-STATION SYNCHRONISED time blocks.

    Errors are aligned to a common time axis; blocks of consecutive times are resampled and all
    stations present at each resampled time are included together, so the shared weather process
    across stations is preserved (per-station independent blocks understate this and give too-narrow
    intervals). Returns gain_lo/gain_hi (relative %), diff_lo/diff_hi (RMSE_wrf-RMSE_fus, native
    units) and the block_size. Stations are held fixed (temporal uncertainty only)."""
    we_mat, fe_mat = synchronized_error_matrix(group)
    n_t = we_mat.shape[0]
    if n_t < 2:
        return {"gain_lo": np.nan, "gain_hi": np.nan, "diff_lo": np.nan, "diff_hi": np.nan, "block_size": None}
    if block_size is None:
        block_size = max(1, int(round(n_t ** (1.0 / 3.0))))
    block_size = min(block_size, n_t)
    n_blocks = int(np.ceil(n_t / block_size))
    starts_max = max(1, n_t - block_size + 1)
    rng = np.random.default_rng(random_state)
    gains = np.empty(n_boot); diffs = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max, size=n_blocks)
        rows = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n_t]
        rows = rows[rows < n_t]
        we_s = we_mat[rows].ravel(); fe_s = fe_mat[rows].ravel()
        mask = ~np.isnan(we_s) & ~np.isnan(fe_s)
        rw, rf = _rmse(we_s[mask]), _rmse(fe_s[mask])
        gains[b] = (rw - rf) / rw * 100.0 if rw else np.nan
        diffs[b] = rw - rf
    a = (1.0 - confidence) / 2.0
    return {"gain_lo": float(np.nanquantile(gains, a)), "gain_hi": float(np.nanquantile(gains, 1 - a)),
            "diff_lo": float(np.nanquantile(diffs, a)), "diff_hi": float(np.nanquantile(diffs, 1 - a)),
            "block_size": int(block_size)}


def station_cluster_ci(group, *, n_boot=1000, confidence=0.95, random_state=7):
    """station_resampling_uncertainty: resample the held-out stations with replacement
    (cluster bootstrap) and recompute the pooled skill gain. Wide by design with few sites.

    This is a DESCRIPTIVE interval for "how much would the gain wobble if we resampled THESE
    stations" — it is NOT an estimate of the new-station population gain (8 spatially
    correlated stations cannot support unconditional population inference; that is what the
    W4 synthetic protocol is for) and is NEVER used for p-values or gating (W3)."""
    clusters = [g for _, g in group.groupby("held_out_site", dropna=False)]
    m = len(clusters)
    if m < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(random_state)
    gains = np.empty(n_boot)
    for b in range(n_boot):
        sub = pd.concat([clusters[i] for i in rng.integers(0, m, size=m)], ignore_index=True)
        we = (sub["wrf_value"] - sub["obs_value"]).to_numpy(dtype=float)
        fe = (sub["fusion_value"] - sub["obs_value"]).to_numpy(dtype=float)
        rw = _rmse(we)
        gains[b] = (rw - _rmse(fe)) / rw * 100.0 if rw else np.nan
    a = (1.0 - confidence) / 2.0
    return (float(np.nanquantile(gains, a)), float(np.nanquantile(gains, 1 - a)))


def block_length_sensitivity(group, *, block_sizes=None, n_boot=500, confidence=0.95):
    """Gain CI at several within-station block lengths, to show robustness to the choice."""
    stations = _station_error_series(group)
    if not stations:
        return {}
    total_n = sum(len(we) for we, _ in stations)
    base = max(1, int(round(total_n ** (1.0 / 3.0))))
    if block_sizes is None:
        block_sizes = sorted({max(1, base // 2), base, base * 2})
    return {bs: paired_skill_ci(group, n_boot=n_boot, confidence=confidence, block_size=bs)
            for bs in block_sizes}


def summarise_nested_loso(
    predictions: pd.DataFrame,
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Pool the out-of-sample folds into one honest score per variable."""
    columns = [
        "target_variable", "sample_count", "station_count", "selected_models",
        "wrf_rmse", "fusion_rmse", "fusion_rmse_lo", "fusion_rmse_hi",
        # --- G_cond: conditional gain on the CURRENT station network and the FIXED algorithm
        # config (seeds fixed; only within-station time-block bootstrap on the generated outer
        # predictions). This is the testable / gateable estimand (W3). Primary metric is the
        # paired ABSOLUTE RMSE difference (native units); the relative % is secondary. ---
        "rmse_diff_cond", "rmse_diff_cond_lo", "rmse_diff_cond_hi", "block_size",
        "gain_cond_pct", "gain_temporal_lo", "gain_temporal_hi",
        # --- station_resampling_uncertainty: a DESCRIPTIVE interval from resampling the current
        # stations (cluster bootstrap). It is NOT a point estimate for the new-station
        # population and is NOT used for p-values or gating -- reported for context only. ---
        "station_resampling_lo", "station_resampling_hi",
        # legacy aliases kept for the per-variable figures (same values as the *_cond fields).
        "skill_gain_pct", "rmse_diff", "rmse_diff_lo", "rmse_diff_hi",
        "wrf_bias", "fusion_bias", "fusion_bias_lo", "fusion_bias_hi",
        "wrf_mae", "fusion_mae", "wrf_r2", "fusion_r2",
        "rmse_improvement_pct", "station_rmse_spread", "beats_wrf_at_all_stations",
    ]
    if predictions.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for variable, group in predictions.groupby("target_variable", dropna=False):
        group = group.sort_values(["held_out_site", "time_bjt"])
        metrics = regression_metrics(group["obs_value"], group["wrf_value"], group["fusion_value"])
        fusion_error = (group["fusion_value"] - group["obs_value"]).to_numpy(dtype=float)

        # Retained for the per-variable figure only (NOT a significance test on its own).
        rmse_lo, rmse_hi = moving_block_bootstrap_ci(
            fusion_error, statistic="rmse", n_boot=n_boot, confidence=confidence
        )
        bias_lo, bias_hi = moving_block_bootstrap_ci(
            fusion_error, statistic="bias", n_boot=n_boot, confidence=confidence
        )
        # G_cond uncertainty: paired within-station time-block bootstrap (temporal). The
        # station cluster interval is only the descriptive station_resampling_uncertainty.
        paired = paired_skill_ci(group, n_boot=n_boot, confidence=confidence)
        stn_lo, stn_hi = station_cluster_ci(group, n_boot=n_boot, confidence=confidence)

        per_station = []
        for site, site_group in group.groupby("held_out_site", dropna=False):
            site_metrics = regression_metrics(
                site_group["obs_value"], site_group["wrf_value"], site_group["fusion_value"]
            )
            per_station.append((site, site_metrics["wrf_rmse"], site_metrics["fusion_rmse"]))

        station_rmses = [fusion for _, _, fusion in per_station]
        beats = all(fusion < wrf for _, wrf, fusion in per_station) if per_station else False

        rows.append(
            {
                "target_variable": variable,
                "sample_count": int(len(group)),
                "station_count": int(group["held_out_site"].nunique()),
                "selected_models": "/".join(sorted(set(group["selected_model"].astype(str)))),
                "wrf_rmse": metrics["wrf_rmse"],
                "fusion_rmse": metrics["fusion_rmse"],
                "fusion_rmse_lo": rmse_lo,
                "fusion_rmse_hi": rmse_hi,
                # G_cond primary (paired absolute RMSE difference, native units).
                "rmse_diff_cond": metrics["wrf_rmse"] - metrics["fusion_rmse"],
                "rmse_diff_cond_lo": paired["diff_lo"],
                "rmse_diff_cond_hi": paired["diff_hi"],
                "block_size": paired["block_size"],
                # G_cond secondary (relative %) with its temporal CI.
                "gain_cond_pct": (
                    (metrics["wrf_rmse"] - metrics["fusion_rmse"]) / metrics["wrf_rmse"] * 100.0
                    if metrics["wrf_rmse"] else np.nan
                ),
                "gain_temporal_lo": paired["gain_lo"],
                "gain_temporal_hi": paired["gain_hi"],
                # station_resampling_uncertainty (descriptive only; never gated).
                "station_resampling_lo": stn_lo,
                "station_resampling_hi": stn_hi,
                # legacy aliases (same values) for existing figures.
                "skill_gain_pct": (
                    (metrics["wrf_rmse"] - metrics["fusion_rmse"]) / metrics["wrf_rmse"] * 100.0
                    if metrics["wrf_rmse"] else np.nan
                ),
                "rmse_diff": metrics["wrf_rmse"] - metrics["fusion_rmse"],
                "rmse_diff_lo": paired["diff_lo"],
                "rmse_diff_hi": paired["diff_hi"],
                "wrf_bias": metrics["wrf_bias"],
                "fusion_bias": metrics["fusion_bias"],
                "fusion_bias_lo": bias_lo,
                "fusion_bias_hi": bias_hi,
                "wrf_mae": metrics["wrf_mae"],
                "fusion_mae": metrics["fusion_mae"],
                "wrf_r2": metrics["wrf_r2"],
                "fusion_r2": metrics["fusion_r2"],
                "rmse_improvement_pct": (
                    (metrics["wrf_rmse"] - metrics["fusion_rmse"]) / metrics["wrf_rmse"] * 100.0
                    if metrics["wrf_rmse"]
                    else np.nan
                ),
                "station_rmse_spread": float(np.std(station_rmses)) if station_rmses else np.nan,
                "beats_wrf_at_all_stations": beats,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def per_station_nested_metrics(
    predictions: pd.DataFrame,
    *,
    expected_sites: dict[str, list[str]] | list[str] | None = None,
) -> pd.DataFrame:
    """Fold-by-fold scores, so a single lucky station cannot hide behind the pooled mean.

    A6 identifiability: each returned row carries ``identifiability`` = "identified". If
    ``expected_sites`` names stations that were supposed to be scored but produced no
    comparable out-of-sample sample (e.g. no overlapping obs/WRF pairs on that fold), they
    are appended as ``identifiability`` = "unidentified" with NaN metrics — flagged, never
    silently reported as a 0% improvement. ``expected_sites`` may be a flat list (applied to
    every target variable) or a {variable: [sites]} mapping."""
    columns = ["target_variable", "held_out_site", "selected_model", "sample_count",
               "wrf_rmse", "fusion_rmse", "rmse_diff", "rmse_improvement_pct", "identifiability"]
    if predictions.empty and not expected_sites:
        return pd.DataFrame(columns=columns)

    rows = []
    seen: dict[str, set[str]] = {}
    variables = []
    if not predictions.empty:
        for (variable, site), group in predictions.groupby(["target_variable", "held_out_site"], dropna=False):
            metrics = regression_metrics(group["obs_value"], group["wrf_value"], group["fusion_value"])
            rows.append(
                {
                    "target_variable": variable,
                    "held_out_site": str(site),
                    "selected_model": "/".join(sorted(set(group["selected_model"].astype(str)))),
                    "sample_count": int(len(group)),
                    "wrf_rmse": metrics["wrf_rmse"],
                    "fusion_rmse": metrics["fusion_rmse"],
                    "rmse_diff": metrics["wrf_rmse"] - metrics["fusion_rmse"],
                    "rmse_improvement_pct": (
                        (metrics["wrf_rmse"] - metrics["fusion_rmse"]) / metrics["wrf_rmse"] * 100.0
                        if metrics["wrf_rmse"]
                        else np.nan
                    ),
                    "identifiability": "identified",
                }
            )
            seen.setdefault(str(variable), set()).add(str(site))
        variables = sorted(seen)

    if expected_sites:
        target_vars = variables or (list(expected_sites.keys()) if isinstance(expected_sites, dict) else [])
        for variable in target_vars:
            if isinstance(expected_sites, dict):
                want = [str(s) for s in expected_sites.get(variable, [])]
            else:
                want = [str(s) for s in expected_sites]
            for site in want:
                if site in seen.get(variable, set()):
                    continue
                rows.append(
                    {
                        "target_variable": variable,
                        "held_out_site": site,
                        "selected_model": "",
                        "sample_count": 0,
                        "wrf_rmse": np.nan,
                        "fusion_rmse": np.nan,
                        "rmse_diff": np.nan,
                        "rmse_improvement_pct": np.nan,
                        "identifiability": "unidentified",
                    }
                )
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------- #
# 2x2 orthogonal ablation (Issue 1 remediation).
#
# 旧 build_cv_ablation 把"LOSO+嵌套选择"与"随机k折+非嵌套选择"直接相减，混杂了空间划分与
# 选择偏差两种效应，却全归因空间泄漏。这里改为完整 2x2：
#   {LOSO, 随机k折} × {嵌套选择(不看被评分折), 非嵌套选择 non_nested(在被评分折上挑模型)}
# 分别报告空间效应、选择效应、交互效应。A3：selection 命名统一为 nested/non_nested。
# --------------------------------------------------------------------------- #
def _fit_predict_combo(table, train, test, variable, combo):
    """Fit one (model, feature-set) combo on train rows, predict test rows.
    Returns (prediction_array, rmse); (None, inf) if it cannot be fit."""
    if train.empty or test.empty:
        return None, np.inf
    columns = _feature_set_columns(table, combo[1])
    model = ResidualFusionModel(variable, model_type=combo[0])
    model.fit(train[columns], train["obs_value"], train["wrf_value"], sample_weight=train.get("qc_weight"))
    pred = model.predict(test[columns], test["wrf_value"])["fusion_value"].to_numpy()
    rmse = float(np.sqrt(np.nanmean((pred - test["obs_value"].to_numpy()) ** 2)))
    return pred, rmse


def _best_on_test(table, train, test, variable, combos):
    """Non-nested selection: pick the combo with lowest RMSE on the scored fold (leaky).

    "non_nested" (A3) is the honest name for what the literature loosely calls "test-fold
    selection": the model/feature choice is made with knowledge of the fold it is scored on.
    """
    best_pred, best = None, np.inf
    for combo in combos:
        pred, rmse = _fit_predict_combo(table, train, test, variable, combo)
        if pred is not None and rmse < best:
            best, best_pred = rmse, pred
    return best_pred


def _select_inner_kfold(table, train_rows, variable, combos, *, k=5, seed=0):
    """Honest inner selection on training rows only (inner random k-fold), never touching the
    outer test fold. The random-k-fold analogue of _inner_select_combo's inner LOSO."""
    n = len(train_rows)
    if n < max(k, 4):
        return combos[0]
    rng = np.random.default_rng(seed + 1)
    pos = np.arange(n)
    scores: dict[tuple[str, str], list[float]] = {c: [] for c in combos}
    for fold in np.array_split(rng.permutation(n), k):
        inner_test = train_rows.iloc[fold]
        inner_train = train_rows.iloc[np.setdiff1d(pos, fold)]
        for combo in combos:
            _, rmse = _fit_predict_combo(table, inner_train, inner_test, variable, combo)
            if rmse == rmse:
                scores[combo].append(rmse)
    averaged = {c: float(np.mean(v)) for c, v in scores.items() if v}
    return min(averaged, key=averaged.get) if averaged else combos[0]


def _cv_cell_predictions(table, variable, combos, *, split, selection, k=5, seed=0,
                         max_train_rows=None):
    """Pooled out-of-sample predictions for one 2x2 cell.

    split='loso' leaves one station out; split='kfold' is random k-fold over rows.
    selection='nested' chooses the combo without the scored fold; selection='non_nested'
    chooses it on the scored fold (the optimistic practice).

    A2 (nominal training-size matching): when ``max_train_rows`` is given, each k-fold
    training set is randomly subsampled down to that many rows (a fixed seed keeps it
    deterministic — A8). This equalises the *nominal* number of training rows between the
    k-fold and LOSO designs; it does NOT equalise effective sample size (time
    autocorrelation, station count and station overlap all still differ), so the spatial
    effect it isolates is a difference of evaluation designs, not a causal quantity."""
    frames = []
    if split == "loso":
        sites = sorted(table["site_id"].unique())
        if len(sites) < 3:
            return pd.DataFrame()
        for held_out in sites:
            train = table[table["site_id"] != held_out]
            test = table[table["site_id"] == held_out]
            if selection == "nested":
                combo = _inner_select_combo(table, [s for s in sites if s != held_out], variable, combos)
                pred, _ = _fit_predict_combo(table, train, test, variable, combo)
            else:
                pred = _best_on_test(table, train, test, variable, combos)
            if pred is None:
                continue
            row = test[["time_bjt", "site_id", "obs_value", "wrf_value"]].reset_index(drop=True)
            row["fusion_value"] = pred
            frames.append(row)
    else:
        if len(table) < max(k, 4):
            return pd.DataFrame()
        rng = np.random.default_rng(seed)
        subsample_rng = np.random.default_rng(seed + 101)
        for fold in np.array_split(rng.permutation(len(table)), k):
            test = table.iloc[fold]
            train = table.iloc[np.setdiff1d(np.arange(len(table)), fold)]
            if max_train_rows is not None and len(train) > int(max_train_rows):
                keep = subsample_rng.choice(len(train), size=int(max_train_rows), replace=False)
                train = train.iloc[np.sort(keep)]
            if selection == "nested":
                combo = _select_inner_kfold(table, train, variable, combos, k=k, seed=seed)
                pred, _ = _fit_predict_combo(table, train, test, variable, combo)
            else:
                pred = _best_on_test(table, train, test, variable, combos)
            if pred is None:
                continue
            row = test[["time_bjt", "site_id", "obs_value", "wrf_value"]].reset_index(drop=True)
            row["fusion_value"] = pred
            frames.append(row)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _improvement_pct(pred: pd.DataFrame) -> float:
    if pred is None or pred.empty:
        return float("nan")
    m = regression_metrics(pred["obs_value"], pred["wrf_value"], pred["fusion_value"])
    return (m["wrf_rmse"] - m["fusion_rmse"]) / m["wrf_rmse"] * 100.0 if m["wrf_rmse"] else float("nan")


def build_cv_ablation(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
    k: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Orthogonal 2x2 ablation: {LOSO, random k-fold} x {nested, non-nested selection}.

    Reports each cell's reported RMSE improvement and decomposes the total over-optimism into
    a spatial-split effect (LOSO->k-fold, selection held nested), a model-selection effect
    (nested->non-nested, split held LOSO) and their interaction. This replaces the earlier
    confounded design that attributed the whole gap to spatial leakage.

    A2: the k-fold training set is subsampled to the LOSO mean nominal row count so the
    spatial effect is not confounded by raw training-size. The design differences that
    remain (station overlap, effective sample size) are recorded, not controlled — the
    spatial effect is a difference of evaluation designs, not a causal effect. A6: cells
    with no comparable sample stay NaN and are flagged via ``identifiable`` (never coerced
    to 0)."""
    combos = _candidate_combos(list(model_types or DEFAULT_MODEL_TYPES))
    site_list = sorted({str(s) for s in sites})
    columns = [
        "target_variable",
        "loso_nested_improvement_pct", "loso_non_nested_improvement_pct",
        "kfold_nested_improvement_pct", "kfold_non_nested_improvement_pct",
        "selection_design_diff_pp", "split_design_diff_pp", "interaction_pp", "total_optimism_pp",
        # A6 identifiability: are all four cells estimable on comparable samples?
        "identifiable", "n_identified_cells",
        # A2 recorded design differences (NOT causal controls; see docstring).
        "train_rows_loso_mean", "train_rows_kfold_matched",
        "train_sites_loso", "train_sites_kfold",
        "test_site_in_train_loso", "test_site_in_train_kfold",
        "terrain_support_min", "terrain_support_max",
    ]
    rows = []
    for variable in target_variables:
        table = build_station_residual_table(
            canonical_data, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if table.empty:
            continue
        table = table.copy()
        table["site_id"] = table["site_id"].astype(str)
        table = table[table["site_id"].isin(site_list)].dropna(subset=["obs_value", "wrf_value"]).reset_index(drop=True)
        if table.empty:
            continue

        # A2: match the k-fold nominal training-row count to the LOSO mean, then subsample.
        sites_in = sorted(table["site_id"].unique())
        site_counts = table.groupby("site_id").size()
        total = int(len(table))
        loso_train_rows = [total - int(site_counts[s]) for s in sites_in]
        loso_mean_train = int(round(float(np.mean(loso_train_rows)))) if loso_train_rows else 0
        kfold_nominal_train = int(round(total * (k - 1) / k)) if total else 0
        matched_train = min(loso_mean_train, kfold_nominal_train) if loso_mean_train else None
        terrain = table["terrain_height"] if "terrain_height" in table.columns else None

        cell = {}
        for split in ("loso", "kfold"):
            for selection in ("nested", "non_nested"):
                pred = _cv_cell_predictions(
                    table, variable, combos, split=split, selection=selection, k=k, seed=seed,
                    max_train_rows=matched_train if split == "kfold" else None,
                )
                cell[(split, selection)] = _improvement_pct(pred)
        ln, lt = cell[("loso", "nested")], cell[("loso", "non_nested")]
        kn, kt = cell[("kfold", "nested")], cell[("kfold", "non_nested")]
        n_identified = int(sum(np.isfinite(v) for v in (ln, lt, kn, kt)))
        rows.append({
            "target_variable": variable,
            "loso_nested_improvement_pct": ln,       # the honest framework (G_cond design)
            "loso_non_nested_improvement_pct": lt,
            "kfold_nested_improvement_pct": kn,
            "kfold_non_nested_improvement_pct": kt,
            # DESCRIPTIVE evaluation-design differences (NOT causal effects; see docstring):
            "selection_design_diff_pp": (lt - ln),   # selection-design difference (split held LOSO)
            "split_design_diff_pp": (kn - ln),        # split-design difference (selection held nested)
            "interaction_pp": (kt - kn - lt + ln),
            "total_optimism_pp": (kt - ln),
            "identifiable": bool(n_identified == 4),
            "n_identified_cells": n_identified,
            "train_rows_loso_mean": loso_mean_train,
            "train_rows_kfold_matched": (int(matched_train) if matched_train is not None else np.nan),
            "train_sites_loso": int(len(sites_in) - 1),      # each LOSO fold trains on all-but-one
            "train_sites_kfold": int(len(sites_in)),         # every station appears in k-fold training
            "test_site_in_train_loso": False,                # held-out station never seen in training
            "test_site_in_train_kfold": True,                # scored rows' stations DO appear in training
            "terrain_support_min": (float(terrain.min()) if terrain is not None else np.nan),
            "terrain_support_max": (float(terrain.max()) if terrain is not None else np.nan),
        })
    return pd.DataFrame(rows, columns=columns)


def optimism_of_naive_selection(
    canonical_data: pd.DataFrame,
    *,
    target_variables: list[str],
    sites: list[str],
    model_types: list[str] | None = None,
    station_features: pd.DataFrame | None = None,
    snap_minutes: float | None = None,
) -> pd.DataFrame:
    """Quantify how much picking the model on the scoring fold flatters the result.

    Runs the same folds twice: once selecting on the held-out station (what the current
    pipeline does) and once with nested selection. The gap is the selection bias.
    """
    combos = _candidate_combos(list(model_types or DEFAULT_MODEL_TYPES))
    site_list = sorted({str(site) for site in sites})
    rows = []

    for variable in target_variables:
        table = build_station_residual_table(
            canonical_data, variable, station_features=station_features, snap_minutes=snap_minutes
        )
        if table.empty:
            continue
        table = table.copy()
        table["site_id"] = table["site_id"].astype(str)
        available = [site for site in site_list if site in set(table["site_id"])]
        if len(available) < 3:
            continue

        naive_errors, nested_errors = [], []
        for held_out in available:
            train_sites = [site for site in available if site != held_out]
            fold = {}
            for combo in combos:
                prediction = _fit_predict(table, train_sites, [held_out], variable, combo[0], combo[1])
                if prediction is not None and not prediction.empty:
                    fold[combo] = prediction
            if not fold:
                continue
            # Naive: keep whichever (model, feature-set) happens to score best on this fold.
            best = min(fold, key=lambda c: float(np.sqrt(np.nanmean(
                (fold[c]["fusion_value"] - fold[c]["obs_value"]) ** 2))))
            naive_errors.append(fold[best]["fusion_value"] - fold[best]["obs_value"])
            selected = _inner_select_combo(table, train_sites, variable, combos)
            if selected in fold:
                nested_errors.append(fold[selected]["fusion_value"] - fold[selected]["obs_value"])

        if not naive_errors or not nested_errors:
            continue
        naive = np.concatenate([e.to_numpy(dtype=float) for e in naive_errors])
        nested = np.concatenate([e.to_numpy(dtype=float) for e in nested_errors])
        naive_rmse = float(np.sqrt(np.nanmean(naive**2)))
        nested_rmse = float(np.sqrt(np.nanmean(nested**2)))
        rows.append(
            {
                "target_variable": variable,
                "naive_selection_rmse": naive_rmse,
                "nested_selection_rmse": nested_rmse,
                "optimism_abs": nested_rmse - naive_rmse,
                "optimism_pct": (nested_rmse - naive_rmse) / nested_rmse * 100.0 if nested_rmse else np.nan,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["target_variable", "naive_selection_rmse", "nested_selection_rmse", "optimism_abs", "optimism_pct"],
    )


# --------------------------------------------------------------------------- #
# Real-case robustness breakdown (W5/C5).
#
# The real result is "evidence in THIS 48 h case", so it is shown broken down rather than as
# one pooled number: per station, across block lengths, and across frozen weather phases.
# P2 (anti post-hoc): the phase definitions, the minimum sample size and the block lengths
# come from the frozen config, never chosen after seeing the result; phase subsets are a
# robustness DESCRIPTION, not a new significance claim.
# --------------------------------------------------------------------------- #
def block_length_sensitivity_table(
    predictions: pd.DataFrame, *, block_sizes=None, n_boot: int = 500, confidence: float = 0.95
) -> pd.DataFrame:
    """Paired-gain CI at several within-station block lengths, per variable.

    Shows the honest interval is not an artefact of one block-length choice."""
    columns = ["target_variable", "block_size", "gain_pct_lo", "gain_pct_hi",
               "rmse_diff_lo", "rmse_diff_hi"]
    if predictions.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for variable, group in predictions.groupby("target_variable", dropna=False):
        sensitivity = block_length_sensitivity(
            group, block_sizes=block_sizes, n_boot=n_boot, confidence=confidence
        )
        for block_size, ci in sensitivity.items():
            rows.append({
                "target_variable": variable,
                "block_size": int(block_size),
                "gain_pct_lo": ci["gain_lo"], "gain_pct_hi": ci["gain_hi"],
                "rmse_diff_lo": ci["diff_lo"], "rmse_diff_hi": ci["diff_hi"],
            })
    return pd.DataFrame(rows, columns=columns)


def _assign_phase(hours: np.ndarray, phases: list[dict]) -> np.ndarray:
    """Label each hour-of-day by the frozen phase windows; a window with start>end wraps
    past midnight (e.g. night 20->8)."""
    labels = np.full(len(hours), "", dtype=object)
    for phase in phases:
        start = int(phase["start_hour"])
        end = int(phase["end_hour"])
        if start < end:
            mask = (hours >= start) & (hours < end)
        else:
            mask = (hours >= start) | (hours < end)
        labels[mask] = str(phase["name"])
    return labels


def phase_subset_metrics(
    predictions: pd.DataFrame, *, phases: list[dict], min_samples: int = 50
) -> pd.DataFrame:
    """Paired gain within each frozen weather phase (e.g. day / night), per variable.

    Descriptive only: phases below ``min_samples`` are flagged ``sufficient=False`` and carry
    no significance claim. Phase definitions must come from the frozen config (P2)."""
    columns = ["target_variable", "phase", "sample_count", "n_stations",
               "wrf_rmse", "fusion_rmse", "rmse_diff", "gain_pct", "sufficient"]
    if predictions.empty or not phases:
        return pd.DataFrame(columns=columns)
    data = predictions.copy()
    data["time_bjt"] = pd.to_datetime(data["time_bjt"], errors="coerce")
    hours = data["time_bjt"].dt.hour.to_numpy()
    data["_phase"] = _assign_phase(hours, phases)
    rows = []
    for (variable, phase), group in data.groupby(["target_variable", "_phase"], dropna=False):
        if phase == "":
            continue
        metrics = regression_metrics(group["obs_value"], group["wrf_value"], group["fusion_value"])
        diff = metrics["wrf_rmse"] - metrics["fusion_rmse"]
        rows.append({
            "target_variable": variable,
            "phase": phase,
            "sample_count": int(len(group)),
            "n_stations": int(group["held_out_site"].nunique()),
            "wrf_rmse": metrics["wrf_rmse"],
            "fusion_rmse": metrics["fusion_rmse"],
            "rmse_diff": diff,
            "gain_pct": (diff / metrics["wrf_rmse"] * 100.0 if metrics["wrf_rmse"] else np.nan),
            "sufficient": bool(len(group) >= int(min_samples)),
        })
    # Deterministic order: variable, then phase name.
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["target_variable", "phase"]
    ).reset_index(drop=True)
