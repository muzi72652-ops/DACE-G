"""Risk-aware screening: decide whether a correction has enough evidence for adoption.

The estimand is G_cond -- the gain conditional on the current station network and the
fixed algorithm configuration (see cross_validation.summarise_nested_loso). For each
decision j (variable x [level] x [lead time]) the test statistic is the **paired absolute
RMSE difference**

    theta_j = RMSE_wrf,j - RMSE_fus,j                              (native units)

and the null is H_j: theta_j <= delta (the correction buys at most a delta-sized margin).
We reject H_j -- i.e. *enable* the correction -- only when there is strong evidence that
theta_j > delta.

Current screening protocol:
  * Statistic = paired RMSE difference (NOT squared-error difference; for delta>0 the two
    are not equivalent).
  * The pooled one-sided bootstrap tail area is computed from the **null-centred**
    statistic ``theta* - theta_hat``.  This replaces the invalid percentile-bootstrap
    tail proportion used before 2026-09-29.  The two-sided interval is the corresponding
    basic-bootstrap interval.
  * Multiple decisions are highly correlated (variable/level/lead time), so the default
    FDR procedure is **Benjamini-Yekutieli (BY)**. Benjamini-Hochberg (BH) is offered only
    as a conditional analysis to be used when PRDS can be argued.
  * ``delta`` and the station safeguard margin are preset: neither is chosen from the
    held-out results.
  * Adoption is a joint rule: pooled evidence must pass and every held-out station must
    clear a one-sided, block-bootstrap non-inferiority bound.  A positive point estimate
    alone is not enough.

The bootstrap quantities are finite-sample approximations.  They must not be described as
calibrated p-values or as providing general FDR control until the complete selection,
refit, prediction and joint-decision pipeline has passed an independent simulation study.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Test statistic
# --------------------------------------------------------------------------- #
def _rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.nanmean(x**2))) if x.size else float("nan")


def paired_rmse_diff(wrf_errors, fusion_errors) -> float:
    """theta = RMSE_wrf - RMSE_fus (positive means fusion beats WRF)."""
    return _rmse(np.asarray(wrf_errors, dtype=float)) - _rmse(np.asarray(fusion_errors, dtype=float))


def _station_error_series(group: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per-station (wrf_error, fusion_error) arrays, time-ordered. Blocks are resampled
    within these arrays only, so a bootstrap block never straddles two stations."""
    out = []
    for _, g in group.groupby("held_out_site", dropna=False):
        g = g.sort_values("time_bjt")
        we = (g["wrf_value"] - g["obs_value"]).to_numpy(dtype=float)
        fe = (g["fusion_value"] - g["obs_value"]).to_numpy(dtype=float)
        if we.size:
            out.append((we, fe))
    return out


def block_bootstrap_theta(
    stations: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = 1000,
    block_size: int | None = None,
    random_state: int = 42,
) -> tuple[float, np.ndarray, int]:
    """Return (theta_hat, theta_star[n_boot], block_size).

    theta_hat is the pooled paired RMSE difference; theta_star are the within-station
    moving-block bootstrap replicates, each recomputing the full pooled RMSE difference."""
    if not stations:
        return (float("nan"), np.full(n_boot, np.nan), 0)
    we_all = np.concatenate([we for we, _ in stations])
    fe_all = np.concatenate([fe for _, fe in stations])
    theta_hat = paired_rmse_diff(we_all, fe_all)

    total_n = int(sum(we.size for we, _ in stations))
    if block_size is None:
        block_size = max(1, int(round(total_n ** (1.0 / 3.0))))
    rng = np.random.default_rng(random_state)
    theta_star = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        we_parts, fe_parts = [], []
        for we, fe in stations:
            n = we.size
            bs = min(block_size, n)
            n_blocks = int(np.ceil(n / bs))
            starts = rng.integers(0, max(1, n - bs + 1), size=n_blocks)
            idx = np.concatenate([np.arange(s, s + bs) for s in starts])[:n]
            idx = idx[idx < n]
            we_parts.append(we[idx])
            fe_parts.append(fe[idx])
        theta_star[b] = paired_rmse_diff(np.concatenate(we_parts), np.concatenate(fe_parts))
    return (float(theta_hat), theta_star, int(block_size))


def basic_bootstrap_inference(
    theta_hat: float,
    theta_star,
    *,
    delta: float = 0.0,
    confidence: float = 0.95,
) -> dict:
    """Null-centred one-sided bootstrap test and basic-bootstrap interval.

    For ``H0: theta <= delta`` versus ``H1: theta > delta``, the bootstrap
    distribution estimates the sampling error ``theta_hat - theta`` by
    ``theta_star - theta_hat``.  At the boundary ``theta=delta`` the one-sided
    tail area is therefore

    ``P*(theta_star - theta_hat >= theta_hat - delta)``.

    This is deliberately different from counting ``theta_star <= delta``: the
    latter is a percentile-bootstrap confidence tail and is not a null-calibrated
    test.  The returned two-sided interval is the matching basic interval, and
    ``lower_one_sided`` is the one-sided lower confidence bound used by the
    station safeguard.
    """
    valid = np.asarray(theta_star, dtype=float)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0 or not np.isfinite(theta_hat):
        return {
            "p_value": float("nan"), "lo": float("nan"), "hi": float("nan"),
            "lower_one_sided": float("nan"), "n_boot": int(valid.size),
        }
    centred = valid - float(theta_hat)
    observed = float(theta_hat) - float(delta)
    p_value = (1 + int(np.sum(centred >= observed))) / (valid.size + 1)
    a = (1.0 - confidence) / 2.0
    lo = float(theta_hat - np.quantile(centred, 1.0 - a))
    hi = float(theta_hat - np.quantile(centred, a))
    lower = float(theta_hat - np.quantile(centred, confidence))
    return {
        "p_value": float(p_value), "lo": lo, "hi": hi,
        "lower_one_sided": lower, "n_boot": int(valid.size),
    }


def one_sided_gate_pvalue(
    stations: list[tuple[np.ndarray, np.ndarray]],
    *,
    delta: float = 0.0,
    n_boot: int = 1000,
    block_size: int | None = None,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict:
    """Null-centred one-sided bootstrap test of ``theta <= delta``."""
    theta_hat, theta_star, block = block_bootstrap_theta(
        stations, n_boot=n_boot, block_size=block_size, random_state=random_state
    )
    stat = basic_bootstrap_inference(
        theta_hat, theta_star, delta=delta, confidence=confidence
    )
    return {
        "theta": theta_hat,
        "p_value": stat["p_value"],
        "lo": stat["lo"],
        "hi": stat["hi"],
        "lower_one_sided": stat["lower_one_sided"],
        "block_size": block,
        "n_boot": stat["n_boot"],
    }


def _synchronized_error_matrix(group: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Align paired errors on a common time axis (rows=times, cols=stations); NaN where absent.
    Resampling whole rows keeps all stations at a resampled time together, preserving the
    cross-station common weather process (Codex req. 2)."""
    g = group.copy()
    g["_we"] = g["wrf_value"] - g["obs_value"]
    g["_fe"] = g["fusion_value"] - g["obs_value"]
    we = g.pivot_table(index="time_bjt", columns="held_out_site", values="_we", aggfunc="mean").sort_index()
    fe = g.pivot_table(index="time_bjt", columns="held_out_site", values="_fe", aggfunc="mean").reindex(
        index=we.index, columns=we.columns)
    return we.to_numpy(dtype=float), fe.to_numpy(dtype=float)


def one_sided_gate_pvalue_group(group: pd.DataFrame, *, delta: float = 0.0, n_boot: int = 1000,
                                block_size: int | None = None, confidence: float = 0.95,
                                random_state: int = 42) -> dict:
    """One-sided gate p-value using CROSS-STATION SYNCHRONISED time blocks (production path).

    Blocks of consecutive times are resampled and every station present at a resampled time is
    kept together, so the shared weather process is preserved (per-station independent blocks
    understate it and give too-small p-values / too-narrow intervals)."""
    we_mat, fe_mat = _synchronized_error_matrix(group)
    n_t = we_mat.shape[0]
    if n_t < 2:
        return {"theta": float("nan"), "p_value": float("nan"), "lo": float("nan"),
                "hi": float("nan"), "block_size": 0, "n_boot": 0}
    ok = (~np.isnan(we_mat)) & (~np.isnan(fe_mat))
    theta_hat = _rmse(we_mat[ok]) - _rmse(fe_mat[ok])
    if block_size is None:
        block_size = max(1, int(round(n_t ** (1.0 / 3.0))))
    block_size = min(block_size, n_t)
    n_blocks = int(np.ceil(n_t / block_size))
    starts_max = max(1, n_t - block_size + 1)
    rng = np.random.default_rng(random_state)
    theta_star = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, starts_max, size=n_blocks)
        rows = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n_t]
        rows = rows[rows < n_t]
        we_s = we_mat[rows].ravel(); fe_s = fe_mat[rows].ravel()
        m = (~np.isnan(we_s)) & (~np.isnan(fe_s))
        theta_star[b] = _rmse(we_s[m]) - _rmse(fe_s[m])
    stat = basic_bootstrap_inference(
        float(theta_hat), theta_star, delta=delta, confidence=confidence
    )
    return {"theta": float(theta_hat),
            "p_value": stat["p_value"], "lo": stat["lo"], "hi": stat["hi"],
            "lower_one_sided": stat["lower_one_sided"],
            "block_size": int(block_size), "n_boot": stat["n_boot"]}


def station_noninferiority_summary(
    group: pd.DataFrame,
    *,
    margin_fraction: float = 0.0,
    n_boot: int = 1000,
    block_size: int | None = None,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict:
    """One-sided station safeguard for the complete adoption rule.

    At station ``s``, ``theta_s = RMSE_wrf,s - RMSE_fus,s`` and the permitted
    deterioration is ``eta_s = margin_fraction * RMSE_wrf,s``.  The station is
    non-inferior when the one-sided lower basic-bootstrap bound is above
    ``-eta_s``.  Requiring this for every held-out station is an
    intersection-union rule; no positive point estimate is treated as sufficient
    evidence by itself.
    """
    records = []
    for index, (site, site_group) in enumerate(
        group.groupby("held_out_site", dropna=False, sort=True)
    ):
        stations = _station_error_series(site_group)
        theta_hat, theta_star, used_block = block_bootstrap_theta(
            stations,
            n_boot=n_boot,
            block_size=block_size,
            random_state=int(random_state) + 1009 * index,
        )
        stat = basic_bootstrap_inference(
            theta_hat, theta_star, delta=0.0, confidence=confidence
        )
        wrf_error = (
            site_group["wrf_value"] - site_group["obs_value"]
        ).to_numpy(dtype=float)
        wrf_rmse = _rmse(wrf_error)
        margin = float(margin_fraction) * wrf_rmse if np.isfinite(wrf_rmse) else float("nan")
        buffer = stat["lower_one_sided"] + margin
        records.append({
            "site": str(site), "theta": float(theta_hat),
            "lower": stat["lower_one_sided"], "wrf_rmse": wrf_rmse,
            "margin": margin, "buffer": buffer,
            "passed": bool(np.isfinite(buffer) and buffer > 0.0),
            "block_size": int(used_block),
        })
    if not records:
        return {
            "passed": False, "worst_site": "", "min_theta": float("nan"),
            "min_lower": float("nan"), "min_buffer": float("nan"),
        }
    worst = min(records, key=lambda rec: rec["buffer"] if np.isfinite(rec["buffer"]) else -np.inf)
    return {
        "passed": bool(all(rec["passed"] for rec in records)),
        "worst_site": worst["site"],
        "min_theta": float(min(rec["theta"] for rec in records)),
        "min_lower": float(min(rec["lower"] for rec in records)),
        "min_buffer": float(min(rec["buffer"] for rec in records)),
        "details": records,
    }


# --------------------------------------------------------------------------- #
# Multiple-decision control (FDR)
# --------------------------------------------------------------------------- #
def benjamini_hochberg(pvalues, alpha: float = 0.05) -> np.ndarray:
    """Boolean reject mask under the Benjamini-Hochberg FDR procedure at level ``alpha``."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    rejected = np.zeros(m, dtype=bool)
    if m == 0:
        return rejected
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    below = np.where(sorted_p <= thresholds)[0]
    if below.size:
        k = int(below.max())  # largest index (0-based) meeting the step-up condition
        cutoff = sorted_p[k]
        rejected = p <= cutoff
    return rejected


def benjamini_yekutieli(pvalues, alpha: float = 0.05) -> np.ndarray:
    """BY: BH applied at alpha / c(m), c(m)=sum_{i=1}^m 1/i. Valid under arbitrary
    dependence, the safe default when decisions are correlated."""
    m = np.asarray(pvalues, dtype=float).size
    if m == 0:
        return np.zeros(0, dtype=bool)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    return benjamini_hochberg(pvalues, alpha / c_m)


def adjusted_pvalues(pvalues, *, method: str = "BY") -> np.ndarray:
    """Step-up ADJUSTED p-values for the same procedure as :func:`adjust_and_reject`, so a
    reader can check each decision arithmetically.

    Reporting only a raw p and a boolean ``enabled`` leaves the multiple-decision
    correction invisible: a reviewer cannot tell whether 0.013 cleared the bar without
    redoing BY by hand. Sorting ascending with ranks 1..m,

        adj_(i) = min_{k >= i} ( p_(k) * m * c(m) / k ),   clipped to [0, 1]

    with c(m) = sum_{i=1..m} 1/i for BY and c(m) = 1 for BH. The running minimum taken from
    the largest p downwards is the step-up part, and rejecting ``adj <= alpha`` is
    equivalent to the rule in :func:`adjust_and_reject`. Non-finite p-values pass through
    as NaN and are excluded from the ranking.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    m = int(finite.sum())
    if m == 0:
        return out
    key = str(method).upper()
    if key == "BY":
        factor = float(np.sum(1.0 / np.arange(1, m + 1)))
    elif key in {"BH", "FDR_BH"}:
        factor = 1.0
    elif key in {"NONE", "UNADJUSTED"}:
        out[finite] = np.clip(p[finite], 0.0, 1.0)
        return out
    else:
        raise ValueError(f"Unknown multiple-testing method {method!r}; expected BY/BH/none")

    idx = np.flatnonzero(finite)
    order = np.argsort(p[idx], kind="mergesort")           # ascending
    scaled = p[idx][order] * m * factor / np.arange(1, m + 1)
    stepped = np.minimum.accumulate(scaled[::-1])[::-1]    # running min from the largest
    out[idx[order]] = np.clip(stepped, 0.0, 1.0)
    return out


def adjust_and_reject(pvalues, *, alpha: float = 0.05, method: str = "BY") -> np.ndarray:
    method = str(method).upper()
    if method == "BY":
        return benjamini_yekutieli(pvalues, alpha)
    if method in {"BH", "FDR_BH"}:
        return benjamini_hochberg(pvalues, alpha)
    if method in {"NONE", "UNADJUSTED"}:
        return np.asarray(pvalues, dtype=float) <= alpha
    raise ValueError(f"Unknown multiple-testing method {method!r}; expected BY/BH/none")


# --------------------------------------------------------------------------- #
# Effect-size gate (shared with the vertical profile gate; no significance available
# there because n_eff is ~1, so the decision rests on an effect-size margin instead).
# --------------------------------------------------------------------------- #
def margin_gate(effect_fraction, margin: float) -> np.ndarray:
    """True where a relative improvement clears ``margin`` (e.g. 0.10 = 10% RMSE cut)."""
    eff = np.asarray(effect_fraction, dtype=float)
    return np.isfinite(eff) & (eff >= margin)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GatingConfig:
    delta: float | dict = 0.0          # frozen margin; scalar or {variable: delta}
    alpha: float = 0.05
    method: str = "BY"                 # BY (default) / BH / none
    n_boot: int = 1000
    block_size: int | None = None
    random_state: int = 42
    station_margin_fraction: float = 0.0
    station_confidence: float = 0.95
    require_station_noninferiority: bool = True

    def delta_for(self, key) -> float:
        if isinstance(self.delta, dict):
            return float(self.delta.get(key, self.delta.get("default", 0.0)))
        return float(self.delta)


def risk_based_gate(
    predictions: pd.DataFrame,
    *,
    config: GatingConfig | None = None,
    key_cols: tuple[str, ...] = ("target_variable",),
) -> pd.DataFrame:
    """Per-key gating decisions on out-of-sample nested predictions.

    ``predictions`` needs held_out_site, time_bjt, obs_value, wrf_value, fusion_value and
    the ``key_cols``. Returns one row per key with the paired RMSE difference (theta), its
    basic-bootstrap interval, the null-centred one-sided tail area, the adjusted pooled
    screening result, and the station non-inferiority safeguard.  ``enabled`` is true only
    when both parts of the joint rule pass."""
    cfg = config or GatingConfig()
    columns = [
        *key_cols, "rmse_diff_cond", "rmse_diff_cond_lo", "rmse_diff_cond_hi",
        "gain_cond_pct", "delta", "p_value", "p_value_adjusted", "method", "alpha",
        "pooled_enabled", "station_margin_fraction", "station_confidence",
        "station_noninferiority_pass", "station_worst_site", "station_min_rmse_diff",
        "station_min_lower_bound", "station_min_noninferiority_buffer", "enabled",
        "n_samples", "n_stations", "block_size",
    ]
    if predictions is None or predictions.empty:
        return pd.DataFrame(columns=columns)

    keyed = predictions.groupby(list(key_cols), dropna=False)
    rows = []
    pvals = []
    for key, group in keyed:
        key_tuple = key if isinstance(key, tuple) else (key,)
        delta = cfg.delta_for(key_tuple[0])
        # Production path: cross-station SYNCHRONISED time blocks (Codex req. 2).
        stat = one_sided_gate_pvalue_group(
            group, delta=delta, n_boot=cfg.n_boot,
            block_size=cfg.block_size, random_state=cfg.random_state,
        )
        we_all = (group["wrf_value"] - group["obs_value"]).to_numpy(dtype=float)
        rw = _rmse(we_all) if we_all.size else float("nan")
        gain_pct = (stat["theta"] / rw * 100.0) if rw and np.isfinite(rw) and rw != 0 else float("nan")
        station_guard = station_noninferiority_summary(
            group,
            margin_fraction=cfg.station_margin_fraction,
            n_boot=cfg.n_boot,
            block_size=cfg.block_size,
            confidence=cfg.station_confidence,
            random_state=cfg.random_state,
        )
        rows.append({
            **{col: val for col, val in zip(key_cols, key_tuple)},
            "rmse_diff_cond": stat["theta"],
            "rmse_diff_cond_lo": stat["lo"],
            "rmse_diff_cond_hi": stat["hi"],
            "gain_cond_pct": gain_pct,
            "delta": delta,
            "p_value": stat["p_value"],
            "method": cfg.method,
            "alpha": cfg.alpha,
            "station_margin_fraction": cfg.station_margin_fraction,
            "station_confidence": cfg.station_confidence,
            "station_noninferiority_pass": station_guard["passed"],
            "station_worst_site": station_guard["worst_site"],
            "station_min_rmse_diff": station_guard["min_theta"],
            "station_min_lower_bound": station_guard["min_lower"],
            "station_min_noninferiority_buffer": station_guard["min_buffer"],
            "n_samples": int(len(group)),
            "n_stations": int(group["held_out_site"].nunique()),
            "block_size": stat["block_size"],
        })
        pvals.append(stat["p_value"])

    reject = adjust_and_reject(pvals, alpha=cfg.alpha, method=cfg.method)
    adjusted = adjusted_pvalues(pvals, method=cfg.method)
    for row, pooled_enabled, p_adj in zip(rows, reject, adjusted):
        row["pooled_enabled"] = bool(pooled_enabled)
        station_pass = bool(row["station_noninferiority_pass"])
        row["enabled"] = bool(pooled_enabled) and (
            station_pass if cfg.require_station_noninferiority else True
        )
        row["p_value_adjusted"] = float(p_adj)
    return pd.DataFrame(rows, columns=columns)


def enable_summary(decisions: pd.DataFrame) -> dict:
    """Real-data headline: how many decisions were enabled/rejected (NOT a detection rate,
    which needs known truth and is reported only on synthetic data)."""
    if decisions is None or decisions.empty:
        return {"n_decisions": 0, "n_enabled": 0, "enable_rate": float("nan")}
    n = int(len(decisions))
    enabled = int(decisions["enabled"].astype(bool).sum())
    return {"n_decisions": n, "n_enabled": enabled, "enable_rate": enabled / n if n else float("nan")}
