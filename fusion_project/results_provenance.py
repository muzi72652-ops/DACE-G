"""Provenance policy: which result sources are publication-eligible (W4 governance).

Some historical W4 / synthetic-validation outputs use superseded coverage semantics
(self-coverage) or a superseded data-generating model (before the B5 time-independence fix).
They are kept IN PLACE for the record but must never feed an official ("final") paper build.
This module is the single source of truth for that policy.

Design decisions (per the reviewer's hard constraints):
  * legacy files are NOT moved, deleted or renamed -- only marked with an in-place sidecar;
  * a "final" build refuses to read legacy W4 sources and refuses to proceed without a
    publication-eligible W4 product; a "draft" build removes the W4 section and marks it pending;
  * only products under ``outputs/paper/w4/<run_id>/`` with a ``manifest.json`` are eligible.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "outputs" / "paper"

# Legacy W4 / synthetic-validation artefacts: kept in place, excluded from final builds. The
# 10-condition coverage file never existed on disk; it is listed so any future copy is caught.
LEGACY_W4_FILES = (
    "protocol_validation_precorrection_20260802.csv",
    "protocol_validation_selfcov_18cond.csv",
    "protocol_validation_coverage_10cond.csv",
    "synthetic_validation.csv",
)
LEGACY_MARKER_SUFFIX = ".LEGACY_NOT_FOR_PUBLICATION.txt"
_MARKER_TEXT = (
    "This result uses superseded W4 semantics (self-coverage / pre-B5 DGM) or is the old\n"
    "synthetic-validation claim. Kept in place for the record. NOT publication-eligible;\n"
    "excluded from any 'final' paper build. Archival decision is deferred to the author after\n"
    "the new W4 run passes review.\n"
)


def official_w4_root(mode: str = "full") -> Path:
    return PAPER / ("w4" if mode == "full" else "w4_smoke")


def is_legacy(path) -> bool:
    return Path(path).name in LEGACY_W4_FILES


def is_publication_eligible(path) -> bool:
    """True only for a product living under ``outputs/paper/w4/<run_id>/`` next to a manifest.
    Legacy files and smoke products (``w4_smoke``) are never eligible for a final build."""
    p = Path(path)
    if is_legacy(p):
        return False
    parts = p.parts
    if "w4" not in parts:
        return False
    idx = parts.index("w4")
    if idx + 1 >= len(parts):
        return False
    run_dir = Path(*parts[: idx + 2])
    return (run_dir / "manifest.json").exists()


def latest_official_w4(mode: str = "full") -> Path | None:
    """Newest official w4 run dir that has both a manifest and a merged protocol_validation.csv."""
    root = official_w4_root(mode)
    if not root.exists():
        return None
    candidates = [
        d for d in root.iterdir()
        if d.is_dir() and (d / "manifest.json").exists() and (d / "protocol_validation.csv").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)


# --------------------------------------------------------------------------- #
# Route-B final gate (Codex review 2026-08-13, docs/reviews/codex_review_fdr_and_routeB.md)
#
# Under route B the coverage arm FAILS by design (1/30), so the old gate -- "refuse final
# unless a publication-eligible W4 exists" -- would either dead-lock the submission build or,
# if relaxed to "a directory exists", wave through a half-finished run. Neither is acceptable.
# The gate below is the reviewer's five conditions: a coverage failure may pass, but only as a
# reviewed, fully-provenanced negative result that the manuscript actually reports.
# --------------------------------------------------------------------------- #

REQUIRED_W4_FILES = (
    "manifest.json",
    "protocol_validation.csv",
    "protocol_validation_detail.csv",
    "protocol_validation_fdr.csv",
    "protocol_validation_fdr_detail.csv",
)
REQUIRED_COVERAGE_COLUMNS = ("condition", "coverage_cond", "coverage_accept", "coverage_scope",
                             "gate_true", "detection_rate", "mc_reps", "acc_k_lo", "acc_k_hi")
REQUIRED_FDR_COLUMNS = ("family", "n_units", "empirical_fdr", "empirical_fdr_mc_se", "power",
                        "label_conflict", "truth_verification_failed", "usable_for_publication")

CODEX_ROUTE_B_REVIEW = ROOT / "docs" / "reviews" / "codex_review_fdr_and_routeB.md"
RERUN_PROVENANCE_NAME = "PROVENANCE.md"

# Claims the reviewer struck out. Scanned over manuscript bodies and the generated macros.
BANNED_CLAIMS = (
    "区间校准已验证", "校准已验证", "校准通过", "协议总体已验证", "总体已验证",
    "FDR 上界", "FDR上界", "精确为 [0,0]",
    "calibration verified", "calibrated confidence interval for external performance",
    "protocol verified", "FDR upper bound", "exactly [0,0]",
)
# A paper that honestly WITHDRAWS a claim must quote it ("we withdraw any claim that the
# intervals are calibrated"). A blind substring scan would fail the build on exactly the honest
# sentences route B requires, pressuring an author to delete the retraction. So a hit is only a
# violation when no withdrawal/negation cue appears just before it. This is a guard-rail, not a
# proof: it can be fooled by convoluted phrasing, and Codex review remains the real check.
NEGATION_CUES = ("不", "未", "非", "无", "撤回", "否", "拒绝", "并不",
                 "not ", "no ", "never", "withdraw", "cannot", "does not", "must not")
NEGATION_WINDOW = 40


def scan_banned_claims(paths) -> list[tuple[str, int, str, str]]:
    """Return ``(path, line_no, phrase, line)`` for every un-negated banned claim."""
    hits: list[tuple[str, int, str, str]] = []
    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("%") or stripped.startswith("#"):
                continue  # a comment explaining the policy is not a claim in the paper
            low = line.lower()
            for phrase in BANNED_CLAIMS:
                idx = low.find(phrase.lower())
                if idx < 0:
                    continue
                window = low[max(0, idx - NEGATION_WINDOW):idx]
                if any(cue.lower() in window for cue in NEGATION_CUES):
                    continue
                hits.append((str(p), n, phrase, line.strip()))
    return hits


def _expected_checkpoint_counts(run_dir: Path, coverage, fdr) -> dict[str, int]:
    """Expected checkpoint counts implied by the frozen design, not by what is on disk."""
    mc_reps = int(coverage["mc_reps"].max())
    n_conditions = int(len(coverage))
    n_units = int(fdr["n_units"].sum())
    return {
        "cond__*__rep*__seed*.json": n_conditions * mc_reps,
        "cond__*__truth.json": n_conditions,
        "fdr__*__unit*__rep*.json": n_units * mc_reps,
        "fdr__*__oracle_unit*.json": n_units,
    }


def final_gate_report(run_dir: Path | None = None, *, numbers_tex: Path | None = None,
                      manuscripts=None) -> dict:
    """Evaluate the five route-B conditions. Returns ``{"ok": bool, "failures": [...], ...}``.

    Never raises for a *policy* failure -- callers decide. Deliberately reports every failed
    condition rather than short-circuiting, so one build tells the author everything to fix.
    """
    import pandas as pd

    failures: list[str] = []
    run_dir = run_dir or latest_official_w4("full")
    if run_dir is None:
        return {"ok": False, "run_dir": None,
                "failures": ["C1: no official W4 run under outputs/paper/w4/<run_id>/"]}

    # -- C1: artefacts complete, schema conforms -----------------------------
    missing = [f for f in REQUIRED_W4_FILES if not (run_dir / f).exists()]
    if missing:
        failures.append(f"C1: missing W4 artefacts: {', '.join(missing)}")
    coverage = fdr = None
    if not missing:
        coverage = pd.read_csv(run_dir / "protocol_validation.csv", encoding="utf-8-sig")
        fdr = pd.read_csv(run_dir / "protocol_validation_fdr.csv", encoding="utf-8-sig")
        for cols, df, label in ((REQUIRED_COVERAGE_COLUMNS, coverage, "coverage"),
                                (REQUIRED_FDR_COLUMNS, fdr, "fdr")):
            absent = [c for c in cols if c not in df.columns]
            if absent:
                failures.append(f"C1: {label} schema missing columns: {', '.join(absent)}")
        manifest = _read_manifest(run_dir)
        fp = manifest.get("fingerprint", {})
        if int(fp.get("n_conditions", -1)) != len(coverage):
            failures.append(
                f"C1: manifest n_conditions={fp.get('n_conditions')} != {len(coverage)} coverage rows")

        # -- C2: fingerprint clean, checkpoints complete, FDR usable ---------
        if fp.get("git_dirty", True):
            failures.append("C2: manifest fingerprint records a dirty worktree")
        if not fp.get("git_commit"):
            failures.append("C2: manifest fingerprint has no git commit")
        ckpt = run_dir / "checkpoints"
        for pattern, expected in _expected_checkpoint_counts(run_dir, coverage, fdr).items():
            found = len(list(ckpt.glob(pattern))) if ckpt.exists() else 0
            if found != expected:
                failures.append(f"C2: checkpoints {pattern}: {found} present, {expected} expected")
        for flag, want in (("label_conflict", False), ("truth_verification_failed", False),
                           ("usable_for_publication", True)):
            if flag in fdr.columns and not (fdr[flag].astype(bool) == want).all():
                failures.append(f"C2: FDR families must all have {flag}={want}")

        # -- C3: coverage may fail, but only as a reported negative result ---
        # coverage_accept is intentionally NOT required to be True (route B). What is required
        # is that the per-condition scope disclaimer survives in the product.
        if "coverage_scope" in coverage.columns:
            scope = str(coverage["coverage_scope"].iloc[0])
            if "per-condition" not in scope:
                failures.append(f"C3: coverage_scope no longer per-condition: {scope!r}")

    # -- C4: macros come from this run; pilot macros are separated & labelled -
    numbers_tex = numbers_tex or (ROOT / "manuscript" / "generated" / "numbers.tex")
    if not numbers_tex.exists():
        failures.append("C4: manuscript/generated/numbers.tex absent (run make_paper_numbers)")
    else:
        text = numbers_tex.read_text(encoding="utf-8", errors="replace")
        expected_id = run_dir.name.replace("_", r"\_")
        if f"{{\\WFourRunId}}{{{expected_id}}}" not in text:
            failures.append(f"C4: numbers.tex WFourRunId does not match run {run_dir.name}")
        if "Pilot" in text and "非 W4" not in text:
            failures.append("C4: pilot macros present without a '非 W4、非生产口径' annotation")

    # -- C5: reviewed decision + auditable rerun provenance ------------------
    if not CODEX_ROUTE_B_REVIEW.exists():
        failures.append(f"C5: missing Codex route-B review record: {CODEX_ROUTE_B_REVIEW}")
    if not (run_dir / RERUN_PROVENANCE_NAME).exists():
        failures.append(f"C5: missing rerun provenance: {run_dir / RERUN_PROVENANCE_NAME}")

    # -- sentinel: banned claims anywhere in the manuscripts or the macros ----
    if manuscripts is None:
        man = ROOT / "manuscript"
        manuscripts = [man / "main.tex", man / "main_cn_sci.tex",
                       man / "DACEG_中文审阅稿_Cowork初稿.md"]
    for path, line_no, phrase, line in scan_banned_claims(list(manuscripts) + [numbers_tex]):
        failures.append(f"SENTINEL: banned claim {phrase!r} at {path}:{line_no}: {line[:80]}")

    return {"ok": not failures, "run_dir": run_dir, "failures": failures}


def _read_manifest(run_dir: Path) -> dict:
    import json
    try:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def resolve_w4_for_build(mode: str) -> tuple[Path | None, str]:
    """Enforce the build-mode policy for the W4 section, shared by every builder.

    Returns ``(run_dir_or_None, status)`` with ``status`` in {"available", "pending"}:
      * ``final`` -> the run must pass :func:`final_gate_report` (the five route-B conditions);
        otherwise ``SystemExit`` listing every failed condition;
      * ``draft`` -> an eligible product is used when present, else ``(None, "pending")`` so the
        builder removes the W4 section rather than carrying over superseded conclusions.
    Legacy self-coverage / old-synthetic files are never eligible in either mode.
    """
    run_dir = latest_official_w4("full")
    eligible = run_dir is not None and is_publication_eligible(run_dir / "protocol_validation.csv")
    if mode == "final":
        report = final_gate_report(run_dir if eligible else None)
        if not report["ok"]:
            raise SystemExit(
                "final build refused: the route-B W4 gate is not satisfied.\n  - "
                + "\n  - ".join(report["failures"])
                + "\nSee docs/reviews/codex_review_fdr_and_routeB.md for the five conditions."
            )
        return report["run_dir"], "available"
    if eligible:
        return run_dir, "available"
    return None, "pending"


def write_legacy_markers() -> list[str]:
    """Write an in-place sidecar marker next to each EXISTING legacy file (non-destructive)."""
    written = []
    for name in LEGACY_W4_FILES:
        f = PAPER / name
        if f.exists():
            marker = f.with_name(f.name + LEGACY_MARKER_SUFFIX)
            marker.write_text(_MARKER_TEXT, encoding="utf-8")
            written.append(str(marker))
    return written


if __name__ == "__main__":
    for m in write_legacy_markers():
        print(f"wrote {m}")
