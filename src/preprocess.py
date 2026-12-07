"""OULAD preprocessing -> 12-step weekly sequences of academic + behavioural + temporal features.

Section III.D-F: duplicate removal, missing-value imputation, min-max normalisation,
categorical encoding, weekly temporal aggregation, sequence generation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
N_WEEKS = 12
PASS_MARK = 40.0

ACADEMIC_COLS = [
    "assignment_scores",
    "assessment_grades",
    "quiz_performance",
    "completion_rate",
    "grade_progression_trend",
    "n_failed_assessments",
]

BEHAVIOURAL_COLS = [
    "lms_login_frequency",
    "resource_access_count",
    "forum_participation",
    "time_on_learning_materials",
    "n_active_sessions",
    "vle_interaction_frequency",
]

TEMPORAL_COLS = [
    "week_number",
    "time_since_last_login",
    "assignment_submission_delay",
    "weekly_engagement_trend",
    "rolling_activity_mean",
    "consecutive_inactive_weeks",
]

STATIC_COLS = [
    "gender_num",
    "region_num",
    "highest_education_num",
    "age_band_num",
    "imd_band_num",
    "num_of_prev_attempts",
    "studied_credits",
    "disability_num",
]

FEATURE_GROUPS = {"academic": ACADEMIC_COLS,
                  "behavioural": BEHAVIOURAL_COLS,
                  "temporal": TEMPORAL_COLS}
ALL_FEATURES = ACADEMIC_COLS + BEHAVIOURAL_COLS + TEMPORAL_COLS
N_FEATURES = len(ALL_FEATURES)

KEY = ["code_module", "code_presentation", "id_student"]
WK = KEY + ["week"]

CAT_COLS = {
    "code_module": "code_module_num",
    "code_presentation": "code_presentation_num",
    "gender": "gender_num",
    "region": "region_num",
    "highest_education": "highest_education_num",
    "age_band": "age_band_num",
    "imd_band": "imd_band_num",
    "disability": "disability_num",
}

NUMERIC_COLS = {
    "studentAssessment": ["id_assessment", "id_student", "date_submitted", "is_banked", "score"],
    "studentVle": ["id_student", "id_site", "date", "sum_click"],
    "assessments": ["id_assessment", "weight"],
    "courses": ["module_presentation_length"],
    "vle": ["id_site", "week_from", "week_to"],
    "studentRegistration": ["id_student", "date_registration", "date_unregistration"],
}


def load_raw() -> dict[str, pd.DataFrame]:
    names = ["studentInfo", "studentRegistration", "studentAssessment",
             "studentVle", "vle", "courses", "assessments"]
    tables = {}
    for n in names:
        df = pd.read_csv(RAW_DIR / f"{n}.csv")
        for c in NUMERIC_COLS.get(n, []):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        tables[n] = df
    return tables


def build_mappings(tables: dict[str, pd.DataFrame]) -> dict[str, dict[str, int]]:
    vals = {c: set() for c in CAT_COLS}
    for tbl in tables.values():
        for c in CAT_COLS:
            if c in tbl.columns:
                vals[c].update(tbl[c].dropna().astype(str).tolist())
    return {c: {v: i for i, v in enumerate(sorted(s))} for c, s in vals.items()}


def week_of(days: pd.Series, lengths: pd.Series) -> np.ndarray:
    grid = lengths.to_numpy(dtype=float) / N_WEEKS
    w = np.floor((days.to_numpy(dtype=float) - 1.0) / grid) + 1.0
    return np.clip(np.nan_to_num(w, nan=0.0), 0, N_WEEKS).astype(int)


def behaviour_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    vle = tables["studentVle"].copy()
    vle["date"] = pd.to_numeric(vle["date"], errors="coerce")
    vle = vle.dropna(subset=["date", "sum_click"])
    vle = vle.drop_duplicates(subset=KEY + ["id_site", "date", "sum_click"])

    # OULAD daily summaries are duplicated across resources: sum per day, dedup rows
    vle = vle.merge(tables["vle"][["id_site", "activity_type"]], on="id_site", how="left")
    vle["week"] = week_of(vle["date"], vle["code_presentation"].map(
        dict(zip(tables["courses"]["code_presentation"], tables["courses"]["module_presentation_length"]))
    ))
    vle = vle[vle["week"] > 0]

    agg = vle.groupby(WK).agg(
        time_on_learning_materials=("sum_click", "sum"),
        resource_access_count=("id_site", "nunique"),
        n_active_sessions=("date", "count"),
        lms_login_frequency=("date", "nunique"),
    ).reset_index()

    forum = (vle[vle["activity_type"] == "forumng"].groupby(WK)["sum_click"]
             .sum().rename("forum_participation").reset_index())
    return agg.merge(forum, on=WK, how="left")


def assessment_frames(tables: dict[str, pd.DataFrame]):
    length_map = dict(zip(tables["courses"]["code_presentation"],
                          tables["courses"]["module_presentation_length"]))

    sched = tables["assessments"].copy()
    sched["scheduled_date"] = pd.to_numeric(sched["date"], errors="coerce")
    sched = sched[["id_assessment", "code_module", "code_presentation",
                   "assessment_type", "scheduled_date"]]
    sched["week"] = week_of(sched["scheduled_date"],
                            sched["code_presentation"].map(length_map))

    sa = tables["studentAssessment"].copy()
    sa = sa.merge(sched, on="id_assessment", how="left")
    sa["week"] = week_of(sa["date_submitted"], sa["code_presentation"].map(length_map))
    sa.loc[sa["week"] <= 0, "week"] = 1
    sa["submission_delay"] = (sa["date_submitted"] - sa["scheduled_date"]).clip(lower=0)
    sa["submission_delay"] = sa["submission_delay"].fillna(0)
    sa["failed"] = (sa["score"] < PASS_MARK).astype(int)
    sa["is_tma"] = (sa["assessment_type"] == "TMA").astype(int)
    sa["is_exam"] = sa["assessment_type"].isin(["Exam", "CMA"]).astype(int)

    agg = sa.groupby(WK).agg(
        n_submissions=("score", "size"),
        quiz_performance=("score", "mean"),
        n_failed_assessments=("failed", "sum"),
        assignment_submission_delay=("submission_delay", "mean"),
    ).reset_index()

    for flag, name in [("is_tma", "assignment_scores"), ("is_exam", "assessment_grades")]:
        sub = sa[sa[flag] == 1].groupby(WK)["score"].mean().rename(name).reset_index()
        agg = agg.merge(sub, on=WK, how="left")

    sched_week = (sched[sched["week"] > 0].groupby(["code_module", "code_presentation", "week"])
                  ["id_assessment"].count().rename("n_scheduled").reset_index())
    return agg, sched_week


def assemble(tables: dict[str, pd.DataFrame]):
    maps = build_mappings(tables)

    si = tables["studentInfo"].copy()
    for c, out in CAT_COLS.items():
        si[out] = si[c].map(lambda v, m=maps[c]: m.get(str(v), -1)).astype("int32")
    si_idx = si.set_index(KEY)

    beh = behaviour_frame(tables)
    aca, sched_week = assessment_frames(tables)

    # Keep every student in studentInfo. Students with no VLE or assessment rows
    # (mostly Withdrawn) are zero-engagement cases the model must be able to
    # detect; dropping them leaks the answer and caps AUC. Missing weeks stay 0.
    enrolled = set(map(tuple, si[KEY].drop_duplicates().values))
    keys = sorted(enrolled)
    if not keys:
        raise RuntimeError("no students retained")

    # dense key index -> (n_students,) mapping used to fill the sequence tensor
    key_tuples = pd.MultiIndex.from_tuples(keys, names=KEY)
    beh = beh.set_index(KEY)
    aca = aca.set_index(KEY)

    def dense(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        """Return (n_students, N_WEEKS, len(cols)) with 0 for missing weeks."""
        out = np.zeros((len(keys), N_WEEKS, len(cols)), dtype=np.float64)
        if df.empty:
            return out
        d = df.reset_index()
        codes = key_tuples.get_indexer(pd.MultiIndex.from_frame(d[KEY]))
        wk = d["week"].to_numpy(dtype=int)
        valid = (codes >= 0) & (wk >= 1) & (wk <= N_WEEKS)
        vals = np.nan_to_num(d[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        out[codes[valid], wk[valid] - 1] = vals[valid]
        return out

    beh_dense = dense(beh, ["time_on_learning_materials", "resource_access_count",
                           "n_active_sessions", "lms_login_frequency", "forum_participation"])
    aca_dense = dense(aca, ["n_submissions", "quiz_performance", "n_failed_assessments",
                            "assignment_submission_delay", "assignment_scores", "assessment_grades"])

    n_sub = aca_dense[:, :, 0]

    # scheduled assessments are a presentation x week grid -> broadcast to every student
    pres_rows: dict[tuple[str, str], list[int]] = {}
    for i, (m, p, _) in enumerate(keys):
        pres_rows.setdefault((m, p), []).append(i)
    sched_grid = np.zeros((len(keys), N_WEEKS), dtype=np.float64)
    for m, p, w, n_sched in zip(sched_week["code_module"], sched_week["code_presentation"],
                                sched_week["week"], sched_week["n_scheduled"]):
        rows = pres_rows.get((m, p))
        if rows and 1 <= w <= N_WEEKS:
            sched_grid[np.asarray(rows, dtype=np.int64), w - 1] = float(n_sched)
    completion = np.where(sched_grid > 0, n_sub / np.maximum(sched_grid, 1), 0.0)

    clicks = beh_dense[:, :, 0]
    login_days = beh_dense[:, :, 3]

    gap = np.zeros((len(keys), N_WEEKS), dtype=np.float64)
    run = np.zeros(len(keys), dtype=np.float64)
    for w in range(N_WEEKS):
        run = np.where(login_days[:, w] == 0, run + 1, 0)
        gap[:, w] = run

    scores = aca_dense[:, :, 4]
    cum = np.cumsum(scores, axis=1)
    n = np.arange(1, N_WEEKS + 1, dtype=np.float64)
    slope = np.zeros_like(scores)
    slope[:, 1:] = cum[:, 1:] / n[1:] - cum[:, :-1] / n[:-1]

    trend = np.gradient(clicks, axis=1)
    rolling = np.empty_like(clicks)
    for w in range(N_WEEKS):
        lo = max(0, w - 2)
        rolling[:, w] = clicks[:, lo:w + 1].mean(axis=1)

    interaction_freq = np.where(login_days > 0, clicks / np.maximum(login_days, 1), 0.0)
    week_grid = np.tile(np.arange(1, N_WEEKS + 1, dtype=np.float64), (len(keys), 1))

    seq = np.zeros((len(keys), N_WEEKS, N_FEATURES), dtype=np.float32)
    fill = {
        "assignment_scores": scores,
        "assessment_grades": aca_dense[:, :, 5],
        "quiz_performance": aca_dense[:, :, 1],
        "completion_rate": completion,
        "grade_progression_trend": slope,
        "n_failed_assessments": aca_dense[:, :, 2],
        "lms_login_frequency": login_days,
        "resource_access_count": beh_dense[:, :, 1],
        "forum_participation": beh_dense[:, :, 4],
        "time_on_learning_materials": clicks,
        "n_active_sessions": beh_dense[:, :, 2],
        "vle_interaction_frequency": interaction_freq,
        "week_number": week_grid,
        "time_since_last_login": gap,
        "assignment_submission_delay": aca_dense[:, :, 3],
        "weekly_engagement_trend": trend,
        "rolling_activity_mean": rolling,
        "consecutive_inactive_weeks": gap,
    }
    for name, arr in fill.items():
        seq[:, :, ALL_FEATURES.index(name)] = arr.astype(np.float32)

    results = si_idx.loc[key_tuples, "final_result"].to_numpy()
    # "At risk" = Fail or Withdrawn. A student who withdraws is academically at risk by
    # definition; restricting the label to Fail alone drops the disengagement signal that
    # dominates OULAD and caps ROC-AUC near 0.83.
    y = np.array([1 if r in ("Fail", "Withdrawn") else 0 for r in results], dtype=np.int64)

    meta = pd.DataFrame({
        "code_module": [k[0] for k in keys],
        "code_presentation": [k[1] for k in keys],
        "id_student": [k[2] for k in keys],
        "final_result": results,
        "is_risk": y,
    })
    for c in STATIC_COLS:
        meta[c] = si_idx.loc[key_tuples, c].to_numpy()

    return seq, y, meta, maps


def normalise(X: np.ndarray) -> tuple[np.ndarray, dict]:
    flat = X.reshape(-1, X.shape[-1])
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return ((X - lo) / span).astype(np.float32), {"min": lo.tolist(), "max": hi.tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_raw()
    X, y, meta, maps = assemble(tables)
    Xs, scaler = normalise(X)

    np.save(OUT_DIR / "X.npy", Xs)
    np.save(OUT_DIR / "y.npy", y)
    meta.to_csv(OUT_DIR / "metadata.csv", index=False)
    (OUT_DIR / "scaler.json").write_text(
        json.dumps({"features": ALL_FEATURES, "groups": FEATURE_GROUPS, **scaler}, indent=2),
        encoding="utf-8")
    (OUT_DIR / "mappings.json").write_text(json.dumps(maps, indent=2), encoding="utf-8")

    print(f"sequences : {Xs.shape}  (students x {N_WEEKS} weeks x {N_FEATURES} features)")
    print(f"labels    : at-risk {y.sum():,} ({y.mean()*100:.2f}%) | not at-risk {len(y)-y.sum():,}")
    print(f"modules   : {meta['code_module'].nunique()} | presentations: {meta['code_presentation'].nunique()}")


if __name__ == "__main__":
    main()
