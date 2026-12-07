"""EDA for OULAD to fix the feature pipeline, label definition and cohort size."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")


def main() -> None:
    si = pd.read_csv(RAW / "studentInfo.csv")
    reg = pd.read_csv(RAW / "studentRegistration.csv")
    sa = pd.read_csv(RAW / "studentAssessment.csv")
    vle = pd.read_csv(RAW / "studentVle.csv")
    vle_meta = pd.read_csv(RAW / "vle.csv")
    courses = pd.read_csv(RAW / "courses.csv")
    assessments = pd.read_csv(RAW / "assessments.csv")

    print("=== presentation lengths ===")
    print(courses.to_string())

    print("\n=== final_result by presentation ===")
    tab = si.pivot_table(
        index=["code_module", "code_presentation"],
        columns="final_result",
        values="id_student",
        aggfunc="count",
        fill_value=0,
    )
    tab["n"] = tab.sum(axis=1)
    tab["fail_or_withdrawn_pct"] = (
        (tab.get("Fail", 0) + tab.get("Withdrawn", 0)) / tab["n"] * 100
    )
    print(tab.to_string())

    print("\n=== overall at-risk rates ===")
    n = len(si)
    for label, mask in {
        "Fail only": si["final_result"] == "Fail",
        "Fail+Withdrawn": si["final_result"].isin(["Fail", "Withdrawn"]),
        "Withdrawn only": si["final_result"] == "Withdrawn",
    }.items():
        print(f"  {label:16s} {mask.sum():>7,} ({mask.mean()*100:.2f}%)")

    print("\n=== registered (no unregistration) ===")
    never_unreg = reg["date_unregistration"].isna()
    print(f"  never unregistered: {never_unreg.sum():,} / {len(reg):,}")

    print("\n=== vle week_from/week_to ===")
    wk_from = pd.to_numeric(vle_meta["week_from"], errors="coerce")
    wk_to = pd.to_numeric(vle_meta["week_to"], errors="coerce")
    print("  week_from:", wk_from.min(), wk_from.max(), "non-null:", wk_from.notna().sum())
    print("  week_to:  ", wk_to.min(), wk_to.max(), "non-null:", wk_to.notna().sum())
    print("  activity_type:", vle_meta["activity_type"].value_counts().to_dict())

    print("\n=== assessment calendar (assessments table) ===")
    a = assessments.copy()
    a["date_num"] = pd.to_numeric(a["date"], errors="coerce")
    print(a.groupby("assessment_type")["date_num"].describe().to_string())
    print("\n  dates per presentation (sample):")
    for cp, g in list(a.groupby("code_presentation"))[:3]:
        print(f"    {cp}: {sorted(g['date_num'].dropna().tolist())}")

    print("\n=== studentAssessment score ===")
    print(sa["score"].describe().to_string())
    print("  banked:", sa["is_banked"].sum(), "missing score:", sa["score"].isna().sum())

    print("\n=== VLE coverage: how many students active within day 0..83 (12 periods) ===")
    vle_d = vle[pd.to_numeric(vle["date"], errors="coerce").notna()].copy()
    vle_d["date"] = pd.to_numeric(vle_d["date"])
    for cutoff in (84, 120, 150, 200):
        s = set(vle_d.loc[vle_d["date"].between(0, cutoff), "id_student"].unique())
        print(f"  cutoff {cutoff:3d} days -> {len(s):,} students with VLE activity")

    print("\n=== students with >=1 assessment in first 84 days ===")
    sa_d = sa.copy()
    sa_d["date_submitted"] = pd.to_numeric(sa_d["date_submitted"], errors="coerce")
    s = set(sa_d.loc[sa_d["date_submitted"].between(0, 84), "id_student"].unique())
    print(f"  {len(s):,} students")

    print("\n=== students present in BOTH vle(0..200) and assessment(0..200) ===")
    vset = set(vle_d.loc[vle_d["date"].between(0, 200), "id_student"].unique())
    aset = set(sa_d.loc[sa_d["date_submitted"].between(0, 200), "id_student"].unique())
    both = vset & aset
    print(f"  {len(both):,} students")
    sub = si[si["id_student"].isin(both)]
    risky = sub["final_result"].isin(["Fail", "Withdrawn"]).mean()
    print(f"  at-risk rate within that intersection: {risky*100:.2f}%")

    print("\n=== id_student uniqueness (student x presentation) ===")
    print("  studentInfo unique (mod,pres,student):",
          si.drop_duplicates(["code_module", "code_presentation", "id_student"]).shape[0])
    print("  studentInfo unique id_student:", si["id_student"].nunique())


if __name__ == "__main__":
    main()
