"""Part A: equivalence-class risk on real people (ACS 2023 1-year PUMS, California).

Treats the PUMS person file as a stand-in for a released de-identified
table and asks how many rows are unique on fields that HIPAA Safe Harbor
would let a dataset keep (age under 90, sex, race, a region of 20k+
people, plus clinical-ish flags).
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reidcheck import risk_report  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "psam_p06.csv"
OUT = ROOT / "results"

COLS = ["AGEP", "SEX", "RAC1P", "HISP", "PUMA", "MAR", "SCHL", "HINS3", "HINS4",
        "DEAR", "DEYE", "DREM", "DPHY", "DDRS", "DOUT", "PWGTP"]


def load() -> pd.DataFrame:
    df = pd.read_csv(RAW, usecols=COLS, dtype=str)
    df["PWGTP"] = df["PWGTP"].astype(int)
    df["AGE90"] = df["AGEP"].astype(int).clip(upper=90)  # Safe Harbor: 90+ pooled
    df["AGE5"] = (df["AGE90"] // 5) * 5
    df["HISPANIC"] = (df["HISP"] != "01").astype(int)
    df["SCHL4"] = pd.cut(df["SCHL"].fillna("0").astype(int), [-1, 15, 19, 20, 24],
                         labels=["lt_hs", "hs_some", "assoc", "ba_plus"]).astype(str)
    return df


LADDER = [
    ("1 age, sex", ["AGE90", "SEX"]),
    ("2 + race, Hispanic", ["AGE90", "SEX", "RAC1P", "HISPANIC"]),
    ("3 + region (PUMA)", ["AGE90", "SEX", "RAC1P", "HISPANIC", "PUMA"]),
    ("4 + marital status", ["AGE90", "SEX", "RAC1P", "HISPANIC", "PUMA", "MAR"]),
    ("5 + education", ["AGE90", "SEX", "RAC1P", "HISPANIC", "PUMA", "MAR", "SCHL"]),
    ("6 + Medicare, Medicaid, 6 disability flags",
     ["AGE90", "SEX", "RAC1P", "HISPANIC", "PUMA", "MAR", "SCHL",
      "HINS3", "HINS4", "DEAR", "DEYE", "DREM", "DPHY", "DDRS", "DOUT"]),
]

FULL = LADDER[-1][1]
MITIGATIONS = [
    ("6 as is", FULL),
    ("6, age in 5-year bands", [c if c != "AGE90" else "AGE5" for c in FULL]),
    ("6, age bands + 4 education groups",
     [{"AGE90": "AGE5", "SCHL": "SCHL4"}.get(c, c) for c in FULL]),
    ("6, age bands + 4 edu groups + no region",
     [{"AGE90": "AGE5", "SCHL": "SCHL4"}.get(c, c) for c in FULL if c != "PUMA"]),
]


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    rows = []
    for name, cols in LADDER:
        r = risk_report(df, cols, weight="PWGTP")
        rows.append({"set": name, **r})
    ladder = pd.DataFrame(rows)
    ladder.to_csv(OUT / "pums_ladder.csv", index=False)

    rows = []
    for name, cols in MITIGATIONS:
        r = risk_report(df, cols, weight="PWGTP")
        rows.append({"set": name, **r})
    mit = pd.DataFrame(rows)
    mit.to_csv(OUT / "pums_mitigations.csv", index=False)

    # Dataset size: a single health system's file is smaller than a state.
    rows = []
    for size in [5_000, 20_000, 100_000, len(df)]:
        for name, cols in [LADDER[2], LADDER[-1], MITIGATIONS[-1]]:
            vals = []
            for seed in range(3):
                sub = df if size == len(df) else df.sample(size, random_state=seed)
                vals.append(risk_report(sub, cols)["pct_unique"])
                if size == len(df):
                    break
            rows.append({"rows": size, "set": name, "pct_unique": sum(vals) / len(vals)})
    sizes = pd.DataFrame(rows)
    sizes.to_csv(OUT / "pums_size_sweep.csv", index=False)

    # Over-65 only (a Medicare-age population)
    old = df[df["AGE90"] >= 65]
    r65 = risk_report(old, FULL, weight="PWGTP")
    json.dump({"rows_total": len(df), "rows_65plus": len(old), "full_set_65plus": r65},
              open(OUT / "pums_meta.json", "w"), indent=2)

    pd.set_option("display.width", 200)
    print(ladder.round(2).to_string(index=False))
    print(mit.round(2).to_string(index=False))
    print(sizes.round(2).to_string(index=False))
    print("65+:", {k: round(v, 2) for k, v in r65.items()})


if __name__ == "__main__":
    main()
