"""Part B: longitudinal set-linkage risk on CMS DE-SynPUF Sample 1.

Each beneficiary becomes (demographics key, set of diagnosis codes from
2008-2010 inpatient and outpatient claims). The attacker knows the
target's demographics plus k of their codes, e.g. from a hospital stay
they heard about. How often does that single out one record?

SynPUF is synthetic. CMS built it so it cannot identify real people, so
these numbers show how the method behaves on claims-shaped data, not a
real-world re-identification rate.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reidcheck import SetLinker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
BENE = RAW / "DE1_0_2008_Beneficiary_Summary_File_Sample_1.csv"
CLAIMS = [RAW / "DE1_0_2008_to_2010_Inpatient_Claims_Sample_1.csv",
          RAW / "DE1_0_2008_to_2010_Outpatient_Claims_Sample_1.csv"]
DX = [f"ICD9_DGNS_CD_{i}" for i in range(1, 11)]


def load_bene() -> pd.DataFrame:
    b = pd.read_csv(BENE, dtype=str)
    b["BYEAR"] = b["BENE_BIRTH_DT"].str[:4]
    return b


def load_dx() -> pd.DataFrame:
    parts = []
    for f in CLAIMS:
        c = pd.read_csv(f, usecols=["DESYNPUF_ID", "CLM_FROM_DT"] + DX, dtype=str)
        long = c.melt(id_vars=["DESYNPUF_ID", "CLM_FROM_DT"], value_vars=DX, value_name="code").dropna(subset=["code"])
        parts.append(long[["DESYNPUF_ID", "CLM_FROM_DT", "code"]])
    d = pd.concat(parts, ignore_index=True)
    d["year"] = d["CLM_FROM_DT"].str[:4]
    d["code3"] = d["code"].str[:3]  # ICD-9 category (V/E codes keep their letter)
    return d


def code_sets(d: pd.DataFrame, col: str, with_year: bool = False, keep=None):
    sets = defaultdict(set)
    vals = (d[col] + "@" + d["year"]) if with_year else d[col]
    for pid, v, raw in zip(d["DESYNPUF_ID"], vals, d[col]):
        if keep is None or raw in keep:
            sets[pid].add(v)
    return sets


def main():
    OUT.mkdir(exist_ok=True)
    b = load_bene()
    d = load_dx()
    pids = set(d["DESYNPUF_ID"])
    b = b[b["DESYNPUF_ID"].isin(pids)]
    demo_full = dict(zip(b["DESYNPUF_ID"], zip(b["BYEAR"], b["BENE_SEX_IDENT_CD"], b["BENE_RACE_CD"], b["SP_STATE_CODE"], b["BENE_COUNTY_CD"])))
    demo_state = dict(zip(b["DESYNPUF_ID"], zip(b["BYEAR"], b["BENE_SEX_IDENT_CD"], b["BENE_RACE_CD"], b["SP_STATE_CODE"])))

    # How rare are codes? Patients per code.
    per_code = d.groupby("code")["DESYNPUF_ID"].nunique()
    per_code3 = d.groupby("code3")["DESYNPUF_ID"].nunique()

    meta = {
        "beneficiaries_with_claims": len(b),
        "claim_dx_mentions": int(len(d)),
        "distinct_codes": int(per_code.size),
        "distinct_code3": int(per_code3.size),
        "codes_used_by_lt11_patients_pct": float((per_code < 11).mean() * 100),
        "median_codes_per_patient": float(d.groupby("DESYNPUF_ID")["code"].nunique().median()),
        "median_code3_per_patient": float(d.groupby("DESYNPUF_ID")["code3"].nunique().median()),
    }

    # Suppress codes held by fewer than 11 patients (CMS small-cell rule).
    common = set(per_code[per_code >= 11].index)
    d_supp_share = float(d["code"].isin(common).mean() * 100)
    meta["mentions_kept_after_lt11_suppression_pct"] = d_supp_share

    variants = [
        ("full codes, demo incl. county", demo_full, code_sets(d, "code")),
        ("full codes, demo with state only", demo_state, code_sets(d, "code")),
        ("full codes, no demographics", None, code_sets(d, "code")),
        ("full codes + year, demo state", demo_state, code_sets(d, "code", with_year=True)),
        ("3-digit category, demo state", demo_state, code_sets(d, "code3")),
        ("3-digit category, no demographics", None, code_sets(d, "code3")),
        ("rare codes (<11 pts) dropped, demo state", demo_state, code_sets(d, "code", keep=common)),
    ]
    rows = []
    for name, demo, sets in variants:
        linker = SetLinker(demo if demo is not None else {p: 0 for p in sets}, sets)
        for k in [0, 1, 2, 3, 5]:
            r = linker.uniqueness(k, use_demo=demo is not None, n_targets=4000, seed=7)
            rows.append({"variant": name, **r})
            print(name, r, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "synpuf_linkage.csv", index=False)
    json.dump(meta, open(OUT / "synpuf_meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
