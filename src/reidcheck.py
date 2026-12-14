"""Small re-identification risk toolkit.

Two checks:
  1. Equivalence-class (k-anonymity) risk for a table and a set of
     quasi-identifier columns.
  2. Set-linkage risk for longitudinal records: if an attacker knows a
     person's demographics plus k of their codes, how many records match?
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Hashable, Iterable, List, Optional, Sequence, Set

import numpy as np
import pandas as pd


def class_sizes(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    """Size of each row's equivalence class on `cols` (k for that row)."""
    if not cols:
        return pd.Series(len(df), index=df.index)
    return df.groupby(list(cols), dropna=False, observed=True)[list(cols)[0]].transform("size")


def risk_report(df: pd.DataFrame, cols: Sequence[str], weight: Optional[str] = None) -> Dict[str, float]:
    """Prosecutor-model risk metrics for one quasi-identifier set.

    pct_unique   share of records alone in their class (k = 1)
    pct_k_lt5    share with k < 5
    pct_k_lt11   share with k < 11 (CMS small-cell rule)
    avg_risk     mean of 1/k (expected re-identification rate if the
                 attacker knows each target is in the file)
    n_classes    number of distinct classes
    If `weight` is given, also the share of records whose estimated
    population class size (sum of weights) is under 100 people.
    """
    k = class_sizes(df, cols)
    out = {
        "n": int(len(df)),
        "n_classes": int(df.groupby(list(cols), dropna=False, observed=True).ngroups) if cols else 1,
        "pct_unique": float((k == 1).mean() * 100),
        "pct_k_lt5": float((k < 5).mean() * 100),
        "pct_k_lt11": float((k < 11).mean() * 100),
        "avg_risk": float((1.0 / k).mean()),
    }
    if weight is not None:
        w = df.groupby(list(cols), dropna=False, observed=True)[weight].transform("sum")
        out["pct_est_pop_lt100"] = float((w < 100).mean() * 100)
    return out


class SetLinker:
    """Match targets on demographics key plus a known subset of codes."""

    def __init__(self, demo_keys: Dict[Hashable, Hashable], code_sets: Dict[Hashable, Set[Hashable]]):
        self.ids = [i for i in demo_keys if i in code_sets]
        self.demo = {i: demo_keys[i] for i in self.ids}
        self.codes = {i: code_sets[i] for i in self.ids}
        self.by_demo: Dict[Hashable, Set[Hashable]] = defaultdict(set)
        self.by_code: Dict[Hashable, Set[Hashable]] = defaultdict(set)
        for i in self.ids:
            self.by_demo[self.demo[i]].add(i)
            for c in self.codes[i]:
                self.by_code[c].add(i)

    def matches(self, demo_key: Optional[Hashable], known: Iterable[Hashable]) -> int:
        """Number of records consistent with the attacker's knowledge."""
        known = list(known)
        pools: List[Set[Hashable]] = []
        if demo_key is not None:
            pools.append(self.by_demo.get(demo_key, set()))
        for c in known:
            pools.append(self.by_code.get(c, set()))
        if not pools:
            return len(self.ids)
        pools.sort(key=len)
        cur = set(pools[0])
        for p in pools[1:]:
            cur &= p
            if not cur:
                break
        return len(cur)

    def uniqueness(self, k_known: int, use_demo: bool = True, n_targets: int = 5000, seed: int = 0) -> Dict[str, float]:
        """Share of eligible targets (with >= k_known codes) that match exactly one record."""
        rng = random.Random(seed)
        eligible = [i for i in self.ids if len(self.codes[i]) >= k_known]
        if not eligible:
            return {"k_known": k_known, "eligible": 0, "sampled": 0, "pct_unique": float("nan"), "pct_le5": float("nan"), "median_matches": float("nan")}
        targets = eligible if len(eligible) <= n_targets else rng.sample(eligible, n_targets)
        counts = []
        for t in targets:
            known = rng.sample(sorted(self.codes[t], key=str), k_known) if k_known else []
            counts.append(self.matches(self.demo[t] if use_demo else None, known))
        counts = np.array(counts)
        return {
            "k_known": k_known,
            "eligible": len(eligible),
            "sampled": len(targets),
            "pct_unique": float((counts == 1).mean() * 100),
            "pct_le5": float((counts <= 5).mean() * 100),
            "median_matches": float(np.median(counts)),
        }
