import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reidcheck import SetLinker, class_sizes, risk_report  # noqa: E402


def toy():
    return pd.DataFrame({
        "age": [30, 30, 30, 41, 41, 77],
        "sex": ["F", "F", "M", "M", "M", "F"],
        "w": [10, 10, 10, 50, 50, 200],
    })


def test_class_sizes():
    assert class_sizes(toy(), ["age", "sex"]).tolist() == [2, 2, 1, 2, 2, 1]
    assert class_sizes(toy(), []).tolist() == [6] * 6


def test_risk_report():
    r = risk_report(toy(), ["age", "sex"], weight="w")
    assert r["n"] == 6 and r["n_classes"] == 4
    assert abs(r["pct_unique"] - 100 * 2 / 6) < 1e-9
    assert r["pct_k_lt5"] == 100.0
    assert abs(r["avg_risk"] - (0.5 * 4 + 1 * 2) / 6) < 1e-9
    # weighted cells: 20, 10, 100, 200 -> rows under 100: two at 20, one at 10
    assert abs(r["pct_est_pop_lt100"] - 50.0) < 1e-9


def test_set_linker():
    demo = {"a": "F70", "b": "F70", "c": "M70", "d": "F70"}
    codes = {"a": {"x", "y"}, "b": {"x", "z"}, "c": {"x", "y"}, "d": {"x"}}
    s = SetLinker(demo, codes)
    assert s.matches("F70", []) == 3
    assert s.matches("F70", ["x"]) == 3
    assert s.matches("F70", ["y"]) == 1
    assert s.matches(None, ["x", "y"]) == 2
    assert s.matches("F70", ["nope"]) == 0
    r = s.uniqueness(1, use_demo=True, n_targets=100, seed=1)
    assert r["eligible"] == 4 and 0 <= r["pct_unique"] <= 100
