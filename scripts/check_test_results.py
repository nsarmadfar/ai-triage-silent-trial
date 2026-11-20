#!/usr/bin/env python
"""Compare the results with what was planted in the simulation.

Each check prints PASS or FAIL. The script exits with an error if any check fails.

Usage: python scripts/check_test_results.py <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import pandas as pd

Z_RATIO = 2.576 / 1.96   # widen a 95% interval to 99%


def ci99(est, lo, hi):
    return est - (est - lo) * Z_RATIO, est + (hi - est) * Z_RATIO


def main(data_dir, out_dir):
    out = Path(out_dir)
    truth = json.load(open(Path(data_dir) / "truth.json"))
    v = pd.read_csv(out / "validation_by_centre.tsv", sep="\t").set_index("centre")
    fixed = pd.read_csv(out / "threshold_fixed.tsv", sep="\t").set_index("centre")
    loc = pd.read_csv(out / "threshold_local_adaptation.tsv", sep="\t").set_index(["centre", "strategy"])
    sub = pd.read_csv(out / "sensitivity_by_subgroup.tsv", sep="\t").set_index("subgroup")
    fp = pd.read_csv(out / "false_positives_by_class.tsv", sep="\t").set_index("mol_class")
    mm = pd.read_csv(out / "missed_vs_age_histotype.tsv", sep="\t").set_index("term")
    mon = pd.read_csv(out / "silent_trial_monitoring.tsv", sep="\t")
    nb = pd.read_csv(out / "decision_curve.tsv", sep="\t").set_index("pt")
    cost = pd.read_csv(out / "costs_per_1000.tsv", sep="\t").set_index("cohort")
    sc = truth["scanner_change"]

    checks = []

    def check(desc, ok, detail=""):
        checks.append(bool(ok))
        print(f"{'PASS' if ok else 'FAIL'}  {desc}  {detail}")

    print("-- Validation")
    check("development AUC between 0.90 and 0.99", 0.90 <= v.loc["DEV", "auc"] <= 0.99, f"({v.loc['DEV', 'auc']:.3f})")
    e1 = v.loc["E1"]
    lo, hi = ci99(e1.cal_intercept, e1.cal_intercept_lo, e1.cal_intercept_hi)
    check("E1 (same scanner, no shift): calibration intercept 99% CI contains 0", lo <= 0 <= hi,
          f"({e1.cal_intercept:.2f} [{lo:.2f}, {hi:.2f}])")
    lo, hi = ci99(e1.cal_slope, e1.cal_slope_lo, e1.cal_slope_hi)
    check("E1: calibration slope 99% CI contains 1", lo <= 1 <= hi, f"({e1.cal_slope:.2f} [{lo:.2f}, {hi:.2f}])")
    e2 = v.loc["E2"]
    check("E2 (paler stain, shift -0.6): model predicts too low, intercept CI above 0", e2.cal_intercept_lo > 0,
          f"({e2.cal_intercept:.2f} [{e2.cal_intercept_lo:.2f}, {e2.cal_intercept_hi:.2f}])")
    check("E2: ranking survives the shift, AUC >= 0.90", e2.auc >= 0.90, f"({e2.auc:.3f})")
    e3 = v.loc["E3"]
    check("E3 (noisy scanner): calibration slope CI below 1", e3.cal_slope_hi < 1,
          f"({e3.cal_slope:.2f} [{e3.cal_slope_lo:.2f}, {e3.cal_slope_hi:.2f}])")
    check("E3: AUC lower than in E1 and development", e3.auc < min(e1.auc, v.loc["DEV", "auc"]), f"({e3.auc:.3f})")
    check("E4 (darker stain, shift +0.5): model predicts too high, intercept below 0", v.loc["E4", "cal_intercept"] < 0,
          f"({v.loc['E4', 'cal_intercept']:.2f})")

    print("-- Thresholds")
    check("development sensitivity at the threshold >= 0.95", fixed.loc["DEV", "sensitivity"] >= 0.95,
          f"({fixed.loc['DEV', 'sensitivity']:.3f})")
    check("development: 65-85% of DNA tests avoided", 0.65 <= fixed.loc["DEV", "tests_avoided"] <= 0.85,
          f"({fixed.loc['DEV', 'tests_avoided']:.3f})")
    check("E2: label-free quantile shift gives higher sensitivity than the fixed threshold",
          loc.loc[("E2", "quantile"), "mean_sensitivity"] > loc.loc[("E2", "fixed"), "mean_sensitivity"],
          f"({loc.loc[('E2', 'fixed'), 'mean_sensitivity']:.3f} -> {loc.loc[('E2', 'quantile'), 'mean_sensitivity']:.3f})")
    e3best = max(loc.loc[("E3", s), "mean_sensitivity"] for s in ["fixed", "recal", "quantile"])
    check("E3: no threshold strategy reaches 0.95 when the images are noisy", e3best < 0.95, f"(best {e3best:.3f})")

    print("-- Who is missed, who is referred")
    se, sn = sub.loc["histotype=endometrioid", "sensitivity"], sub.loc["histotype=non-endometrioid", "sensitivity"]
    check("POLEmut with non-endometrioid histology are missed more often", sn < se, f"({sn:.2f} vs {se:.2f})")
    check("non-endometrioid raises the odds of a miss (log-odds above 0)", mm.loc["non_endometrioid", "log_odds_missed"] > 0,
          f"({mm.loc['non_endometrioid', 'log_odds_missed']:.2f}, p = {mm.loc['non_endometrioid', 'p']:.3f})")
    check("age has no effect on misses (p > 0.01)", mm.loc["age_per_10y", "p"] > 0.01,
          f"({mm.loc['age_per_10y', 'log_odds_missed']:.2f}, p = {mm.loc['age_per_10y', 'p']:.2f})")
    r_mmr, r_nsmp = fp.loc["MMRd", "referral_rate"], fp.loc["NSMP", "referral_rate"]
    check("MMRd tumours are referred more than twice as often as NSMP", r_mmr > 2 * r_nsmp, f"({r_mmr:.2f} vs {r_nsmp:.2f})")

    print("-- Silent trial")
    s2 = mon[mon.site == sc["site"]]
    first = s2[(s2.month >= sc["month"]) & s2.label_free_flag].month.min()
    check(f"scanner change at {sc['site']} in month {sc['month']} flagged label-free within 2 months",
          first <= sc["month"] + 1, f"(month {first})")
    false_flags = int(mon[(mon.site != sc["site"]) | (mon.month < sc["month"])].label_free_flag.sum())
    check("at most one false label-free flag in all other site-months", false_flags <= 1, f"({false_flags})")
    pre, post = s2[s2.month < sc["month"]], s2[s2.month >= sc["month"]]
    drop = (post.mean_logit * post.n).sum() / post.n.sum() - (pre.mean_logit * pre.n).sum() / pre.n.sum()
    check(f"mean raw score at {sc['site']} drops by the planted {abs(sc['extra_shift']):.1f} (within 0.5)",
          abs(drop - sc["extra_shift"]) < 0.5, f"({drop:.2f})")
    rr_pre = (pre.referral_rate * pre.n).sum() / pre.n.sum()
    rr_post = (post.referral_rate * post.n).sum() / post.n.sum()
    check(f"{sc['site']} refers fewer patients after the scanner change", rr_post < rr_pre, f"({rr_pre:.2f} -> {rr_post:.2f})")

    print("-- Decision and costs")
    check("model beats 'test everyone' in net benefit at pt 0.02 and 0.05",
          all(nb.loc[p, "model"] > nb.loc[p, "test_all"] for p in [0.02, 0.05]))
    check("triage saves money in the pooled external cohorts", cost.loc["external pooled", "saving"] > 0,
          f"({cost.loc['external pooled', 'saving']:.0f} EUR per 1,000)")

    n_fail = len(checks) - sum(checks)
    print(f"\n{sum(checks)} of {len(checks)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main(*sys.argv[1:3])
