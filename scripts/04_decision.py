#!/usr/bin/env python
"""Is triage worth it? Decision curves and a simple cost comparison.

Decision curve: net benefit of "test everyone", "test no one" and "test when
the model says p >= pt", over a range of threshold probabilities pt. A pt of
0.02 means you would accept about 49 unnecessary DNA tests to find one POLEmut.

Costs per 1,000 patients for "test everyone" against "AI triage with the
locked threshold", with the assumed costs in config/settings.yaml. A missed
POLEmut patient is counted as the expected cost of adjuvant therapy she did
not need. Also: how high that cost would have to be before triage stops
saving money, and how the saving changes with the price of the DNA test.

Usage: python scripts/04_decision.py <settings.yaml> <data_dir> <out_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import threshold_for_sensitivity, triage_stats


def net_benefit(y, test, pt):
    n = len(y)
    tp = (test & (y == 1)).sum()
    fp = (test & (y == 0)).sum()
    return tp / n - fp / n * pt / (1 - pt)


def costs_per_1000(s, c):
    test_all = 1000 * c["dna_test_eur"]
    referred = 1000 * s["referral_rate"]
    missed = s["missed_per_1000"]
    triage = (1000 * c["scan_and_ai_eur"] + referred * c["dna_test_eur"]
              + missed * c["missed_pole_overtreatment_p"] * c["overtreatment_eur"])
    saving_before_misses = test_all - 1000 * c["scan_and_ai_eur"] - referred * c["dna_test_eur"]
    breakeven = (saving_before_misses / (missed * c["missed_pole_overtreatment_p"])
                 if missed > 0 else np.inf)
    return {"cost_test_all": test_all, "cost_triage": triage, "saving": test_all - triage,
            "breakeven_overtreatment_eur": breakeven}


def main(settings_path, data_dir, out_dir):
    allcfg = yaml.safe_load(open(settings_path))
    c = allcfg["costs"]
    out = Path(out_dir)
    df = pd.read_csv(out / "retrospective_scored.tsv", sep="\t")
    dev = df[df.centre == "DEV"]
    thr = threshold_for_sensitivity(dev.pole, dev.p, allcfg["thresholds"]["target_sensitivity"])
    ext = df[df.centre != "DEV"]
    y = ext.pole.to_numpy()

    pts = np.round(np.arange(0.005, 0.201, 0.005), 3)
    nb = pd.DataFrame({"pt": pts,
                       "test_all": [net_benefit(y, np.ones(len(y), bool), p) for p in pts],
                       "model": [net_benefit(y, ext.p.to_numpy() >= p, p) for p in pts],
                       "locked_threshold": [net_benefit(y, ext.p.to_numpy() >= thr, p) for p in pts]})
    nb["test_none"] = 0.0
    nb.round(5).to_csv(out / "decision_curve.tsv", sep="\t", index=False)

    rows = []
    for name, g in [("external pooled", ext)] + list(ext.groupby("centre")):
        s = triage_stats(g.pole, g.p, thr)
        rows.append({"cohort": name, "tests_avoided": s["tests_avoided"], "missed_per_1000": s["missed_per_1000"],
                     **costs_per_1000(s, c)})
    cost = pd.DataFrame(rows)
    cost.round({"tests_avoided": 3, "missed_per_1000": 1, "cost_test_all": 0, "cost_triage": 0, "saving": 0, "breakeven_overtreatment_eur": 0}).to_csv(out / "costs_per_1000.tsv", sep="\t", index=False)

    s = triage_stats(ext.pole, ext.p, thr)
    sens = []
    for price in [100, 200, 300, 400, 600]:
        cc = dict(c, dna_test_eur=price)
        sens.append({"dna_test_eur": price, **costs_per_1000(s, cc)})
    pd.DataFrame(sens).round(1).to_csv(out / "costs_vs_test_price.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(nb.pt, nb.test_all, label="test everyone")
    ax.plot(nb.pt, nb.model, label="test if model p >= pt")
    ax.plot(nb.pt, nb.locked_threshold, label=f"locked triage threshold (p >= {thr:.3f})", ls="--")
    ax.plot(nb.pt, nb.test_none, color="grey", label="test no one")
    ax.set(xlabel="threshold probability pt", ylabel="net benefit (POLEmut found per patient)",
           ylim=(-0.02, y.mean() + 0.01), title="Decision curve, pooled external centres")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "decision_curve.png", dpi=130)

    print(nb[nb.pt.isin([0.01, 0.02, 0.05, 0.1])].round(4).to_string(index=False))
    print(cost.round({"tests_avoided": 3, "missed_per_1000": 1}).to_string(index=False))
    print(pd.DataFrame(sens).round(0).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
