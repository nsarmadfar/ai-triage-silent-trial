#!/usr/bin/env python
"""Choose the triage threshold and test how well it travels to other centres.

Rule-out triage: patients with a predicted probability below the threshold
skip the DNA test. The threshold is set on the development cohort so that
95% of POLEmut patients still get tested.

In each external centre I compare three ways to use that threshold:

  fixed     the development threshold as it is;
  recal     recalibration-in-the-large on the first 150 local cases, which
            needs their DNA results (shifts the threshold by the local
            calibration intercept);
  quantile  no DNA results needed: shift the threshold by the difference
            between the local and development median of the raw score.

The local set is drawn many times, and each strategy is evaluated on the
remaining patients of the centre. After that: who are the patients the
model misses, and who are the false positives?

Usage: python scripts/02_thresholds.py <settings.yaml> <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import threshold_for_sensitivity, triage_stats, wilson


def local_intercept(y, p):
    """Calibration intercept on a small local set; 0 if it cannot be estimated."""
    if y.sum() == 0 or y.sum() == len(y):
        return 0.0
    m = sm.GLM(y.astype(float), np.ones((len(y), 1)), family=sm.families.Binomial(),
               offset=logit(np.clip(p, 1e-6, 1 - 1e-6))).fit()
    return float(np.clip(m.params[0], -3, 3))


def main(settings_path, data_dir, out_dir):
    cfg = yaml.safe_load(open(settings_path))["thresholds"]
    out = Path(out_dir)
    df = pd.read_csv(out / "retrospective_scored.tsv", sep="\t")
    locked = json.load(open(out / "locked_model.json"))
    rng = np.random.default_rng(2)

    dev = df[df.centre == "DEV"]
    thr = threshold_for_sensitivity(dev.pole, dev.p, cfg["target_sensitivity"])
    dev_median_raw = dev.model_logit.median()

    fixed = []
    for c, g in df.groupby("centre", sort=False):
        fixed.append({"centre": c, **triage_stats(g.pole, g.p, thr)})
    fixed = pd.DataFrame(fixed)
    fixed.insert(1, "threshold", thr)
    fixed.round(4).to_csv(out / "threshold_fixed.tsv", sep="\t", index=False)

    # Local adaptation, repeated over random local sets
    rows = []
    k = cfg["local_set_size"]
    for c, g in df[df.centre != "DEV"].groupby("centre", sort=False):
        g = g.reset_index(drop=True)
        for r in range(cfg["n_local_repeats"]):
            idx = rng.permutation(len(g))
            loc, rest = g.iloc[idx[:k]], g.iloc[idx[k:]]
            d = local_intercept(loc.pole.to_numpy(), loc.p.to_numpy())
            thr_recal = expit(logit(thr) - d)
            shift = loc.model_logit.median() - dev_median_raw
            thr_q = expit(locked["a"] + locked["b"] * ((logit(thr) - locked["a"]) / locked["b"] + shift))
            for name, t in [("fixed", thr), ("recal", thr_recal), ("quantile", thr_q)]:
                s = triage_stats(rest.pole, rest.p, t)
                rows.append({"centre": c, "repeat": r, "strategy": name, "local_pole": int(loc.pole.sum()),
                             "sensitivity": s["sensitivity"], "tests_avoided": s["tests_avoided"]})
    rep = pd.DataFrame(rows)
    summ = (rep.groupby(["centre", "strategy"], sort=False)
            .agg(mean_sensitivity=("sensitivity", "mean"),
                 sens_p05=("sensitivity", lambda x: x.quantile(0.05)),
                 share_below_090=("sensitivity", lambda x: (x < 0.90).mean()),
                 mean_tests_avoided=("tests_avoided", "mean"),
                 median_local_pole=("local_pole", "median"))
            .reset_index())
    summ.round(4).to_csv(out / "threshold_local_adaptation.tsv", sep="\t", index=False)

    # Who is missed, who is referred for nothing (pooled external, fixed threshold)
    ext = df[df.centre != "DEV"].copy()
    ext["referred"] = ext.p >= thr
    ext["age_group"] = pd.cut(ext.age, [0, 59, 70, 120], labels=["<60", "60-70", ">70"])
    sub = []
    for col in ["histotype", "grade", "stage", "age_group"]:
        for v, g in ext[ext.pole == 1].groupby(col, observed=True):
            s, lo, hi = wilson(int(g.referred.sum()), len(g))
            sub.append({"subgroup": f"{col}={v}", "n_pole": len(g), "sensitivity": s, "sens_lo": lo, "sens_hi": hi})
    sub = pd.DataFrame(sub)
    sub.round(4).to_csv(out / "sensitivity_by_subgroup.tsv", sep="\t", index=False)

    fp = (ext[ext.pole == 0].groupby("mol_class")
          .agg(n=("referred", "size"), referred=("referred", "sum")).reset_index())
    fp["referral_rate"] = fp.referred / fp.n
    fp["share_of_false_positives"] = fp.referred / fp.referred.sum()
    fp.round(4).to_csv(out / "false_positives_by_class.tsv", sep="\t", index=False)

    pole = ext[ext.pole == 1]
    X = sm.add_constant(pd.DataFrame({"age_per_10y": (pole.age - 65) / 10,
                                      "non_endometrioid": (pole.histotype == "non-endometrioid").astype(float)}))
    m = sm.GLM((~pole.referred).astype(float), X, family=sm.families.Binomial()).fit()
    missed_model = pd.DataFrame({"term": m.params.index, "log_odds_missed": m.params.values,
                                 "lo": m.conf_int()[0].values, "hi": m.conf_int()[1].values, "p": m.pvalues.values})
    missed_model.round(4).to_csv(out / "missed_vs_age_histotype.tsv", sep="\t", index=False)
    pole[~pole.referred][["centre", "patient_id", "age", "histotype", "grade", "stage", "p"]] \
        .sort_values("p").round(4).to_csv(out / "missed_pole.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    order = ["fixed", "recal", "quantile"]
    centres = summ.centre.unique()
    w = 0.25
    for i, s in enumerate(order):
        d = summ[summ.strategy == s].set_index("centre").loc[centres]
        ax.bar(np.arange(len(centres)) + (i - 1) * w, d.mean_sensitivity, w, label=s,
               yerr=[np.clip(d.mean_sensitivity - d.sens_p05, 0, None), np.zeros(len(d))], capsize=3)
    ax.axhline(cfg["target_sensitivity"], color="grey", ls="--", lw=1)
    ax.set(xticks=np.arange(len(centres)), xticklabels=centres, ylim=(0.5, 1.02),
           ylabel="sensitivity on the rest of the centre",
           title=f"Threshold strategies ({cfg['n_local_repeats']} local sets of {k} cases; bar = mean, whisker = 5th percentile)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "threshold_strategies.png", dpi=130)

    print(f"threshold (p) = {thr:.4f}")
    print(fixed[["centre", "n", "n_pole", "sensitivity", "sens_lo", "tests_avoided", "missed_per_1000"]].round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print(sub.round(3).to_string(index=False))
    print(fp.round(3).to_string(index=False))
    print(missed_model.round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
