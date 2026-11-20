#!/usr/bin/env python
"""Analyse the prospective silent trial and monitor the model month by month.

In a silent trial the model runs on every new slide, but nobody sees its
output and every patient still gets the DNA test. That gives the true
sensitivity of the triage rule on new patients, without any risk to them.

Two ways to notice that something goes wrong:

  label-free   the mean raw score of a site's cases each month, compared with
               the same centre's retrospective cases. Available right away.
  label-based  sensitivity over the last three months of DNA results. The
               results arrive one month later, and POLEmut is rare, so this
               is slow.

The model is used as it was locked. Each site starts with the development
threshold, lowered (never raised) by a label-free shift from its own
retrospective cases.
At the end: how many POLEmut patients a silent trial needs to show that
sensitivity is above 90%.

Usage: python scripts/03_silent_trial.py <settings.yaml> <data_dir> <out_dir>
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import apply_locked, threshold_for_sensitivity, triage_stats, wilson


def main(settings_path, data_dir, out_dir):
    allcfg = yaml.safe_load(open(settings_path))
    cfg = allcfg["silent_trial"]
    target = allcfg["thresholds"]["target_sensitivity"]
    out = Path(out_dir)
    locked = json.load(open(out / "locked_model.json"))
    retro = pd.read_csv(out / "retrospective_scored.tsv", sep="\t")
    trial = pd.read_csv(Path(data_dir) / "silent_trial.tsv", sep="\t")
    trial["p"] = apply_locked(trial.model_logit, locked)
    dev = retro[retro.centre == "DEV"]
    thr = threshold_for_sensitivity(dev.pole, dev.p, target)

    # Per-site threshold before the trial starts: shift by the difference in median
    # raw score between that centre's retrospective cases and the development cohort
    # (no DNA results needed), but only ever downwards. A rule-out test should not
    # become less sensitive because of an adjustment made without labels.
    site_thr = {}
    for site, g in trial.groupby("site"):
        r = retro[retro.centre == g.retro_centre.iloc[0]]
        shift = r.model_logit.median() - dev.model_logit.median()
        raw_thr = (logit(thr) - locked["a"]) / locked["b"]
        site_thr[site] = min(thr, float(expit(locked["a"] + locked["b"] * (raw_thr + shift))))
    trial["threshold"] = trial.site.map(site_thr)
    trial["referred"] = trial.p >= trial.threshold
    pd.DataFrame({"site": list(site_thr), "threshold": list(site_thr.values())}).round(5) \
        .to_csv(out / "silent_trial_thresholds.tsv", sep="\t", index=False)

    # Monthly monitoring
    rows = []
    for site, g in trial.groupby("site"):
        base = retro[retro.centre == g.retro_centre.iloc[0]].model_logit
        prev_z = 0.0
        for m in range(1, trial.month.max() + 1):
            cur = g[g.month == m]
            z = (cur.model_logit.mean() - base.mean()) / (base.std() / np.sqrt(len(cur)))
            free_flag = abs(z) >= cfg["z_flag_single"] or (abs(z) >= cfg["z_flag_double"] and abs(prev_z) >= cfg["z_flag_double"]
                                                           and np.sign(z) == np.sign(prev_z))
            prev_z = z
            # labels known at the end of month m: months <= m - delay, last `rolling_months` of them
            last = m - cfg["result_delay_months"]
            win = g[(g.month <= last) & (g.month > last - cfg["rolling_months"])]
            k, n = int((win.referred & (win.pole == 1)).sum()), int(win.pole.sum())
            sens, lo, hi = wilson(k, n)
            rows.append({"site": site, "month": m, "n": len(cur), "mean_logit": cur.model_logit.mean(), "z": z,
                         "referral_rate": cur.referred.mean(), "label_free_flag": bool(free_flag),
                         "label_window_pole": n, "rolling_sensitivity": sens, "rolling_sens_hi": hi,
                         "label_flag": bool(n > 0 and hi < target)})
    mon = pd.DataFrame(rows)
    mon.round(4).to_csv(out / "silent_trial_monitoring.tsv", sep="\t", index=False)

    first = []
    for site, g in mon.groupby("site"):
        ff = g[g.label_free_flag].month
        lf = g[g.label_flag].month
        first.append({"site": site, "label_free_flag_months": ",".join(map(str, ff)) or "-",
                      "first_label_free_flag": ff.min() if len(ff) else np.nan,
                      "label_flag_months": ",".join(map(str, lf)) or "-",
                      "first_label_flag": lf.min() if len(lf) else np.nan})
    first = pd.DataFrame(first)
    first.to_csv(out / "silent_trial_flags.tsv", sep="\t", index=False)

    # Performance of the triage rule in the trial
    perf = [{"site": "all", "period": "months 1-12", **triage_stats(trial.pole, trial.p, trial.threshold.to_numpy())}]
    for site, g in trial.groupby("site"):
        perf.append({"site": site, "period": "months 1-12", **triage_stats(g.pole, g.p, site_thr[site])})
    truth = json.load(open(Path(data_dir) / "truth.json"))
    sc = truth["scanner_change"]
    g = trial[trial.site == sc["site"]]
    for label, part in [(f"months 1-{sc['month'] - 1}", g[g.month < sc["month"]]),
                        (f"months {sc['month']}-12", g[g.month >= sc["month"]])]:
        perf.append({"site": sc["site"], "period": label, **triage_stats(part.pole, part.p, site_thr[sc["site"]])})
    perf = pd.DataFrame(perf)
    perf.round(4).to_csv(out / "silent_trial_performance.tsv", sep="\t", index=False)

    # Sample size: POLEmut patients needed so the lower 95% bound is above a floor
    ss = []
    for true_sens in [0.95, 0.97]:
        for floor in [0.85, 0.90]:
            n = next(n for n in range(5, 2000) if wilson(round(true_sens * n), n)[1] >= floor)
            ss.append({"true_sensitivity": true_sens, "lower_bound_above": floor, "pole_needed": n,
                       "patients_needed_at_7pct": int(np.ceil(n / 0.07))})
    pd.DataFrame(ss).to_csv(out / "silent_trial_sample_size.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for site, g in mon.groupby("site"):
        l, = ax[0].plot(g.month, g.z, "o-", ms=4, label=site)
        f = g[g.label_free_flag]
        ax[0].scatter(f.month, f.z, s=110, facecolors="none", edgecolors=l.get_color(), lw=1.5)
        ax[1].plot(g.month, g.rolling_sensitivity, "o-", ms=4, color=l.get_color(), label=site)
    for a in ax:
        a.axvline(sc["month"] - 0.5, color="grey", ls=":", lw=1)
    ax[0].axhline(-cfg["z_flag_single"], color="grey", ls="--", lw=1)
    ax[0].axhline(cfg["z_flag_single"], color="grey", ls="--", lw=1)
    ax[0].set(xlabel="month", ylabel="z (monthly mean score vs retrospective)",
              title="Label-free: score drift (circles = flag)")
    ax[1].axhline(target, color="grey", ls="--", lw=1)
    ax[1].set(xlabel="month of report", ylabel="sensitivity, last 3 months of results",
              title="Label-based: rolling sensitivity", ylim=(0, 1.05))
    for a in ax:
        a.legend(fontsize=8)
        a.set_xticks(range(1, 13))
    fig.tight_layout()
    fig.savefig(out / "silent_trial_monitoring.png", dpi=130)

    print(first.to_string(index=False))
    print(perf[["site", "period", "n", "n_pole", "sensitivity", "sens_lo", "sens_hi", "tests_avoided"]].round(3).to_string(index=False))
    print(pd.DataFrame(ss).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
