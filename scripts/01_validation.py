#!/usr/bin/env python
"""Lock the model on the development cohort and validate it in four external centres.

1. Fix the calibration on the development cohort (logistic regression of POLE
   status on the raw model output). From here on this mapping is frozen: an
   external centre gets exactly the same model.
2. Per cohort: AUC with a bootstrap interval, calibration intercept and slope,
   observed/expected ratio, and a calibration plot.
3. AUC by histotype and the score distribution by molecular class in the
   pooled external cohorts.

Usage: python scripts/01_validation.py <settings.yaml> <data_dir> <out_dir>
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
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import apply_locked, auc_ci, calibration


def main(settings_path, data_dir, out_dir):
    cfg = yaml.safe_load(open(settings_path))["validation"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    df = pd.read_csv(Path(data_dir) / "retrospective.tsv", sep="\t")

    dev = df[df.centre == "DEV"]
    fit = sm.GLM(dev.pole, sm.add_constant(dev.model_logit), family=sm.families.Binomial()).fit()
    locked = {"a": float(fit.params.iloc[0]), "b": float(fit.params.iloc[1])}
    json.dump(locked, open(out / "locked_model.json", "w"), indent=2)
    df["p"] = apply_locked(df.model_logit, locked)
    df.to_csv(out / "retrospective_scored.tsv", sep="\t", index=False)

    rows = []
    for c, g in df.groupby("centre", sort=False):
        auc, lo, hi = auc_ci(g.pole, g.p, cfg["n_boot"], rng)
        rows.append({"centre": c, "n": len(g), "n_pole": int(g.pole.sum()), "prevalence": g.pole.mean(),
                     "auc": auc, "auc_lo": lo, "auc_hi": hi, **calibration(g.pole, g.p)})
    res = pd.DataFrame(rows)
    res["note"] = np.where(res.centre == "DEV", "apparent (model was calibrated here)", "external")
    res.round(4).to_csv(out / "validation_by_centre.tsv", sep="\t", index=False)

    ext = df[df.centre != "DEV"]
    sub = []
    for h, g in ext.groupby("histotype"):
        if g.pole.sum() >= 3:
            auc, lo, hi = auc_ci(g.pole, g.p, cfg["n_boot"], rng)
        else:
            auc = lo = hi = np.nan
        sub.append({"group": f"histotype={h}", "n": len(g), "n_pole": int(g.pole.sum()), "auc": auc, "auc_lo": lo, "auc_hi": hi})
    for m, g in ext.groupby("mol_class"):
        sub.append({"group": f"mol_class={m}", "n": len(g), "n_pole": int(g.pole.sum()),
                    "median_p": g.p.median(), "q90_p": g.p.quantile(0.9)})
    pd.DataFrame(sub).round(4).to_csv(out / "validation_subgroups.tsv", sep="\t", index=False)

    # Plots: calibration per centre and ROC
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.6))
    colours = dict(zip(res.centre, plt.cm.tab10.colors))
    for c, g in df.groupby("centre", sort=False):
        bins = pd.qcut(g.p, cfg["calibration_bins"], duplicates="drop")
        cal = g.groupby(bins, observed=True).agg(pred=("p", "mean"), obs=("pole", "mean"))
        ax[0].plot(cal.pred, cal.obs, "o-", color=colours[c], label=c, ms=4)
        fpr, tpr, _ = roc_curve(g.pole, g.p)
        a = res.set_index("centre").loc[c, "auc"]
        ax[1].plot(fpr, tpr, color=colours[c], label=f"{c} (AUC {a:.2f})")
    ax[0].plot([0, 1], [0, 1], color="grey", lw=1)
    ax[0].set(xlabel="predicted probability of POLEmut", ylabel="observed share POLEmut",
              title="Calibration (deciles of predicted risk)", xlim=(0, 0.8), ylim=(0, 0.8))
    ax[1].plot([0, 1], [0, 1], color="grey", lw=1)
    ax[1].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "calibration_roc.png", dpi=130)

    print(res[["centre", "n", "n_pole", "auc", "auc_lo", "auc_hi", "cal_intercept", "cal_slope", "o_e_ratio"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
