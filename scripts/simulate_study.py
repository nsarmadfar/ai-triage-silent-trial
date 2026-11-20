#!/usr/bin/env python
"""Simulate an AI triage model for POLE testing in endometrial cancer, with a known answer.

The "model" here is not a neural network. It is a score per patient whose
behaviour I control, so that I can check whether the validation steps find
what I planted:

* a development cohort (one centre, scanner A) and four external centres,
  each with its own case mix, scanner and staining;
* a staining/scanner shift that moves all scores of a centre up or down
  (calibration breaks, ranking stays the same);
* a noisier scanner in one centre (ranking gets worse too);
* POLEmut tumours with non-endometrioid histology look less like POLEmut,
  so the model scores them lower (misses should concentrate there);
* MMRd tumours share morphology with POLEmut (many lymphocytes), so the
  model scores them higher (false positives should concentrate there);
* no effect of age, so the analysis should find none;
* a 12-month prospective silent trial in four centres, where one centre
  replaces its scanner in month 7.

Usage: python scripts/simulate_study.py <out_dir> <seed>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Molecular class probabilities by histotype and grade (POLEmut, MMRd, p53abn, NSMP).
# Rough shape of the published distribution, not exact numbers from one study.
CLASS_P = {
    ("endometrioid", "low"): [0.06, 0.28, 0.04, 0.62],
    ("endometrioid", "high"): [0.14, 0.35, 0.15, 0.36],
    ("non-endometrioid", "high"): [0.03, 0.08, 0.70, 0.19],
}
CLASSES = ["POLEmut", "MMRd", "p53abn", "NSMP"]

# How the model scores each class (on the logit scale, before centre effects).
TRUTH = {
    "intercept": -3.0,
    "class_effect": {"POLEmut": 3.0, "MMRd": 0.9, "p53abn": -0.5, "NSMP": 0.0},
    "high_grade_effect": 0.2,
    "pole_non_endometrioid_effect": -1.3,
    "age_effect_per_10y": 0.0,
    "noise_sd": 1.0,
}

# Centres. shift = added to every logit (stain/scanner), noise = extra SD.
CENTRES = {
    "DEV": {"n": 1600, "non_endo": 0.15, "high_grade_endo": 0.25, "age_mean": 64, "shift": 0.0, "noise_sd": 1.0},
    "E1":  {"n": 500,  "non_endo": 0.15, "high_grade_endo": 0.25, "age_mean": 65, "shift": 0.0, "noise_sd": 1.0},
    "E2":  {"n": 500,  "non_endo": 0.12, "high_grade_endo": 0.22, "age_mean": 67, "shift": -0.6, "noise_sd": 1.0},
    "E3":  {"n": 400,  "non_endo": 0.30, "high_grade_endo": 0.30, "age_mean": 61, "shift": -0.3, "noise_sd": 1.5},
    "E4":  {"n": 300,  "non_endo": 0.20, "high_grade_endo": 0.28, "age_mean": 58, "shift": 0.5, "noise_sd": 1.0},
}
CENTRE_INFO = {
    "DEV": "development centre, scanner A",
    "E1": "Dutch academic centre, scanner A",
    "E2": "Dutch general hospital, scanner B, paler stain",
    "E3": "centre abroad, older scanner (noisier images)",
    "E4": "centre abroad, darker stain",
}

# Silent trial: which retrospective centre each trial site is, and cases per month.
TRIAL = {
    "S1": {"as": "DEV", "per_month": 30},
    "S2": {"as": "E2", "per_month": 25},
    "S3": {"as": "E3", "per_month": 20},
    "S4": {"as": "E4", "per_month": 15},
}
TRIAL_MONTHS = 12
SCANNER_CHANGE = {"site": "S2", "month": 7, "extra_shift": -1.0}


def patients(rng, n, c):
    non_endo = rng.random(n) < c["non_endo"]
    high = np.where(non_endo, True, rng.random(n) < c["high_grade_endo"])
    histotype = np.where(non_endo, "non-endometrioid", "endometrioid")
    grade = np.where(high, "high", "low")
    mol = np.empty(n, dtype=object)
    for key, p in CLASS_P.items():
        idx = (histotype == key[0]) & (grade == key[1])
        mol[idx] = rng.choice(CLASSES, size=idx.sum(), p=p)
    age = np.clip(rng.normal(c["age_mean"], 9, n), 30, 92).round()
    stage = np.where(rng.random(n) < np.where(high, 0.35, 0.12), "III-IV", "I-II")
    return pd.DataFrame({"age": age, "histotype": histotype, "grade": grade,
                         "stage": stage, "mol_class": mol})


def model_logit(rng, df, shift, noise_sd):
    t = TRUTH
    lp = (t["intercept"] + df.mol_class.map(t["class_effect"]).to_numpy()
          + t["high_grade_effect"] * (df.grade == "high").to_numpy()
          + t["pole_non_endometrioid_effect"] * ((df.mol_class == "POLEmut") &
                                                 (df.histotype == "non-endometrioid")).to_numpy()
          + t["age_effect_per_10y"] * (df.age.to_numpy() - 65) / 10)
    return lp + shift + rng.normal(0, noise_sd, len(df))


def main(out_dir, seed):
    rng = np.random.default_rng(int(seed))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    retro = []
    for name, c in CENTRES.items():
        df = patients(rng, c["n"], c)
        df.insert(0, "centre", name)
        df["model_logit"] = model_logit(rng, df, c["shift"], c["noise_sd"])
        retro.append(df)
    retro = pd.concat(retro, ignore_index=True)
    retro.insert(1, "patient_id", [f"R{i:05d}" for i in range(len(retro))])
    retro["pole"] = (retro.mol_class == "POLEmut").astype(int)
    retro.round({"model_logit": 4}).to_csv(out / "retrospective.tsv", sep="\t", index=False)

    trial = []
    for site, s in TRIAL.items():
        c = CENTRES[s["as"]]
        for month in range(1, TRIAL_MONTHS + 1):
            n = rng.poisson(s["per_month"])
            df = patients(rng, n, c)
            shift = c["shift"]
            if site == SCANNER_CHANGE["site"] and month >= SCANNER_CHANGE["month"]:
                shift += SCANNER_CHANGE["extra_shift"]
            df["model_logit"] = model_logit(rng, df, shift, c["noise_sd"])
            df.insert(0, "month", month)
            df.insert(0, "retro_centre", s["as"])
            df.insert(0, "site", site)
            trial.append(df)
    trial = pd.concat(trial, ignore_index=True)
    trial.insert(3, "patient_id", [f"S{i:05d}" for i in range(len(trial))])
    trial["pole"] = (trial.mol_class == "POLEmut").astype(int)
    trial.round({"model_logit": 4}).to_csv(out / "silent_trial.tsv", sep="\t", index=False)

    truth = {"seed": int(seed), "model": TRUTH, "centres": CENTRES, "centre_info": CENTRE_INFO,
             "trial": TRIAL, "scanner_change": SCANNER_CHANGE, "class_p": {f"{k[0]}/{k[1]}": v for k, v in CLASS_P.items()}}
    json.dump(truth, open(out / "truth.json", "w"), indent=2)
    print(f"retrospective: {len(retro)} patients, {retro.pole.sum()} POLEmut; "
          f"silent trial: {len(trial)} patients, {trial.pole.sum()} POLEmut")


if __name__ == "__main__":
    main(*sys.argv[1:3])
