"""Small helpers shared by the analysis scripts."""
import numpy as np
import statsmodels.api as sm
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def wilson(k, n, level=0.95):
    """Wilson interval for a proportion k/n."""
    if n == 0:
        return np.nan, np.nan, np.nan
    z = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def auc_ci(y, s, n_boot, rng):
    """AUC with a percentile bootstrap interval, resampling within cases and controls."""
    y = np.asarray(y)
    s = np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    est = roc_auc_score(y, s)
    boots = []
    for _ in range(n_boot):
        bp = rng.choice(pos, len(pos))
        bn = rng.choice(neg, len(neg))
        boots.append(roc_auc_score(np.r_[np.ones(len(bp)), np.zeros(len(bn))], np.r_[bp, bn]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi


def calibration(y, p):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope.

    Intercept > 0: the model predicts too low risks in this cohort; < 0: too high.
    Slope < 1: predictions are too extreme (spread too wide); > 1: too timid.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    m0 = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit()
    m1 = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit()
    ci0 = m0.conf_int()[0]
    ci1 = m1.conf_int()[1]
    return {"cal_intercept": m0.params[0], "cal_intercept_lo": ci0[0], "cal_intercept_hi": ci0[1],
            "cal_slope": m1.params[1], "cal_slope_lo": ci1[0], "cal_slope_hi": ci1[1],
            "o_e_ratio": y.mean() / np.mean(p)}


def apply_locked(model_logit, locked):
    """Probability from the raw model output, with the calibration fixed on the development cohort."""
    return expit(locked["a"] + locked["b"] * np.asarray(model_logit))


def triage_stats(y, p, thr):
    """Rule-out triage: a patient goes to the DNA test when p >= thr."""
    y = np.asarray(y)
    refer = np.asarray(p) >= thr
    tp = int((refer & (y == 1)).sum())
    npos = int((y == 1).sum())
    sens, lo, hi = wilson(tp, npos)
    return {"n": len(y), "n_pole": npos, "referred": int(refer.sum()),
            "referral_rate": refer.mean(), "tests_avoided": 1 - refer.mean(),
            "sensitivity": sens, "sens_lo": lo, "sens_hi": hi,
            "missed_pole": npos - tp,
            "missed_per_1000": 1000 * (npos - tp) / len(y),
            "specificity": ((~refer) & (y == 0)).sum() / max(1, (y == 0).sum())}


def threshold_for_sensitivity(y, p, target):
    """Highest threshold that still keeps sensitivity >= target in (y, p)."""
    pos = np.sort(np.asarray(p)[np.asarray(y) == 1])
    k = int(np.floor((1 - target) * len(pos)))   # positives we are allowed to miss
    return pos[k]
