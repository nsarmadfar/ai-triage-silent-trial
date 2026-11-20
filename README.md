# ai-triage-silent-trial

Validating an AI triage model for POLE testing in endometrial cancer before it is used in the clinic: external validation in several centres, choosing and moving the decision threshold, a simulated silent trial with drift monitoring, and a simple cost comparison.

## Why

Endometrial cancer is classified into four molecular groups: POLEmut, MMRd, p53abn and NSMP. Patients with a POLE mutation have an excellent prognosis and can often skip adjuvant therapy. Only a DNA test can confirm the mutation, and many hospitals cannot run it for every patient. Deep learning models can predict the molecular group from an H&E slide (Fremond et al. 2023 used more than 2,000 slides from the PORTEC trials and other cohorts). The LUMC group now wants to use such a model, POLARIX, as a first screen: only patients the model flags go on to the DNA test.

Building the model is only half of the work. Before it can rule out a DNA test for a real patient, someone has to show that it still works in another hospital with another scanner and another staining protocol, where to put the threshold, what to do when it does not travel, how to notice when something changes after go-live, and whether it saves money at all. This repository is my attempt at that chain, written from scratch so I understand each step.

I do not have whole-slide images or a real model, and no public data set has model scores and POLE results from several centres. So I simulated a model whose behaviour I control and planted the problems I expected, then checked whether the analysis finds them.

## Questions

1. Does the locked model keep its discrimination and calibration in four external centres with different scanners, stains and case mix?
2. Where should the rule-out threshold be, and how many DNA tests does it save?
3. When the threshold does not travel, can a new centre fix it with its first 150 cases, with or without their DNA results?
4. Which patients does the model miss, and which ones does it send to the DNA test for nothing?
5. In a prospective silent trial, how fast can a scanner change be noticed, with and without waiting for DNA results?
6. How many POLEmut patients does a silent trial need to show that sensitivity is high enough?
7. Is triage cheaper than testing everyone, and how sure can we be of that?

## Approach

```
Raw model output per slide
     │
     ▼
Lock: logistic calibration fitted on the
development cohort only, then frozen
     │
     ├─► External validation (4 centres)
     │     AUC + bootstrap CI, calibration
     │     intercept and slope, O/E ratio
     │
     ├─► Rule-out threshold: 95% sensitivity on
     │   the development cohort
     │     ├─ tests avoided, missed POLEmut
     │     ├─ new centre, first 150 cases:
     │     │    fixed / recalibrate with DNA
     │     │    results / shift by median score
     │     └─ misses by histotype, grade, age;
     │        false positives by class
     │
     ├─► Silent trial: 12 months, 4 sites
     │     ├─ label-free: monthly mean score
     │     │   vs the centre's own baseline
     │     ├─ label-based: rolling sensitivity,
     │     │   DNA results one month later
     │     └─ sample size for a lower bound
     │
     └─► Decision curve, costs per 1,000
         patients, break-even point
```

**Locking the model.** The development cohort is the only place where anything is fitted. After that the calibration and the threshold are frozen, and every external centre gets exactly the same model. Otherwise the external numbers would partly be fitted to the centre they are supposed to test.

**Calibration, not only AUC.** A stain or scanner shift moves all scores of a centre up or down. The ranking of patients stays the same, so the AUC hardly changes, but a fixed threshold now cuts in a different place. For a rule-out test that is the part that matters. I report the calibration intercept (are the predictions too high or too low overall) and slope (are they too extreme), as Van Calster et al. (2019) recommend.

**Never raise a threshold without labels.** Shifting the threshold by the difference in median score between a new centre and the development cohort needs no DNA results. But a different case mix also moves the median. In the silent trial I therefore only let this adjustment lower the threshold. Referring a few extra patients costs money; missing a POLEmut patient costs her an unnecessary treatment.

### The simulation

`scripts/simulate_study.py` builds:

* a development cohort of 1,600 patients and four external centres of 300 to 500 patients, each with its own share of non-endometrioid tumours, grade and age;
* molecular groups drawn by histotype and grade (POLEmut about 7% overall, more often in high-grade endometrioid tumours);
* a model score per patient that depends on the molecular group, plus noise;
* a 12-month silent trial in four sites, about 90 new patients a month, where every patient also gets the DNA test.

`scripts/check_test_results.py` compares the output with what was planted:

| Planted | What the analysis has to do |
| --- | --- |
| E1: same scanner as development | calibration intercept close to 0 and slope close to 1 |
| E2: paler stain, all scores 0.6 lower on the logit scale | intercept above 0 (model predicts too low), AUC still high |
| E3: older scanner, extra noise | slope below 1 and a lower AUC; no threshold strategy can repair it |
| E4: darker stain, scores 0.5 higher | intercept below 0 (model predicts too high), more referrals |
| POLEmut with non-endometrioid histology look less like POLEmut | misses concentrate there |
| MMRd tumours share morphology with POLEmut | false positives concentrate there |
| no effect of age | no age effect on misses |
| site S2 replaces its scanner in month 7 (scores 1.0 lower) | flag within two months, without false flags elsewhere; fewer referrals afterwards |

## How to run

```bash
conda env create -f environment.yml
conda activate ai-triage-silent-trial

./run_pipeline.sh          # about half a minute
SEED=7 ./run_pipeline.sh   # another simulated study
```

Thresholds, monitoring rules and the assumed costs are in `config/settings.yaml`. The simulation keeps its own parameters in `scripts/simulate_study.py`, so the analysis cannot see them.

## Output

| File | Content |
| --- | --- |
| `results/test/locked_model.json` | calibration fitted on the development cohort |
| `validation_by_centre.tsv`, `calibration_roc.png` | AUC, calibration intercept and slope per centre |
| `validation_subgroups.tsv` | AUC by histotype, score distribution by molecular group |
| `threshold_fixed.tsv` | sensitivity, tests avoided and misses with the locked threshold |
| `threshold_local_adaptation.tsv`, `threshold_strategies.png` | three ways to adapt the threshold in a new centre |
| `sensitivity_by_subgroup.tsv`, `missed_vs_age_histotype.tsv`, `missed_pole.tsv` | who is missed |
| `false_positives_by_class.tsv` | who is referred without a POLE mutation |
| `silent_trial_*.tsv`, `silent_trial_monitoring.png` | per-site thresholds, monthly monitoring, flags, performance, sample size |
| `decision_curve.tsv`, `decision_curve.png` | net benefit of testing everyone, no one, or by the model |
| `costs_per_1000.tsv`, `costs_vs_test_price.tsv` | cost comparison and break-even point |

## What this does not do

* **The model is simulated.** There are no images and no neural network here. The point is to test the validation steps on problems I planted. Real slides will have problems I did not think of: tissue folds, pen marks, a slide from another block than the one that was sequenced.
* **Domain shift is one number per centre.** In reality a scanner or stain change can hit some tumour types harder than others. Stain normalisation or fine-tuning on local slides would be tried before moving thresholds.
* **The DNA test is treated as the truth.** In reality POLE sequencing also has failures and variants of unknown significance, which would need their own category.
* **The costs are my assumptions.** €300 for the DNA test, €25 for scanning and running the model, and €12,000 for adjuvant therapy given to half of the missed POLEmut patients. They show how the comparison works, not what it would be in a Dutch hospital. A proper analysis would use real costs and QALYs, and a health economist.
* **Monitoring watches the mean score only.** A change that hurts only the POLEmut slides, without moving the average, would not be seen until the DNA results came in.

## Results on the simulated study

With the default seed: 3,300 patients in the retrospective cohorts (238 POLEmut) and 1,062 in the silent trial (75 POLEmut).

**External validation.**

| centre | n (POLEmut) | AUC (95% CI) | calibration intercept | calibration slope |
| --- | --- | --- | --- | --- |
| development | 1,600 (117) | 0.97 (0.95-0.98) | 0 (fitted) | 1 (fitted) |
| E1 same scanner | 500 (43) | 0.98 (0.97-0.99) | 0.19 (-0.28 to 0.65) | 1.19 (0.85-1.52) |
| E2 paler stain | 500 (28) | 0.97 (0.94-0.99) | 0.73 (0.16 to 1.29) | 0.93 (0.66-1.20) |
| E3 noisy scanner | 400 (28) | 0.89 (0.82-0.95) | -0.50 (-1.10 to 0.09) | 0.50 (0.35-0.65) |
| E4 darker stain | 300 (22) | 0.93 (0.87-0.98) | -1.13 (-1.78 to -0.49) | 0.72 (0.48-0.96) |

E2 is the case I worried about most. Its AUC is as good as in the development centre, so a validation that reports only AUC would call it a success. But the model predicts too low there, and that matters for a threshold. With only 22 to 43 POLEmut per centre, every interval is wide.

![calibration and ROC](results/test/calibration_roc.png)

**Threshold.** The threshold that keeps 95% sensitivity in the development cohort is p = 0.021. It sends 27% of patients to the DNA test, so 73% of tests are avoided, and misses 5 of 117 POLEmut patients.

| centre | sensitivity (95% CI) | tests avoided | missed per 1,000 patients |
| --- | --- | --- | --- |
| E1 | 1.00 (0.92-1.00) | 72% | 0 |
| E2 | 0.89 (0.73-0.96) | 84% | 6 |
| E3 | 0.79 (0.61-0.90) | 76% | 15 |
| E4 | 0.95 (0.78-0.99) | 55% | 3 |

E2 avoids more tests than the development centre, which looks good, but only because the whole score distribution moved down and POLEmut patients fall below the threshold too. E4 is the opposite: safe, but it refers 45% of patients.

**Adapting the threshold in a new centre.** I drew 500 random sets of 150 local cases per centre and evaluated each strategy on the remaining patients.

| centre | fixed | recalibrate with DNA results | shift by median score |
| --- | --- | --- | --- |
| E2 | 0.89 | 0.93 | 0.96 |
| E3 | 0.79 | 0.77 | 0.84 |
| E4 | 0.95 | 0.91 | 0.89 |

(mean sensitivity on the rest of the centre)

I expected recalibration with DNA results to be the best. It was not. 150 cases contain only about 9 to 13 POLEmut patients, so the local intercept is noisy, and in one draw out of five it still left E2 below 90%. The label-free median shift worked best for E2, where the only problem was a shift. In E4 it went the wrong way: E4 has more non-endometrioid tumours, which have low scores, so the median dropped for a reason that has nothing to do with the stain, and the threshold moved up. That is why the silent trial only lets it move the threshold down. In E3 nothing helped. Noise mixes POLEmut and other patients, and no threshold can separate them again.

![threshold strategies](results/test/threshold_strategies.png)

**Who is missed, who is referred for nothing.** In the pooled external centres, sensitivity was 0.94 for endometrioid tumours and 0.69 for non-endometrioid tumours (13 patients, 4 missed). In a logistic model, non-endometrioid histology raised the odds of a miss (log-odds 1.98, p = 0.007) and age had no effect (p = 0.59). Of the patients referred without a POLE mutation, 54% were MMRd, although MMRd is only a quarter of the cohort: 42% of MMRd patients were referred against 15% of NSMP. Fremond et al. saw the same overlap between POLEmut and MMRd morphology. For the clinic this is not all bad: those patients get a DNA test, and their MMR status is known anyway from immunohistochemistry.

**Silent trial.** Each site started with the locked threshold, lowered by the median shift where needed (S2 to p = 0.005, S3 to 0.012). Over 12 months the triage rule found 72 of 75 POLEmut patients (sensitivity 0.96, 0.89-0.99) and avoided 71% of DNA tests.

The scanner change at S2 in month 7 was flagged by the label-free monitor in month 7 itself (z = -3.1), and in every month after that. There were no flags at the other sites or before the change. S2 referred 27% of patients before the change and 8% after. The label-based check never flagged it with this seed. S2 had only 9 POLEmut patients after the change and 8 were still found, so from DNA results alone there was nothing to see yet, while the model was sending almost nobody to the test.

![silent trial monitoring](results/test/silent_trial_monitoring.png)

**Sample size.** To show that sensitivity is above 90% (lower bound of the 95% Wilson interval), with a true sensitivity of 95%, a silent trial needs 127 POLEmut patients, about 1,800 patients at 7% prevalence. If the true sensitivity is 97%, 69 POLEmut patients are enough. The 75 in this simulated trial give a lower bound of 0.89.

**Decision curve.** Testing by the model gives more net benefit than testing everyone over the whole range I looked at (threshold probability 0.005 to 0.2). The locked triage threshold does too from 0.01 on, that is, as soon as you would not accept about a hundred extra DNA tests to find one more POLEmut patient.

![decision curve](results/test/decision_curve.png)

**Costs.** With my assumed costs, triage costs €140,000 per 1,000 patients in the pooled external centres against €300,000 for testing everyone. The saving survives as long as treating a missed POLEmut patient unnecessarily costs less than €66,000. In E3, with 15 missed patients per 1,000, the break-even point falls to €27,000. At €100 per DNA test the saving almost disappears (€13,000 per 1,000 patients).

**Does it hold up with other simulated studies?** I ran the checks with ten other seeds. The first time, five of them failed at least one check, so I went through them:

* In three studies the development cohort avoided 80-84% of tests, outside the 65-80% I had written down. The threshold is the 6th lowest score among about 117 POLEmut patients, so it moves a lot between studies. I widened the range to 65-85%, but the point stays: the threshold itself is uncertain.
* In three studies the E1 calibration interval missed 0 or 1, more often than a 95% interval should. The interval ignores that the locked calibration was itself estimated on 117 POLEmut patients. I now check with a 99% interval.
* In one study the non-endometrioid effect on misses had p above 0.05. With around 13 non-endometrioid POLEmut patients that is no surprise. The check now asks only for the right direction.
* The silent trial checks failed in three studies. At first every site used the locked threshold as it was. S2 is the hospital with the paler stain, so it was already missing POLEmut patients before the scanner change (in seed 1, 6 of 10 found in the first half year), and the label-based check flagged that old problem in month 7. That is when I added the label-free lowering of the threshold per site. It helped, but in the same three studies the label-based check still flagged at the same time as or before the label-free one, again because of misses from before the change. So the check itself was wrong: it assumed S2 was fine until month 7. I replaced it with checks on what the scanner change should do: the mean score drops by about 1.0 and fewer patients are referred. I also dropped "sensitivity drops after the change". With 7 to 16 POLEmut patients per half year at S2, it did not drop in two studies.
* After that, nine of ten studies pass all 22 checks. In seed 2, age came out associated with misses (p = 0.005), although I planted no age effect. I left that failure in. With about 10 missed patients, a few older women among them are enough, and a real study would face the same.

Over the ten studies:

| | mean | range |
| --- | --- | --- |
| AUC, development | 0.97 | 0.95-0.98 |
| tests avoided, development | 77% | 68-84% |
| E2 sensitivity: fixed / median shift | 0.85 / 0.94 | |
| E3 sensitivity, best strategy | 0.86 | 0.76-0.95 |
| scanner change flagged in month | 7.2 | 7-8 |
| silent trial sensitivity, all sites | 0.90 | 0.82-0.94 |
| silent trial tests avoided | 77% | 66-84% |

The default seed was lucky. Over ten studies, the silent trial reached on average 0.90, not the 0.95 the threshold was built for. Part of that is E3, which no threshold can fix. Part of it is that a threshold set at exactly 95% on one cohort gives less in new patients. For a real rule-out test I would set the threshold on the lower confidence bound, or aim for 97%, and accept fewer tests avoided.

## References

* Fremond S, Andani S, Barkey Wolf J, et al. (2023) Interpretable deep learning model to predict the molecular classification of endometrial cancer from haematoxylin and eosin-stained whole-slide images: a combined analysis of the PORTEC randomised trials and clinical cohorts. *Lancet Digit Health* 5(2).
* Van Calster B, McLernon DJ, van Smeden M, et al. (2019) Calibration: the Achilles heel of predictive analytics. *BMC Med* 17:230.
* Vickers AJ, Elkin EB (2006) Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making* 26:565-574.
* Kwong JCC, Erdman L, Khondker A, et al. (2022) The silent trial: the bridge between bench-to-bedside clinical AI applications. *Front Digit Health* 4:929508.
* Steyerberg EW (2019) *Clinical Prediction Models*, 2nd edition. Springer.
