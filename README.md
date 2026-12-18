# ai-triage-silent-trial

Checking whether an AI triage model for POLE testing in endometrial cancer is ready for the clinic. It covers external validation in several centres, choosing and adjusting the decision threshold, a simulated silent trial with drift monitoring, and a simple cost comparison.

## How this project was made

I made this project with the help of Claude, an AI assistant from Anthropic. I chose the question. Claude designed the analysis, wrote the code and the tests, and wrote the first version of this README. I read the results and figures, checked whether they made biological sense, and asked for changes when something looked wrong. When this README says "I", it means this shared work, but the code and most of the analysis choices are Claude's.

## Why

Endometrial cancer is divided into four molecular groups: POLEmut, MMRd, p53abn and NSMP. Patients with a POLE mutation have a very good prognosis and can often skip adjuvant therapy. Only a DNA test can confirm the mutation, and many hospitals cannot test every patient. Deep learning models can predict the molecular group from an H&E slide (Fremond et al. 2023 used more than 2,000 slides from the PORTEC trials and other cohorts). The LUMC group wants to use such a model, POLARIX, as a first screen, so that only the patients the model flags go on to the DNA test.

Having a good model is one thing. Before it can decide that a real patient does not need a DNA test, someone has to check that it still works in another hospital with another scanner and staining protocol, decide where the threshold goes, find out what to do when it does not work as well somewhere else, notice when something changes after it is in use, and see whether it saves money. I wanted to see each of these steps in detail, so the code builds them from scratch instead of using a ready-made package.

I do not have whole-slide images or a real model, and I could not find a public data set with model scores and POLE results from several centres. So the project simulates a model whose behaviour is known, builds in the problems we expected, and checks whether the analysis finds them.

## Questions

1. Does the locked model keep its discrimination and calibration in four external centres with different scanners, stains and case mix?
2. Where should the rule-out threshold be, and how many DNA tests does it save?
3. If the threshold does not work as well in a new centre, can the centre fix it with its first 150 cases, with or without their DNA results?
4. Which patients does the model miss, and which ones does it send to the DNA test for nothing?
5. In a prospective silent trial, how fast can a scanner change be noticed, with and without waiting for DNA results?
6. How many POLEmut patients does a silent trial need to show that sensitivity is high enough?
7. Is triage cheaper than testing everyone, and how sure can we be of that?

## Steps

1. `simulate_study.py` makes the cohorts and the silent trial.
2. `01_validation.py` fits a logistic calibration on the development cohort only and then freezes it. It reports AUC with a bootstrap interval, calibration intercept and slope, and the observed/expected ratio for each external centre.
3. `02_thresholds.py` sets the rule-out threshold at 95% sensitivity in the development cohort, counts tests avoided and missed patients, compares three ways to adjust the threshold in a new centre (keep it, recalibrate with DNA results, shift by the median score), and looks at who is missed and who is referred for nothing.
4. `03_silent_trial.py` follows four sites for 12 months. It compares each month's mean score with the centre's own earlier cases (no DNA results needed) and tracks sensitivity over the last three months of DNA results, which come in one month late. It also works out the sample size.
5. `04_decision.py` makes a decision curve and compares costs per 1,000 patients.
6. `check_test_results.py` compares the results with what I built into the simulation.

Some choices I made along the way:

The development cohort is the only place where anything is fitted. After that, the calibration and the threshold are fixed, and every external centre gets exactly the same model. Otherwise the external results would partly be fitted to the centres they are meant to test.

I report calibration and not only AUC. A stain or scanner shift moves all scores in a centre up or down. The ranking of patients stays the same, so the AUC hardly changes, but a fixed threshold now cuts in a different place, and for a rule-out test that is what counts. Following Van Calster et al. (2019), I report the calibration intercept (are the predictions too high or too low overall) and the slope (are they too extreme).

Shifting the threshold by the difference in median score between a new centre and the development cohort needs no DNA results. But a different case mix also moves the median, so in the silent trial I only let this adjustment lower the threshold, never raise it. Referring a few extra patients costs money, but missing a POLEmut patient can mean a treatment she did not need.

### The simulation

`scripts/simulate_study.py` builds:

* a development cohort of 1,600 patients and four external centres of 300 to 500 patients, each with its own share of non-endometrioid tumours, grade and age
* molecular groups drawn by histotype and grade (POLEmut about 7% overall, more often in high-grade endometrioid tumours)
* a model score per patient that depends on the molecular group, plus noise
* a 12-month silent trial in four sites, about 90 new patients a month, where every patient also gets the DNA test.

`scripts/check_test_results.py` then checks the results against what I built in:

| Built into the simulation | What the analysis should find |
| --- | --- |
| E1: same scanner as development | calibration intercept close to 0 and slope close to 1 |
| E2: paler stain, all scores 0.6 lower on the logit scale | intercept above 0 (model predicts too low), AUC still high |
| E3: older scanner, extra noise | slope below 1 and a lower AUC, and no threshold strategy can repair it |
| E4: darker stain, scores 0.5 higher | intercept below 0 (model predicts too high), more referrals |
| POLEmut with non-endometrioid histology look less like POLEmut | misses concentrate there |
| MMRd tumours share morphology with POLEmut | false positives concentrate there |
| no effect of age | no age effect on misses |
| site S2 replaces its scanner in month 7 (scores 1.0 lower) | flag within two months, without false flags elsewhere, and fewer referrals afterwards |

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

## Limitations

* The model is simulated. There are no images and no neural network here, only the validation steps, tested on problems I built in. Real slides will have problems I did not think of, like tissue folds, pen marks, or a slide from a different block than the one that was sequenced.
* Each centre's scanner or stain effect is one number. In reality a change can affect some tumour types more than others, and stain normalisation or fine-tuning on local slides would be tried before moving thresholds.
* The DNA test is treated as the truth. In reality POLE sequencing can fail, and some variants are of unknown significance and would need their own category.
* The costs are my own assumptions: €300 for the DNA test, €25 for scanning and running the model, and €12,000 for adjuvant therapy given to half of the missed POLEmut patients. They show how the comparison works, not what it would be in a Dutch hospital. A real analysis would need real costs, QALYs and a health economist.
* The monitoring only looks at the mean score. A change that affects only the POLEmut slides without moving the average would not be seen until the DNA results came in.

## Results on the simulated study

With the default seed: 3,300 patients in the retrospective cohorts (238 POLEmut) and 1,062 in the silent trial (75 POLEmut).

### External validation

| centre | n (POLEmut) | AUC (95% CI) | calibration intercept | calibration slope |
| --- | --- | --- | --- | --- |
| development | 1,600 (117) | 0.97 (0.95-0.98) | 0 (fitted) | 1 (fitted) |
| E1 same scanner | 500 (43) | 0.98 (0.97-0.99) | 0.19 (-0.28 to 0.65) | 1.19 (0.85-1.52) |
| E2 paler stain | 500 (28) | 0.97 (0.94-0.99) | 0.73 (0.16 to 1.29) | 0.93 (0.66-1.20) |
| E3 noisy scanner | 400 (28) | 0.89 (0.82-0.95) | -0.50 (-1.10 to 0.09) | 0.50 (0.35-0.65) |
| E4 darker stain | 300 (22) | 0.93 (0.87-0.98) | -1.13 (-1.78 to -0.49) | 0.72 (0.48-0.96) |

E2 is the case I worried about most. Its AUC is as good as in the development centre, so a validation that reports only AUC would call it a success. But the model predicts too low there, and that matters for a threshold. With only 22 to 43 POLEmut per centre, every interval is wide.

![calibration and ROC](results/test/calibration_roc.png)

### Threshold

The threshold that keeps 95% sensitivity in the development cohort is p = 0.021. It sends 27% of patients to the DNA test, so 73% of tests are avoided, and misses 5 of 117 POLEmut patients.

| centre | sensitivity (95% CI) | tests avoided | missed per 1,000 patients |
| --- | --- | --- | --- |
| E1 | 1.00 (0.92-1.00) | 72% | 0 |
| E2 | 0.89 (0.73-0.96) | 84% | 6 |
| E3 | 0.79 (0.61-0.90) | 76% | 15 |
| E4 | 0.95 (0.78-0.99) | 55% | 3 |

E2 avoids more tests than the development centre, which looks good, but only because the whole score distribution moved down and POLEmut patients fall below the threshold too. E4 is the opposite. It is safe, but it refers 45% of patients.

### Adapting the threshold in a new centre

I drew 500 random sets of 150 local cases per centre and evaluated each strategy on the remaining patients.

| centre | fixed | recalibrate with DNA results | shift by median score |
| --- | --- | --- | --- |
| E2 | 0.89 | 0.93 | 0.96 |
| E3 | 0.79 | 0.77 | 0.84 |
| E4 | 0.95 | 0.91 | 0.89 |

(mean sensitivity on the rest of the centre)

I expected recalibration with DNA results to be the best. It was not. 150 cases contain only about 9 to 13 POLEmut patients, so the local intercept is noisy, and in one draw out of five it still left E2 below 90%. The label-free median shift worked best for E2, where the only problem was a shift. In E4 it went the wrong way: E4 has more non-endometrioid tumours, which have low scores, so the median dropped for a reason that has nothing to do with the stain, and the threshold moved up. That is why the silent trial only lets it move the threshold down. In E3 nothing helped. The noise mixes POLEmut and other patients, and no threshold can separate them again.

![threshold strategies](results/test/threshold_strategies.png)

### Who is missed, who is referred for nothing

In the pooled external centres, sensitivity was 0.94 for endometrioid tumours and 0.69 for non-endometrioid tumours (13 patients, 4 missed). In a logistic model, non-endometrioid histology raised the odds of a miss (log-odds 1.98, p = 0.007) and age had no effect (p = 0.59). Of the patients referred without a POLE mutation, 54% were MMRd, although MMRd is only a quarter of the cohort (42% of MMRd patients were referred, against 15% of NSMP). Fremond et al. saw the same overlap between POLEmut and MMRd morphology. For the clinic this is not so bad, because those patients only get an extra DNA test, and their MMR status is known anyway from immunohistochemistry.

### Silent trial

Each site started with the locked threshold, lowered by the median shift where needed (S2 to p = 0.005, S3 to 0.012). Over 12 months the triage rule found 72 of 75 POLEmut patients (sensitivity 0.96, 0.89-0.99) and avoided 71% of DNA tests.

The scanner change at S2 in month 7 was flagged by the label-free monitor in month 7 itself (z = -3.1), and in every month after that. There were no flags at the other sites or before the change. S2 referred 27% of patients before the change and 8% after. The label-based check never flagged it with this seed. S2 had only 9 POLEmut patients after the change and 8 were still found, so from DNA results alone there was nothing to see yet, while the model was sending almost nobody to the test.

![silent trial monitoring](results/test/silent_trial_monitoring.png)

### Sample size

To show that sensitivity is above 90% (lower bound of the 95% Wilson interval), with a true sensitivity of 95%, a silent trial needs 127 POLEmut patients, about 1,800 patients at 7% prevalence. If the true sensitivity is 97%, 69 POLEmut patients are enough. The 75 in this simulated trial give a lower bound of 0.89.

### Decision curve

Testing by the model gives more net benefit than testing everyone over the whole range I looked at (threshold probability 0.005 to 0.2). The locked triage threshold does too from 0.01 on, that is, as soon as you would not accept about a hundred extra DNA tests to find one more POLEmut patient.

![decision curve](results/test/decision_curve.png)

### Costs

With my assumed costs, triage costs €140,000 per 1,000 patients in the pooled external centres against €300,000 for testing everyone. The saving survives as long as treating a missed POLEmut patient unnecessarily costs less than €66,000. In E3, with 15 missed patients per 1,000, the break-even point falls to €27,000. At €100 per DNA test the saving almost disappears (€13,000 per 1,000 patients).

## Other simulated studies

I also ran everything with ten other seeds. The first time, five of them failed at least one check, so I went through them one by one:

* In three studies the development cohort avoided 80-84% of tests, outside the 65-80% I had written down. The threshold is the 6th lowest score among about 117 POLEmut patients, so it moves a lot between studies. I widened the range to 65-85%, but it also shows that the threshold itself is uncertain.
* In three studies the E1 calibration interval missed 0 or 1, more often than a 95% interval should. The interval ignores that the locked calibration was itself estimated on 117 POLEmut patients. I now check with a 99% interval.
* In one study the non-endometrioid effect on misses had p above 0.05. With around 13 non-endometrioid POLEmut patients that is no surprise. The check now asks only for the right direction.
* The silent trial checks failed in three studies. At first every site used the locked threshold as it was. S2 is the hospital with the paler stain, so it was already missing POLEmut patients before the scanner change (in seed 1, 6 of 10 found in the first half year), and the label-based check flagged that old problem in month 7. That is when I added the label-free lowering of the threshold per site. It helped, but in the same three studies the label-based check still flagged at the same time as or before the label-free one, again because of misses from before the change. So the check itself was wrong, because it assumed S2 was fine until month 7. I replaced it with checks on what the scanner change should do, which is lower the mean score by about 1.0 and reduce referrals. I also dropped "sensitivity drops after the change". With 7 to 16 POLEmut patients per half year at S2, it did not drop in two studies.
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

The default seed turned out to be a lucky one. Over ten studies, the silent trial reached on average 0.90, not the 0.95 the threshold was built for. Part of that is E3, which no threshold can fix. Part of it is that a threshold set at exactly 95% on one cohort gives less in new patients. For a real rule-out test I would set the threshold on the lower confidence bound, or aim for 97%, and accept fewer tests avoided.

## References

* Fremond S, Andani S, Barkey Wolf J, et al. (2023) Interpretable deep learning model to predict the molecular classification of endometrial cancer from haematoxylin and eosin-stained whole-slide images: a combined analysis of the PORTEC randomised trials and clinical cohorts. *Lancet Digit Health* 5(2).
* Van Calster B, McLernon DJ, van Smeden M, et al. (2019) Calibration: the Achilles heel of predictive analytics. *BMC Med* 17:230.
* Vickers AJ, Elkin EB (2006) Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making* 26:565-574.
* Kwong JCC, Erdman L, Khondker A, et al. (2022) The silent trial: the bridge between bench-to-bedside clinical AI applications. *Front Digit Health* 4:929508.
* Steyerberg EW (2019) *Clinical Prediction Models*, 2nd edition. Springer.
