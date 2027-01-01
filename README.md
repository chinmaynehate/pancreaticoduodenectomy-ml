# Pancreaticoduodenectomy ML

[![Paper: HPB 2026](docs/badges/paper.png)](https://doi.org/10.1016/j.hpb.2026.04.254)
[![License: MIT](docs/badges/license.png)](LICENSE)
![Python 3.12](docs/badges/python.png)

Models of outcomes after pancreaticoduodenectomy (the Whipple procedure), what drives them, and a
calculator for major complications.

Code for [*Machine learning model predicts key outcomes after
pancreaticoduodenectomy*](https://doi.org/10.1016/j.hpb.2026.04.254) (HPB 2026).

| Outcome | Definition |
| --- | --- |
| `major_complications` | Clavien-Dindo grade III or higher |
| `blood_loss` | Estimated blood loss of 300 mL or more |
| `length_of_stay` | Hospital stay of 7 days or more |

## Key points for clinicians

From 285 robotic operations at one hospital, compared with eight public cohorts (2,067 patients)
where they recorded the same thing.

**Two questions before surgery.** Is bilirubin above 3 mg/dL? Is the tumour 2 cm or smaller, or not
visible?

| Answers | Had a major complication | 95% interval |
| --- | --- | --- |
| Neither | **6%** of 116 patients | 3% to 12% |
| One of them | **19%** of 120 patients | 13% to 27% |
| Both | **45%** of 29 patients | 28% to 62% |

This count was drawn from the same patients it describes, and bilirubin was not linked to
complications in the two other cohorts large enough to compare. Test it on local patients before
relying on it.

**Who had more major complications**

| Look for | This study | Other cohorts |
| --- | --- | --- |
| Pancreatic duct of 3 mm or less | 24% against 13% | Higher in 2 of 2, odds ratio 1.91 (1.23 to 2.95) |
| Male sex | 20% against 11% | Higher in 4 of 5, odds ratio 1.60 (1.06 to 2.39) |
| ASA class 3 or higher | 17% against 11% | Higher in 3 of 3, odds ratio 1.83 (1.21 to 2.75) |
| Age 70 or over | 19% against 12% | Higher in 3 of 5, odds ratio 1.33 (0.93 to 1.89) |
| Bilirubin above 3 mg/dL | 27% against 12% | Higher in 1 of 2, odds ratio 0.84 (0.39 to 1.78) |
| Tumour of 2 cm or less, or no visible mass | 26% against 9% | Not recorded |

Two of the cohorts did not publish complication grades, so a serious adverse event or a grade B or C
fistula stands in. Both bilirubin comparisons rest on these.

**What this suggests**

- **A narrow duct, male sex and ASA class 3 or higher have the strongest support**, because other
  cohorts show them too.
- **A small tumour does not mean a low-risk operation.** This was clear in the study, and no other
  cohort recorded tumour size.
- **Raised bilirubin is not a reason to drain every patient.** In a randomised trial, routine
  drainage before surgery [increased serious complications](https://doi.org/10.1056/NEJMoa0903230).
- **Length of stay and blood loss are not estimated**, because the models could not be shown to beat
  chance in later patients.
- **Early blood tests look promising.** In 388 patients in Italy, adding CRP on day 2 after surgery
  to what was known before it raised the score for major complications from 0.64 to 0.74. Some
  complications may already have begun by then.

These are associations for a team to discuss. They are not clinical guidelines. More detail is in
the [findings](docs/findings.md).

## The app

![The app showing an estimate for a made-up patient](docs/app.png)

A calculator for major complications that runs in the browser on your own computer.

- **Use whatever you have.** Blank fields are allowed, but the estimate is only as good as what is
  entered. With age alone it is close to chance (0.55). The caliper shows how far the model's
  estimate moves when it is trained on different patients and when blanks are filled with other
  plausible values. It does not cover everything that is uncertain.
- **See what matters most.** It lists the blanks that could change the estimate most, and how far
  each value moved it.
- **Talk it through.** A plain view shows the estimate as figures among 100 people.
- **Score a list.** Open a spreadsheet, sort by estimate, and save the results. Values no patient
  could have are ignored and listed.
- **Update after surgery.** Adding details of the operation switches to a second model.

Patient details go only to the computer that runs the app, and nothing is saved. It is for research
and discussion, and it has not been shown to work at other hospitals.

![The view for patients, with 100 figures](docs/app-consent.png)

To try it with a demo model trained on made-up patients:

```bash
pd-outcomes synth
pd-outcomes export --data data/synthetic.xlsx --label "Demo model trained on made-up patients."
pd-outcomes app
```

Then open http://localhost:8000. If the app runs on another machine, connect with `ssh -L
8000:localhost:8000 user@machine` first and open the same address. Patient details then travel to
that machine over the encrypted connection.

The model trained on the study patients is not released. The screenshots show it with a made-up
patient. To use your own, export a model from your cohort with `--data`. The model file holds
coefficients, percentiles and rates, and no patient records.

## Quick start

```bash
git clone https://github.com/chinmaynehate/pancreaticoduodenectomy-ml.git
cd pancreaticoduodenectomy-ml
conda env create -f environment.yml
conda activate pd-outcomes

pd-outcomes synth
pd-outcomes train --data data/synthetic.xlsx --out outputs/demo
pd-outcomes predict --model outputs/demo/model.joblib --data data/synthetic.xlsx
```

![Terminal demo on synthetic patients](docs/demo.gif)

`synth` writes made-up patients in the study's column layout, so everything runs without the private
data. Scores on synthetic patients say nothing about real ones.

## Results

285 patients who had a robotic pancreaticoduodenectomy for malignant disease between 2012 and 2024.
The model is L2-regularised logistic regression. Scores are AUROC with a 95% interval, where 0.5 is
no better than chance.

**Random splits.** Nested cross-validation with 5 folds and 10 repeats. Tuning and threshold
selection only see the training folds.

| Outcome | Patients with it | Before surgery | All variables |
| --- | --- | --- | --- |
| Major complications | 45 (16%) | 0.70 (0.63 to 0.78) | 0.73 (0.65 to 0.81) |
| Stay of 7 days or more | 88 (31%) | 0.58 (0.51 to 0.64) | 0.66 (0.59 to 0.72) |
| Blood loss of 300 mL or more | 86 (30%) | 0.48 (0.42 to 0.54) | 0.64 (0.57 to 0.71) |

**Later patients.** Trained on operations up to 2019 and tested on the 134 from 2020 to 2024, which
is closer to real use.

| Outcome | Patients with it | Before surgery | All variables |
| --- | --- | --- | --- |
| Major complications | 21 | 0.63 (0.49 to 0.76) | 0.68 (0.56 to 0.80) |
| Stay of 7 days or more | 35 | 0.47 (0.36 to 0.58) | 0.54 (0.43 to 0.65) |
| Blood loss of 300 mL or more | 30 | 0.47 (0.36 to 0.61) | 0.52 (0.39 to 0.65) |

"Before surgery" uses 23 preoperative variables. "All variables" adds intraoperative and pathology
data, so it describes patients afterwards and cannot be used to plan. In later patients, only the
model of major complications with all variables was clearly better than chance.

The app averages 100 refitted models. On random splits it scores 0.71 (0.63 to 0.78) before surgery
and 0.72 (0.64 to 0.80) with details of the operation. On later patients it scores 0.62 (0.48 to
0.75) both before surgery and with details of the operation, so a benefit there is not proven.

![AUROC of seven models for major complications](docs/model_comparison.png)

With all variables, logistic regression scored highest for major complications. The ensemble scored
highest for length of stay (0.68 against 0.66) and random forest for blood loss (0.65 against 0.64).
These gaps are small next to the intervals. Logistic regression is the default because nothing tried
here was clearly better and it is the easiest to explain. The [experiments
page](docs/experiments.md) covers what was tried.

## Local or worldwide

`--worldwide` adds eight public cohorts to the training folds: 2,067 patients from Italy, China,
South Korea, the United States, Australia and Greece. Not every cohort records every outcome, so
1,115 of them count towards major complications, 1,600 towards long stay and 594 towards blood loss.
Tuning, thresholds and scores still use only your own patients.

| Outcome | On this hospital's patients: local / worldwide | On a cohort left out of training: local / worldwide |
| --- | --- | --- |
| Major complications | 0.70 / 0.63 | 0.57 / 0.62 |
| Long stay | 0.58 / 0.62 | 0.58 / 0.57 |
| Blood loss of 300 mL or more | 0.48 / 0.51 | 0.62 / 0.55 |

AUROC of the before-surgery models. For major complications, worldwide training scored higher in all
five cohorts left out, but each difference on its own was within the margin of error, and the
estimates were not calibrated there. In public cohorts a long stay means roughly the longest third
at that hospital. The [worldwide page](docs/worldwide.md) lists the cohorts and results.

## What drives the risk

![Main drivers of predicted major complications](docs/drivers_major_complications.png)

From the model with all variables. Bars show how the average predicted risk changes when a feature
goes from no to yes (female to male for sex), or from its 25th to its 75th percentile. Lines cover
95% of 200 bootstrap refits. The [findings page](docs/findings.md) covers all three outcomes.

## Commands

| Command | What it does |
| --- | --- |
| `pd-outcomes synth` | Write a synthetic cohort |
| `pd-outcomes train` | Evaluate one model, fit it on all patients, explain it |
| `pd-outcomes compare` | Evaluate several models on the same folds |
| `pd-outcomes predict` | Score patients with a saved model |
| `pd-outcomes download` | Fetch the public cohorts into `data/public/` |
| `pd-outcomes validate` | Test a saved model on the public cohorts |
| `pd-outcomes export` | Write the model file that the app uses |
| `pd-outcomes app` | Open the calculator on this computer |
| `pd-outcomes transfer` | Compare local and worldwide training on hospitals left out in turn |

Useful options for `train` and `compare` (`--help` lists them all):

| Option | Values |
| --- | --- |
| `--data` | one file, or several to merge by patient ID |
| `--target` | `major_complications`, `blood_loss`, `length_of_stay` |
| `--features` | any of `preop`, `intraop`, `pathology` |
| `--model` / `--models` | `logistic`, `gaussian_process`, `svm`, `random_forest`, `xgboost`, `catboost`, `ensemble` |
| `--device` | `auto`, `cpu`, `cuda`, `cuda:N` |
| `--imputer` | `median`, `knn`, `iterative` |
| `--worldwide` | add the public cohorts to the training folds |
| `--smote` | oversample the rarer class inside each training fold |
| `--jobs` | CPU workers, one thread each. Defaults to half the cores, at most 8 |

`ensemble` averages logistic regression, a Gaussian process and CatBoost. Runs are saved to a new
folder in `outputs/` unless you pass `--out`. `compare` writes `comparison.csv` and
`comparison.png`, `predict` writes `outputs/predictions.csv`, and `train` writes:

| File | Contents |
| --- | --- |
| `metrics.json` | Settings and cross-validated performance |
| `model.joblib` | The fitted model. Only load files you trust |
| `curves.png` | ROC, precision-recall and calibration |
| `shap.png` | SHAP values for up to 300 patients |
| `drivers.csv`, `drivers.png` | Effect of each feature on risk and its stability |

The threshold that separates high from low risk is chosen for the best F1 score. A lower one catches
more complications and raises more false alarms:

![Moving the risk threshold on synthetic patients](docs/threshold.gif)

### GPU

XGBoost, CatBoost and the ensemble (through its CatBoost member) can train on an NVIDIA GPU with
`--device cuda`, or `cuda:N` to pick a card. `auto` stays on the CPU below 20,000 patients, where it
is as fast or faster. GPU runs train one model at a time, and CatBoost is held to 40% of the card's
memory. The other models always use the CPU.

## Use your own data

Provide an `.xlsx` or `.csv` file with one row per patient. The expected columns are in
[`schema.json`](src/pd_outcomes/schema.json). If yours are named differently, copy that file, edit
it and pass it with `--schema`.

- Yes/no columns accept `Y`, `Yes`, `1` or `True` and their opposites in any case, with or without a
  note, as in `Y-note`. Sex accepts `M`, `F`, `Male` or `Female`.
- `Unknown`, `NR` and other unreadable values are treated as missing and imputed.
- When training, missing columns are reported and left out. When predicting, every column the model
  was trained on must be present, but its values may be blank.

## Data availability

The clinical data and the models trained on them are private and are not part of this repository.
`.gitignore` excludes spreadsheets, trained models and run outputs. Keep it that way in forks: SHAP
plots and saved models can reveal individual patients.

The public cohorts are downloaded from their own sites and are not redistributed here. Please cite
their authors if you use them.

## Limitations

- One institution and 285 patients, all with malignant disease. Patients who had another abdominal
  operation in the 30 days before surgery were excluded.
- With 45 major complications, every score is uncertain. The intervals resample patients with the
  predictions held fixed, so they understate the full uncertainty.
- Predictions were weaker in later patients than on random splits, and there is no prospective
  validation.
- Models were compared on the same patients, so the best score is slightly optimistic.
- The drivers are associations, not causes.
- For research only. This is not a medical device and must not guide patient care.

## Citation

If you use this code, please cite:

> Han JS, Nehate CD, Brattain L, Vanterpool G Jr, Milivojev Covillo K, Ali M, Chmara M, Eid MK,
> Ibrahim S, Ross SB. Machine learning model predicts key outcomes after pancreaticoduodenectomy.
> *HPB*. 2026;28(S1):S151. doi:[10.1016/j.hpb.2026.04.254](https://doi.org/10.1016/j.hpb.2026.04.254)

```bibtex
@article{han2026pancreaticoduodenectomy,
  title   = {Machine learning model predicts key outcomes after pancreaticoduodenectomy},
  author  = {Han, J. S. and Nehate, C. D. and Brattain, L. and Vanterpool, Jr., G. and
             {Milivojev Covillo}, K. and Ali, M. and Chmara, M. and Eid, M. K. and
             Ibrahim, S. and Ross, S. B.},
  journal = {HPB},
  volume  = {28},
  number  = {S1},
  pages   = {S151},
  year    = {2026},
  issn    = {1365-182X},
  doi     = {10.1016/j.hpb.2026.04.254}
}
```

## Development

```bash
python -m pytest             # GPU tests are skipped without a CUDA device
python scripts/make_gifs.py  # rebuild the animations from synthetic data
```

## License

Code: [MIT](LICENSE). The clinical data are not covered and are not distributed.
