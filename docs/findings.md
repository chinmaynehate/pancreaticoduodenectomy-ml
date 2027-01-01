# Findings by outcome

What logistic regression learned from 285 robotic pancreaticoduodenectomies for malignant disease,
2012 to 2024. These are associations in one small cohort, written for a surgical team to discuss.
They are not clinical guidelines and must not guide the care of a patient.

**Reading the tables.** "Risk change" is the difference in average predicted risk, in percentage
points, when a feature goes from no to yes or from its 25th to its 75th percentile. The interval
covers 95% of 200 bootstrap refits with the tuned penalty held fixed. Only features with a
consistent direction are listed. All tables are from the models that use every variable, including
pathology, so they describe what went with each outcome after the operation.

## Major complications

| Patients tested | Before surgery | All variables |
| --- | --- | --- |
| Random splits | 0.70 (0.63 to 0.78) | 0.73 (0.65 to 0.81) |
| Later patients, 2020 to 2024 | 0.63 (0.49 to 0.76) | 0.68 (0.56 to 0.80) |

At thresholds chosen inside the training folds, the full model flagged 53% of the patients who had a
major complication. Of the patients it flagged, 33% had one, against 16% overall.

| Feature | Change | Risk change | Interval |
| --- | --- | --- | --- |
| Total bilirubin | 0.6 to 3.3 | +7.2 | +3.3 to +10.3 |
| Preoperative tumour size | 1.5 to 3.1 cm | -5.2 | -7.5 to -2.7 |
| Lymph nodes taken | 13 to 22 | -4.0 | -6.1 to -1.6 |
| CA 19-9 at diagnosis | 65 to 559 | -3.5 | -6.4 to -0.6 |
| Male sex | no to yes | +2.4 | +0.4 to +4.2 |
| Tampa Score | 11 to 16 | -2.0 | -3.2 to -0.5 |

- **Raised bilirubin and small tumours stood out in the study.** Bilirubin was not linked to major
  complications in the two other cohorts large enough to compare, and no other cohort recorded
  tumour size. In a randomised trial, routine biliary drainage before surgery [increased serious
  complications](https://doi.org/10.1056/NEJMoa0903230).
- **A narrow duct has outside support.** Ducts of 3 mm or less went with more complications in the
  study and in both other cohorts that measured them. A narrow duct and a soft gland are [known risk
  factors for pancreatic fistula](https://doi.org/10.1016/j.jamcollsurg.2012.09.002). Gland texture
  was not recorded.
- **Male sex has outside support** in four of the five other cohorts that recorded it.
- **The other directions need caution.** CA 19-9 was missing for about half the patients. Lower risk
  with a higher Tampa Score may reflect which patients were selected. Node count rose over the
  years, so it may stand in for era or experience.
- **A low estimate is not an all-clear.** Close to half of the major complications were in patients
  the model did not flag.

## Hospital stay of 7 days or more

| Patients tested | Before surgery | All variables |
| --- | --- | --- |
| Random splits | 0.58 (0.51 to 0.64) | 0.66 (0.59 to 0.72) |
| Later patients, 2020 to 2024 | 0.47 (0.36 to 0.58) | 0.54 (0.43 to 0.65) |

| Feature | Change | Risk change | Interval |
| --- | --- | --- | --- |
| Total bilirubin | 0.6 to 3.3 | +5.2 | +2.2 to +8.2 |
| Lymph nodes taken | 13 to 22 | -4.1 | -6.1 to -2.1 |
| Blood loss | 100 to 300 mL | +3.5 | +1.7 to +4.9 |
| Preoperative tumour size | 1.5 to 3.1 cm | -2.2 | -4.2 to -0.1 |
| Smoking | no to yes | -1.3 | -2.3 to -0.1 |
| Neoadjuvant Therapy | no to yes | -1.2 | -1.7 to -0.5 |
| Intraoperative Complications | no to yes | +1.1 | +0.2 to +2.0 |
| Pancreatitis | no to yes | -1.1 | -1.8 to -0.2 |
| Conversion to open surgery | no to yes | +1.0 | +0.2 to +1.7 |

- **The model could not be shown to work for later patients.** Long stays became less common over
  the years, from 35% predicted to 26% seen. Discharge habits change, and a model of past stays goes
  out of date.
- **Smoking, neoadjuvant therapy and pancreatitis do not protect patients.** Small effects like
  these can come from who was offered surgery.

## Blood loss of 300 mL or more

| Patients tested | Before surgery | All variables |
| --- | --- | --- |
| Random splits | 0.48 (0.42 to 0.54) | 0.64 (0.57 to 0.71) |
| Later patients, 2020 to 2024 | 0.47 (0.36 to 0.61) | 0.52 (0.39 to 0.65) |

| Feature | Change | Risk change | Interval |
| --- | --- | --- | --- |
| Lymph nodes taken | 13 to 22 | -4.1 | -6.4 to -2.1 |
| Conversion to open surgery | no to yes | +2.7 | +1.7 to +3.6 |
| Intraoperative Complications | no to yes | +2.6 | +1.4 to +3.5 |
| Male sex | no to yes | +1.7 | +0.6 to +2.9 |

- **Blood loss could not be foreseen from the preoperative record.**
- **The full model describes, it does not predict.** Conversion and intraoperative complications
  happen alongside bleeding and can be caused by it. It could not be shown to work for later
  patients either.
