# What was tried

Scores are AUROC on patients left out of training. With 45 major complications, differences of a few
hundredths are within the margin of error.

## A contest with equal tuning

This was scripted separately from the package during a code audit run by an AI model. Each model had
five settings, chosen inside the training folds together with whether to add the public cohorts. All
used the same 15 outer folds. Bold marks the best score after rounding.

| Outcome | Variables | Logistic | SVM | Random forest | XGBoost | CatBoost | Best picked inside the folds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Major complications | Before surgery | **0.71** | 0.69 | 0.66 | 0.69 | 0.68 | 0.68 |
| Major complications | All | **0.73** | **0.73** | 0.64 | 0.66 | 0.66 | 0.69 |
| Long stay | Before surgery | **0.62** | 0.61 | 0.60 | 0.59 | 0.61 | 0.60 |
| Long stay | All | **0.67** | 0.66 | 0.66 | 0.64 | **0.67** | 0.65 |
| Blood loss | Before surgery | 0.47 | 0.51 | **0.52** | 0.50 | 0.50 | 0.47 |
| Blood loss | All | 0.62 | 0.59 | 0.64 | **0.65** | 0.62 | 0.63 |

## A wider screen

117 combinations per outcome: logistic regression (full, binned, and limited to the 3 or 5 strongest
variables), Gaussian process, SVM, random forest, extra trees, XGBoost, CatBoost, histogram
boosting, a neural network, TabPFN and a stack of four models, each with up to nine ways of using
the public cohorts. Settings were fixed in advance, so this screen favours models that work without
tuning.

- For major complications, logistic regression was first or level with the first.
- A blend of the best combinations changed the score by -0.03 to +0.01 in an approximate correction
  for picking winners.
- The public cohorts helped the flexible models. Before surgery, CatBoost rose from 0.67 to 0.71 and
  XGBoost from 0.67 to 0.70, which did not pass logistic regression.

## Automatic tuning

Optuna chose the model, its settings, the number of variables and the weight of the public cohorts,
with 80 trials in each of 15 folds. The default here is logistic regression with one fixed penalty.

| Outcome | Variables | Optuna's own estimate | Real score | Default |
| --- | --- | --- | --- | --- |
| Major complications | Before surgery | 0.74 | 0.66 | 0.73 |
| Major complications | All | 0.75 | 0.68 | 0.74 |
| Long stay | Before surgery | 0.66 | 0.58 | 0.60 |
| Long stay | All | 0.71 | 0.64 | 0.68 |
| Blood loss | Before surgery | 0.61 | 0.51 | 0.48 |
| Blood loss | All | 0.72 | 0.65 | 0.63 |

A wide search mostly finds settings that suit the training patients by chance.

## Building in clinical expectations

Logistic regression can start from expected directions instead of zero. For major complications
before surgery, on ten new sets of folds:

| Version | Score | Change (95% interval) |
| --- | --- | --- |
| Standard logistic regression | 0.70 | |
| Expectations set by hand after seeing this study's findings | 0.74 | +0.041 (-0.001 to +0.082) |
| Shared direction learned inside each training fold | 0.72 | +0.021 (-0.012 to +0.050) |
| Average of 60 refits | 0.71 | +0.011 (-0.003 to +0.024) |
| Expectations from general knowledge, set by AI models that saw no data or results | 0.66 | -0.043 (-0.100 to +0.022) |

The gain in the second row is mostly the study's own answers fed back in, so that version is not
used. The app uses a similar average, over 100 refits, which also keeps a patient's estimate
steadier.

## Variable selection

Keeping only the strongest variables raised blood loss with all variables from 0.63 to 0.67 (gain
0.04, interval 0.00 to 0.07). It lowered major complications by 0.01 to 0.02 and made little
difference to length of stay.

## Why more patients from elsewhere did not help more

- **Few shared variables.** Each public cohort records 5 to 10 of the 23 preoperative variables, and
  none records preoperative tumour size. Using only the shared ones, the study's own score for major
  complications falls from 0.69 to between 0.53 and 0.66.
- **Different hospitals, different patterns.** Higher bilirubin went with more complications in the
  study and with slightly fewer in the United States cohort.

## What would help

An Italian cohort (388 patients) recorded more than the study did.

| Variables | Major complications | Long stay |
| --- | --- | --- |
| Known before surgery | 0.64 | 0.67 |
| Adding gland texture | 0.69 | 0.70 |
| Adding CRP on day 2 after surgery | 0.74 | 0.73 |
| Adding texture, CRP, serum amylase, operation time and blood loss | 0.78 | 0.77 |

The day of the amylase test is not stated. Recording gland texture and early blood tests is likely
to improve these models more than any change of method.
