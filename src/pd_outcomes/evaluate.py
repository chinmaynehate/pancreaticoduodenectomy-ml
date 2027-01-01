import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.model_selection import FixedThresholdClassifier, GridSearchCV, StratifiedKFold
from threadpoolctl import threadpool_limits

BOOTSTRAPS = 2000
SHAP_ROUNDS = 2


def best_f1_threshold(y, risk):
    precision, recall, thresholds = precision_recall_curve(y, risk)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def append(X, y, extra):
    if extra is None:
        return X, y
    return tuple(pd.concat(pair, ignore_index=True) for pair in zip((X, y), extra))


@threadpool_limits.wrap(limits=1)
def fit(pipeline, grid, X, y, *, extra=None, folds=5, seed=42):
    """Tune hyperparameters, then the F1-optimal threshold, using only the data passed in.

    Extra patients join every training fold. Tuning and the threshold are scored on X alone.
    """
    X_all, y_all = append(X, y, extra)
    added = np.arange(len(X), len(X_all))
    cv = [(np.concatenate([train, added]), test) for train, test in
          StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)]
    if grid:
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv, refit=False,
                              error_score="raise").fit(X_all, y_all)
        pipeline = clone(pipeline).set_params(**search.best_params_)
    held_out = np.zeros(len(X))
    for train, test in cv:
        model = clone(pipeline).fit(X_all.iloc[train], y_all.iloc[train])
        held_out[test] = model.predict_proba(X_all.iloc[test])[:, 1]
    threshold = best_f1_threshold(y, held_out)
    return FixedThresholdClassifier(pipeline, threshold=threshold).fit(X_all, y_all)


@threadpool_limits.wrap(limits=1)
def score_fold(pipeline, grid, X, y, extra, train, test, folds, seed):
    model = fit(pipeline, grid, X.iloc[train], y.iloc[train], extra=extra, folds=folds, seed=seed)
    risk = model.predict_proba(X.iloc[test])[:, 1]
    return risk, risk >= model.threshold


def nested_cv(pipeline, grid, X, y, *, extra=None, folds=5, repeats=10, jobs=1, seed=42):
    """Return out-of-fold risks and high-risk flags, one row per repeat."""
    splits = [(repeat, train, test) for repeat in range(repeats)
              for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed + repeat)
              .split(X, y)]
    scored = Parallel(jobs)(
        delayed(score_fold)(pipeline, grid, X, y, extra, train, test, folds, seed)
        for _, train, test in splits)
    risk, flagged = np.zeros((repeats, len(y))), np.zeros((repeats, len(y)), dtype=bool)
    for (repeat, _, test), (fold_risk, fold_flagged) in zip(splits, scored):
        risk[repeat, test], flagged[repeat, test] = fold_risk, fold_flagged
    return risk, flagged


def mean_auroc(y, risk):
    """AUROC averaged over the rows of risk, computed from ranks."""
    events = y.sum()
    ranks = rankdata(risk, axis=1)[:, y == 1].sum(axis=1)
    return float(np.mean((ranks - events * (events + 1) / 2) / (events * (len(y) - events))))


def resample(y, seed):
    """Yield bootstrap samples of patients, drawn within each outcome class."""
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    for _ in range(BOOTSTRAPS):
        yield np.concatenate([rng.choice(members, members.size) for members in classes])


def auroc_interval(y, risk, seed=42):
    """95% interval from resampling patients.

    The predictions stay fixed, so the extra uncertainty from refitting is not included.
    """
    scores = [mean_auroc(y[sample], risk[:, sample]) for sample in resample(y, seed)]
    return np.percentile(scores, [2.5, 97.5]).tolist()


def gain_interval(y, before, after, seed=42):
    """95% interval for the change in AUROC between two sets of risks for the same patients."""
    gains = [mean_auroc(y[sample], after[:, sample]) - mean_auroc(y[sample], before[:, sample])
             for sample in resample(y, seed)]
    return np.percentile(gains, [2.5, 97.5]).tolist()


def ratio(part, whole):
    return float(part / whole) if whole else 0.0


def summarise(y, risk, flagged):
    """AUROC, AUPRC and Brier score are averaged over the cross-validation repeats.

    The other metrics come from the confusion matrix averaged over the repeats.
    """
    y = np.asarray(y)
    tn, fp, fn, tp = np.mean([confusion_matrix(y, row).ravel() for row in flagged], axis=0)
    return {
        "patients": len(y),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "auroc": mean_auroc(y, risk),
        "auroc_ci95": auroc_interval(y, risk),
        "auprc": float(np.mean([average_precision_score(y, row) for row in risk])),
        "brier": float(np.mean([brier_score_loss(y, row) for row in risk])),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
    }


def plot_curves(y, risk, path):
    """ROC, precision-recall and calibration, pooled over the cross-validation repeats."""
    y, risk = np.tile(y, len(risk)), risk.ravel()
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    RocCurveDisplay.from_predictions(y, risk, ax=axes[0], name="Model", plot_chance_level=True)
    PrecisionRecallDisplay.from_predictions(y, risk, ax=axes[1], name="Model",
                                            plot_chance_level=True)
    CalibrationDisplay.from_predictions(y, risk, ax=axes[2], name="Model", n_bins=5,
                                        strategy="quantile")
    for axis, title in zip(axes, ("ROC", "Precision-recall", "Calibration")):
        axis.set_title(title)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def explain(model, X, path, seed=42):
    """Save a SHAP beeswarm in the original units and return the mean |SHAP| per feature."""
    def risk(rows):
        return model.predict_proba(pd.DataFrame(rows, columns=X.columns))[:, 1]

    background = X.sample(min(30, len(X)), random_state=seed)
    explainer = shap.PermutationExplainer(risk, background, seed=seed)
    values = explainer(X.sample(min(300, len(X)), random_state=seed),
                       max_evals=SHAP_ROUNDS * (2 * X.shape[1] + 1))
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close("all")
    importance = pd.Series(np.abs(values.values).mean(axis=0), index=X.columns)
    return importance.sort_values(ascending=False).rename("mean_abs_shap")


@threadpool_limits.wrap(limits=1)
def risk_changes(pipeline, X, y, extra, contrasts, sample):
    model = clone(pipeline).fit(*append(X.iloc[sample], y.iloc[sample], extra))
    changes = []
    for name, (low, high) in contrasts.items():
        risk = model.predict_proba(pd.concat([X.assign(**{name: low}), X.assign(**{name: high})]))
        changes.append(risk[len(X):, 1].mean() - risk[:len(X), 1].mean())
    return changes


def contrast(column):
    """The two values compared for a feature. Widens the range if the quartiles are equal."""
    if set(column.dropna()) <= {0, 1}:
        return 0.0, 1.0
    for low, high in ((0.25, 0.75), (0.1, 0.9), (0.0, 1.0)):
        if column.quantile(low) < column.quantile(high):
            break
    return column.quantile(low), column.quantile(high)


def drivers(pipeline, X, y, *, extra=None, refits=200, jobs=1, seed=42):
    """How average risk moves with each feature, and how stable that is across refits.

    Binary features go from no to yes, numeric ones from their 25th to 75th percentile.
    """
    contrasts = {name: contrast(column) for name, column in X.items()}
    rng = np.random.default_rng(seed)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    samples = [np.concatenate([rng.choice(members, members.size) for members in classes])
               for _ in range(refits)]
    changes = np.array(Parallel(jobs)(
        delayed(risk_changes)(pipeline, X, y, extra, contrasts, sample) for sample in samples))
    change = np.array(risk_changes(pipeline, X, y, extra, contrasts, np.arange(len(y))))
    low, high = np.percentile(changes, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "from": [low for low, _ in contrasts.values()],
        "to": [high for _, high in contrasts.values()],
        "risk_change": change,
        "low": low,
        "high": high,
        "same_direction": (np.sign(changes) == np.sign(change)).mean(axis=0),
    }, index=pd.Index(X.columns, name="feature"))


def plot_drivers(table, path, top=12):
    table = table.reindex(table["risk_change"].abs().sort_values().index[-top:])
    change, low, high = (100 * table[name] for name in ("risk_change", "low", "high"))
    figure, axis = plt.subplots(figsize=(8, 0.38 * len(table) + 1.2), layout="constrained")
    axis.barh(table.index, change, color=np.where(change > 0, "#e07b39", "#2a6fbb"))
    axis.hlines(table.index, low, high, color="#333333", linewidth=1.2)
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Change in predicted risk, percentage points (95% of refits)")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_comparison(results, path):
    results = results.sort_values("auroc")
    errors = [results["auroc"] - results["auroc_low"], results["auroc_high"] - results["auroc"]]
    figure, axis = plt.subplots(figsize=(7, 0.5 * len(results) + 1.2), layout="constrained")
    axis.errorbar(results["auroc"], results["model"], xerr=errors, fmt="o", capsize=3)
    axis.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    axis.set_xlabel("AUROC, nested cross-validation (95% CI)")
    figure.savefig(path, dpi=150)
    plt.close(figure)
