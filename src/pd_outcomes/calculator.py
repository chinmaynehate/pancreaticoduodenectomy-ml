"""Export the major complications model as one readable JSON file, and score patients with it.

The file holds coefficients, percentiles and rates. It holds no patient records.
"""
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import yeojohnson
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from pd_outcomes import data, evaluate, models

OUTCOME = "major_complications"
STAGES = {"before": ("preop",), "after": ("preop", "intraop")}
PENALTIES = models.GRIDS["logistic"]["model__alpha"]
QUANTILES = np.linspace(0.05, 0.95, 19)
REPEATS = 10
REFITS = 100
DRAWS_PER_REFIT = 10
RANGE = (0.1, 0.9)
MIN_EVENTS = 15


@threadpool_limits.wrap(limits=1)
def fit_card(X, y, numeric, seed):
    """Fit many logistic models on resampled patients. Their average is the estimate.

    A single fit can change a patient's risk a lot when the chosen penalty changes. Each refit uses
    the penalty that suits the patients left out of its sample.
    """
    binary = [name for name in X if name not in numeric]
    preprocess, classifier = models.build_pipeline("logistic", numeric, binary).named_steps.values()
    Z, y = preprocess.fit_transform(X), np.asarray(y)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(REFITS):
        sample, left_out = resample(y, rng)
        scored = []
        for penalty in PENALTIES:
            classifier.set_params(alpha=penalty).fit(Z[sample], y[sample])
            auroc = roc_auc_score(y[left_out], classifier.decision_function(Z[left_out]))
            scored.append((auroc, [classifier.intercept_[0], *classifier.coef_[0]]))
        rows.append(max(scored, key=lambda pair: pair[0])[1])
    refits = np.round(rows, 5)
    return {"features": describe_features(preprocess, refits, X, numeric),
            "refits": refits.tolist()}


def resample(y, rng):
    """Draw patients with replacement within each class, leaving some of both classes out."""
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    while True:
        sample = np.concatenate([rng.choice(members, members.size) for members in classes])
        left_out = np.setdiff1d(np.arange(len(y)), sample)
        if 0 < y[left_out].sum() < len(left_out):
            return sample, left_out


def score_fold(X, y, numeric, train, test, seed):
    return assess(fit_card(X.iloc[train], y.iloc[train], numeric, seed), X.iloc[test])["risk"]


def cross_validate(X, y, numeric, jobs, seed):
    splits = [(repeat, train, test) for repeat in range(REPEATS)
              for train, test in StratifiedKFold(5, shuffle=True, random_state=seed + repeat)
              .split(X, y)]
    scored = Parallel(jobs)(delayed(score_fold)(X, y, numeric, train, test, seed)
                            for _, train, test in splits)
    risk = np.zeros((REPEATS, len(y)))
    for (repeat, _, test), fold_risk in zip(splits, scored):
        risk[repeat, test] = fold_risk
    return risk


def describe_features(preprocess, refits, X, numeric):
    features = []
    for position, name in enumerate(X):
        if name in numeric:
            power = preprocess.named_transformers_["numeric"].steps[0][1]
            feature = {
                "name": name, "kind": "numeric",
                "lambda": float(power.lambdas_[position]),
                "mean": float(power._scaler.mean_[position]),
                "scale": float(power._scaler.scale_[position]),
                "quantiles": X[name].quantile(QUANTILES).round(2).tolist(),
                "usual": X[name].quantile([0.01, 0.99]).round(1).tolist(),
            }
            spread = 1.0
        else:
            rate = float(X[name].mean())
            feature = {"name": name, "kind": "binary", "rate": round(rate, 3)}
            spread = np.sqrt(rate * (1 - rate))
        feature["weight"] = float(np.abs(refits[:, position + 1]).mean() * spread)
        features.append(feature)
    return features


def observed_by_third(y, risk):
    """Observed rate among patients in the lowest, middle and highest third of predicted risk."""
    risk, y = risk.mean(axis=0), np.asarray(y)
    cuts = np.quantile(risk, [1 / 3, 2 / 3])
    thirds = np.digitize(risk, cuts)
    return {"cuts": cuts.round(4).tolist(),
            "rates": [round(float(y[thirds == third].mean()), 3) for third in range(3)]}


def build_card(data_paths, stage, *, schema, jobs=1, seed=42):
    numeric, binary, y = data.load_cohort(data_paths, OUTCOME, STAGES[stage], schema)
    rarer = int(min(y.sum(), len(y) - y.sum()))
    if rarer < MIN_EVENTS:
        raise ValueError(f"Only {rarer} patients in the smaller outcome group. "
                         f"The calculator needs at least {MIN_EVENTS}.")
    X, numeric = pd.concat([numeric, binary], axis=1), list(numeric)
    risk = cross_validate(X, y, numeric, jobs, seed)
    low, high = evaluate.auroc_interval(y.to_numpy(), risk)
    return {
        "stage": stage,
        "patients": len(y),
        "average": round(float(y.mean()), 3),
        "accuracy": {"auroc": round(evaluate.mean_auroc(y.to_numpy(), risk), 2),
                     "low": round(low, 2), "high": round(high, 2)},
        "observed": observed_by_third(y, risk),
        **fit_card(X, y, numeric, seed),
    }


def export(data_paths, out, *, label="", schema_path=None, jobs=1):
    """Write the calculator file, with one model for before surgery and one for after."""
    schema = data.load_schema(schema_path)
    cards = [build_card(data_paths, stage, schema=schema, jobs=jobs) for stage in STAGES]
    calculator = {"label": label, "schema": schema, "cards": cards}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calculator))
    return calculator


def load(path):
    try:
        calculator = json.loads(path.read_text())
        calculator["cards"][0]["features"][0]["weight"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"{path} was not written by this version of pd-outcomes export") \
            from error
    return calculator


def scale(feature, values):
    """Put raw values on the scale the coefficients use. Missing values stay missing."""
    values = np.asarray(values, dtype=float)
    if feature["kind"] == "binary":
        return values
    scaled = np.full(values.shape, np.nan)
    known = np.isfinite(values)
    scaled[known] = yeojohnson(values[known], feature["lambda"]) - feature["mean"]
    return scaled / feature["scale"]


def plausible(feature, size, rng):
    """Random scaled values for a blank, drawn from the spread among training patients."""
    if feature["kind"] == "binary":
        return (rng.random(size) < feature["rate"]).astype(float)
    return scale(feature, rng.choice(feature["quantiles"], size))


def simulate(card, patients):
    """Yield the risks for each patient from every refit, with blanks filled by plausible values.

    The same random draws are used for every patient, so that estimates can be compared.
    """
    features, refits = card["features"], np.array(card["refits"])
    Z = np.column_stack([scale(feature, patients[feature["name"]]) for feature in features])
    rng = np.random.default_rng(0)
    size = len(refits) * DRAWS_PER_REFIT
    draws = np.column_stack([plausible(feature, size, rng) for feature in features])
    models_used = np.tile(refits, (DRAWS_PER_REFIT, 1))
    for row in Z:
        filled = np.where(np.isfinite(row), row, draws)
        yield expit(models_used[:, 0] + (filled * models_used[:, 1:]).sum(axis=1))


def assess(card, patients):
    """Estimate, range and share of information entered, one row per patient.

    The estimate averages the simulated risks and the range holds 8 in 10 of them. It shows how far
    the model could move, not how certain the outcome is.
    """
    results = [[risks.mean(), *np.quantile(risks, RANGE)] for risks in simulate(card, patients)]
    risk, low, high = np.transpose(results)
    known = np.column_stack([np.isfinite(patients[feature["name"]].to_numpy(dtype=float))
                             for feature in card["features"]])
    weight = np.array([feature["weight"] for feature in card["features"]])
    return pd.DataFrame({
        "risk": risk, "low": np.minimum(low, risk), "high": np.maximum(high, risk),
        "coverage": known @ weight / max(weight.sum(), 1e-12), "entered": known.sum(axis=1),
    }, index=patients.index)


def explain(card, patient):
    """What moved this patient's estimate, and which blank could move it most.

    Each answer is the estimate for the same patient with one value changed.
    """
    names = [feature["name"] for feature in card["features"]]
    entered = patient[names].astype(float)
    variants = [entered]
    for feature in card["features"]:
        numeric = feature["kind"] == "numeric"
        if np.isfinite(entered[feature["name"]]):
            values = [feature["quantiles"][len(QUANTILES) // 2] if numeric else feature["rate"]]
        else:
            values = [feature["quantiles"][1], feature["quantiles"][-2]] if numeric else [0.0, 1.0]
        variants += [entered.where(entered.index != feature["name"], value) for value in values]
    estimate, *others = assess(card, pd.DataFrame(variants).reset_index(drop=True))["risk"]

    factors, missing, others = [], [], iter(others)
    for feature in card["features"]:
        name, value = feature["name"], entered[feature["name"]]
        if np.isfinite(value):
            unusual = feature["kind"] == "numeric" \
                and not feature["usual"][0] <= value <= feature["usual"][1]
            factors.append({"name": name, "value": float(value),
                            "change": float(estimate - next(others)), "unusual": unusual})
        else:
            low, high = sorted((float(next(others)), float(next(others))))
            missing.append({"name": name, "low": low, "high": high})
    return {
        "factors": sorted(factors, key=lambda factor: -abs(factor["change"])),
        "missing": sorted(missing, key=lambda value: value["low"] - value["high"]),
    }
