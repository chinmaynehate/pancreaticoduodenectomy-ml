import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from pd_outcomes import data, evaluate, models, public

log = logging.getLogger(__name__)

MIN_INNER_EVENTS = 6
MIN_TEST_EVENTS = 5
BUNDLE_KEYS = ("model", "schema", "target", "groups", "columns", "worldwide")


def prepare(data_paths, target, groups, schema_path, public_folder):
    """Return the schema, the study patients and, if a folder is given, public ones to add."""
    schema = data.load_schema(schema_path)
    numeric, binary, y = data.load_cohort(data_paths, target, groups, schema)
    if public_folder is None:
        return schema, numeric, binary, y, None
    frames, outcomes = [], []
    for table, outcome in public_cohorts(public_folder, target, schema, [*numeric, *binary]):
        features = pd.concat(data.encode_features(table, schema, groups), axis=1)
        frames.append(features[[*numeric, *binary]])
        outcomes.append(outcome)
    if not frames:
        raise ValueError(f"No public cohort records {target}")
    extra = pd.concat(frames, ignore_index=True), pd.concat(outcomes, ignore_index=True)
    log.info("%d public patients added to training only", len(extra[1]))
    return schema, numeric, binary, y, extra


def public_cohorts(folder, target, schema, columns):
    """Yield the patients and outcomes of each public cohort that records the target."""
    spec = schema["targets"][target]
    for name, table in public.load(folder, columns, schema["id"]).items():
        if table.get(spec["column"], pd.Series(dtype=float)).notna().any():
            y = data.encode_target(table, spec)
            known = y.notna()
            table = table[known].reset_index(drop=True)
            table.attrs["name"] = name
            yield table, y[known].astype(int).reset_index(drop=True)


def cross_validate(model, numeric, binary, y, extra, *, device, imputer, smote, folds, repeats,
                   jobs, seed):
    device = models.resolve_device(device, model, len(y))
    jobs = jobs if device == "cpu" else 1
    rarer = int(min(y.sum(), len(y) - y.sum()))
    if rarer * (1 - 1 / folds) ** 2 < MIN_INNER_EVENTS:
        raise ValueError(f"Only {rarer} patients in the smaller outcome group, too few for "
                         f"{folds}-fold nested cross-validation")
    log.info("Cross-validating %s on %s", model, device)
    X = pd.concat([numeric, binary], axis=1)
    pipeline = models.build_pipeline(model, list(numeric), list(binary), device=device,
                                     imputer=imputer, smote=smote, seed=seed)
    risk, flagged = evaluate.nested_cv(pipeline, models.GRIDS[model], X, y, extra=extra,
                                       folds=folds, repeats=repeats, jobs=jobs, seed=seed)
    return X, pipeline, risk, evaluate.summarise(y, risk, flagged), jobs


def train(data_paths, out, *, model="logistic", target="major_complications", groups=("preop",),
          schema_path=None, public_folder=None, folds=5, seed=42, refits=200, **options):
    """Estimate performance by nested cross-validation, then fit the final model on everyone."""
    schema, numeric, binary, y, extra = prepare(data_paths, target, groups, schema_path,
                                                public_folder)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, pipeline, risk, metrics, jobs = cross_validate(model, numeric, binary, y, extra,
                                                      folds=folds, seed=seed, **options)
    final = evaluate.fit(pipeline, models.GRIDS[model], X, y, extra=extra, folds=folds, seed=seed)
    if model == "xgboost":
        final.estimator_[-1].set_params(device="cpu")

    report = {
        "target": target, "model": model, "features": list(groups), "folds": folds, "seed": seed,
        **options, "public_training_patients": 0 if extra is None else len(extra[1]),
        "threshold": final.threshold, "metrics": metrics,
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump({"model": final, "schema": schema, "target": target, "groups": list(groups),
                 "columns": list(X), "worldwide": extra is not None}, out / "model.joblib")
    evaluate.plot_curves(y, risk, out / "curves.png")
    importance = evaluate.explain(final, X, out / "shap.png", seed)
    drivers = evaluate.drivers(final.estimator, X, y, extra=extra, refits=refits, jobs=jobs,
                               seed=seed)
    evaluate.plot_drivers(drivers, out / "drivers.png")
    drivers.join(importance).sort_values("mean_abs_shap", ascending=False).to_csv(
        out / "drivers.csv")
    return report


def compare(data_paths, out, *, names=tuple(models.GRIDS), target="major_complications",
            groups=("preop",), schema_path=None, public_folder=None, **options):
    """Cross-validate several models on identical folds."""
    _, numeric, binary, y, extra = prepare(data_paths, target, groups, schema_path, public_folder)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        metrics = cross_validate(name, numeric, binary, y, extra, **options)[3]
        low, high = metrics.pop("auroc_ci95")
        rows.append({"model": name, "auroc": metrics.pop("auroc"), "auroc_low": low,
                     "auroc_high": high, **metrics})
    results = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    results.to_csv(out / "comparison.csv", index=False)
    evaluate.plot_comparison(results, out / "comparison.png")
    return results


def load_model(path):
    try:
        bundle = joblib.load(path)
        return {key: bundle[key] for key in BUNDLE_KEYS}
    except OSError:
        raise
    except Exception as error:
        raise ValueError(f"{path} is not a model saved by pd-outcomes train") from error


def score(bundle, table):
    """Risk for each row of a table, using a bundle saved by train."""
    X = pd.concat(data.encode_features(table, bundle["schema"], bundle["groups"]), axis=1)
    missing = [name for name in bundle["columns"] if name not in X]
    if missing:
        raise ValueError(f"The model needs columns that are not in the file: {missing}")
    return pd.Series(bundle["model"].predict_proba(X[bundle["columns"]])[:, 1], table.index)


def predict(model_path, data_paths):
    bundle = load_model(model_path)
    identifier = bundle["schema"]["id"]
    table = data.read_tables(data_paths, identifier)
    risk = score(bundle, table)
    result = pd.DataFrame({"risk": risk, "high_risk": risk >= bundle["model"].threshold})
    if identifier in table:
        result.insert(0, identifier, table[identifier])
    return result


def validate(model_path, public_folder):
    """Score a trained model on every public cohort that records its outcome."""
    bundle = load_model(model_path)
    if bundle["worldwide"]:
        raise ValueError("This model was trained on the public cohorts, so they cannot test it")
    rows = []
    for table, y in public_cohorts(public_folder, bundle["target"], bundle["schema"],
                                   bundle["columns"]):
        if min(y.sum(), len(y) - y.sum()) < MIN_TEST_EVENTS:
            continue
        risk = score(bundle, table).to_numpy()[None, :]
        low, high = evaluate.auroc_interval(y.to_numpy(), risk)
        rows.append({"cohort": table.attrs["name"], "patients": len(y), "events": int(y.sum()),
                     "auroc": evaluate.mean_auroc(y.to_numpy(), risk), "low": low, "high": high})
    return pd.DataFrame(rows)


def transfer(data_paths, *, model="logistic", target="major_complications", groups=("preop",),
             schema_path=None, public_folder=None, device="cpu", imputer="median", smote=False,
             folds=5, seed=42):
    """Leave one public hospital out at a time and score it with and without the others' help."""
    schema, numeric, binary, y, _ = prepare(data_paths, target, groups, schema_path, None)
    X = pd.concat([numeric, binary], axis=1)
    cohorts = {}
    for table, outcome in public_cohorts(public_folder, target, schema, list(X)):
        features = pd.concat(data.encode_features(table, schema, groups), axis=1)
        cohorts[table.attrs["name"]] = features[list(X)], outcome
    pipeline = models.build_pipeline(
        model, list(numeric), list(binary), imputer=imputer, smote=smote, seed=seed,
        device=models.resolve_device(device, model, len(y)))

    def risk(extra, X_test):
        fitted = evaluate.fit(pipeline, models.GRIDS[model], X, y, extra=extra, folds=folds,
                              seed=seed)
        return fitted.predict_proba(X_test)[:, 1][None, :]

    rows = []
    for name, (X_test, y_test) in cohorts.items():
        others = [cohort for other, cohort in cohorts.items() if other != name]
        if min(y_test.sum(), len(y_test) - y_test.sum()) < MIN_TEST_EVENTS or not others:
            continue
        extra = tuple(pd.concat(part, ignore_index=True) for part in zip(*others))
        outcome, local, worldwide = y_test.to_numpy(), risk(None, X_test), risk(extra, X_test)
        low, high = evaluate.gain_interval(outcome, local, worldwide)
        rows.append({"left_out": name, "patients": len(outcome), "events": int(outcome.sum()),
                     "local": evaluate.mean_auroc(outcome, local),
                     "worldwide": evaluate.mean_auroc(outcome, worldwide),
                     "gain_low": low, "gain_high": high})
    if not rows:
        raise ValueError(f"Too few public cohorts record {target} to leave one out")
    return pd.DataFrame(rows)
