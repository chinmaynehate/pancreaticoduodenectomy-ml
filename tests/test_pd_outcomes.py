import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pd_outcomes import cli, data, evaluate, models, public, workflow
from pd_outcomes.synthetic import make_cohort

QUICK = ["--folds", "2", "--repeats", "1", "--jobs", "1"]


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "cohort.xlsx"
    make_cohort(200).to_excel(path, index=False)
    return path


def test_binary_labels_are_normalised():
    yes = ["Y", " y", "Yes", "Y-note", "Y (mild)", "M", "male", "1", "1.0", "TRUE"]
    no = ["N", "n ", "No", "F", "Female", "0", "0.0", "False"]
    unclear = ["Unknown", "NR", "10", "0.5", "maybe", None]
    encoded = data.encode_binary(pd.Series([*yes, *no, *unclear]))
    np.testing.assert_array_equal(
        encoded, [1] * len(yes) + [0] * len(no) + [np.nan] * len(unclear))
    np.testing.assert_array_equal(data.encode_binary(pd.Series([1, 0, 1])), [1, 0, 1])


def test_numeric_labels_are_kept():
    raw = pd.Series(["No Mass Lesion ", "2.5", 3, "Unknown"], dtype=object)
    encoded = data.encode_numeric(raw, {"No Mass Lesion": 0})
    np.testing.assert_array_equal(encoded, [0, 2.5, 3, np.nan])


def test_threshold_target_keeps_unknowns_missing():
    table = pd.DataFrame({"stay": [6, 7, 8, None]})
    encoded = data.encode_target(table, {"column": "stay", "at_least": 7})
    np.testing.assert_array_equal(encoded, [0, 1, 1, np.nan])


def test_synth_writes_the_requested_format(tmp_path):
    for name in ("cohort.csv", "cohort.xlsx"):
        cli.main(["synth", "--patients", "50", "--out", str(tmp_path / name)])
        assert len(data.read_file(tmp_path / name)) == 50


def test_different_ids_are_never_merged(tmp_path):
    for name, rows in (("a", "001,60,\n1,70,\n"), ("b", "001,,2\n1,,9\n")):
        (tmp_path / f"{name}.csv").write_text(f"Patient ID,age,bilirubin\n{rows}")
    merged = data.read_tables([tmp_path / "a.csv", tmp_path / "b.csv"], "Patient ID")
    assert merged.set_index("Patient ID")["bilirubin"].to_dict() == {"001": 2, "1": 9}
    (tmp_path / "blank.csv").write_text("Patient ID,age\n,60\n")
    with pytest.raises(ValueError, match="for every patient"):
        data.read_tables([tmp_path / "a.csv", tmp_path / "blank.csv"], "Patient ID")
    (tmp_path / "twice.csv").write_text("Patient ID,age\n1,60\n1,61\n")
    with pytest.raises(ValueError, match="more than once: 1"):
        data.read_tables([tmp_path / "twice.csv"], "Patient ID")


def test_excel_ids_match_csv_ids(tmp_path):
    pd.DataFrame({"Patient ID ": [1, "001", None], "age": [60, 70, 80]}).to_excel(
        tmp_path / "a.xlsx", index=False)
    ids = data.read_file(tmp_path / "a.xlsx", "Patient ID")["Patient ID"]
    assert ids[:2].tolist() == ["1", "001"] and pd.isna(ids[2])


def test_files_are_merged_by_patient(tmp_path):
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    pd.DataFrame({"Patient ID": ["b", "a"], "stay": [5, None]}).to_csv(first, index=False)
    pd.DataFrame({"Patient ID": ["a", "b", "c"], "stay": [7, 9, 8], "age": [60, 70, 80]}).to_csv(
        second, index=False)
    merged = data.read_tables([first, second], "Patient ID").set_index("Patient ID")
    assert merged["stay"].to_dict() == {"a": 7, "b": 5, "c": 8}
    assert merged["age"].to_dict() == {"a": 60, "b": 70, "c": 80}


def test_every_preop_feature_reaches_the_model(cohort):
    numeric, binary, y = data.load_cohort([cohort], "major_complications")
    spec = data.load_schema()["features"]["preop"]
    assert list(numeric) == spec["numeric"]
    assert list(binary) == spec["binary"]
    pipeline = models.build_pipeline("logistic", list(numeric), list(binary))
    pipeline.fit(pd.concat([numeric, binary], axis=1), y)
    assert pipeline[-1].coef_.shape[1] == len(spec["numeric"]) + len(spec["binary"])


def test_outcome_is_never_a_feature(cohort):
    numeric, _, _ = data.load_cohort([cohort], "blood_loss", ["preop", "intraop"])
    assert "Estimated Blood Loss (EBL) (mL)" not in numeric
    assert "Operative Duration (minutes)" in numeric


def test_auroc_matches_sklearn():
    rng = np.random.default_rng(0)
    y, risk = rng.integers(0, 2, 80), rng.random((3, 80)).round(1)
    expected = np.mean([roc_auc_score(y, row) for row in risk])
    assert evaluate.mean_auroc(y, risk) == pytest.approx(expected)


def test_extra_patients_train_but_are_never_scored(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=60)})
    y = pd.Series(rng.integers(0, 2, 60))
    extra = pd.DataFrame({"x": rng.normal(100, 1, 40)}), pd.Series([0, 1] * 20)
    trained, scored = [], []

    class Spy(LogisticRegression):
        def fit(self, X, y, **options):
            trained.append(int((np.asarray(X) > 50).sum()))
            return super().fit(X, y, **options)

        def predict_proba(self, X):
            scored.append(int((np.asarray(X) > 50).sum()))
            return super().predict_proba(X)

    risk, _ = evaluate.nested_cv(Spy(), {"alpha": [1, 10]}, X, y, extra=extra, folds=3, repeats=1)
    assert risk.shape == (1, 60)
    assert set(trained) == {40}
    assert set(scored) == {0}


def test_worldwide_training_and_validation(cohort, tmp_path, monkeypatch):
    def cohorts(folder, columns=(), identifier="Patient ID"):
        table = make_cohort(80, seed=1).drop(columns=["Tampa Score"])
        return {"elsewhere": table.reindex(columns=[*table, *set(columns) - set(table)])}

    monkeypatch.setattr(public, "load", cohorts)
    cli.main(["train", "--data", str(cohort), "--worldwide", *QUICK, "--refits", "2",
              "--out", str(tmp_path)])
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["public_training_patients"] == 80
    assert report["metrics"]["patients"] == 200
    with pytest.raises(ValueError, match="cannot test it"):
        workflow.validate(tmp_path / "model.joblib", tmp_path)

    cli.main(["train", "--data", str(cohort), *QUICK, "--refits", "2", "--out", str(tmp_path)])
    result = workflow.validate(tmp_path / "model.joblib", tmp_path)
    assert result.loc[0, "cohort"] == "elsewhere"
    assert result.loc[0, "patients"] == 80


def test_transfer_never_trains_on_the_hospital_left_out(cohort, monkeypatch):
    age = "Age (at time of surgery) (years)"
    marks = {"a": 41.0, "b": 42.0, "c": 43.0}
    tables = {name: make_cohort(80, seed=seed).assign(**{age: mark})
              for seed, (name, mark) in enumerate(marks.items())}
    monkeypatch.setattr(public, "load", lambda *_: tables)
    trained, fit = [], evaluate.fit

    def spy(*args, extra=None, **options):
        trained.append(None if extra is None else set(extra[0][age]))
        return fit(*args, extra=extra, **options)

    monkeypatch.setattr(evaluate, "fit", spy)
    result = workflow.transfer([cohort], public_folder="unused", folds=2)
    assert list(result["left_out"]) == list(marks)
    assert trained == [None, {42.0, 43.0}, None, {41.0, 43.0}, None, {41.0, 42.0}]
    gain = result["worldwide"] - result["local"]
    assert gain.between(result["gain_low"], result["gain_high"]).all()


def test_manual_cohort_is_skipped_until_its_file_is_saved(tmp_path):
    assert public.fetch(public.china_fat, tmp_path) is None
    columns = ["AGE", "Gender", "CA199", "Diebetes", "hypertension", "Jaundice", "complication"]
    pd.DataFrame([[0] * 7, [1] * 7], columns=columns).to_excel(
        tmp_path / "LASSO selection.xlsx", index=False)
    table = public.fetch(public.china_fat, tmp_path)
    assert list(table[public.AGE]) == [57, 72]
    assert list(table[public.COMPLICATION]) == ["N", "Y"]


def test_relative_stay_marks_the_longest_third_at_each_hospital():
    quick, slow = pd.Series(range(1, 101)), pd.Series(range(21, 121))
    for stay in (quick, slow):
        assert (public.relative_stay(stay) >= 7).mean() == pytest.approx(0.31, abs=0.01)


def test_threshold_maximises_f1():
    y = pd.Series([0, 0, 1, 1])
    assert evaluate.best_f1_threshold(y, np.array([0.1, 0.4, 0.6, 0.9])) == 0.6
    assert evaluate.best_f1_threshold(y, np.full(4, 0.3)) == 0.3


def test_gain_interval():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 50)
    noise, good = rng.random((1, 100)), y + rng.random((1, 100))
    assert evaluate.gain_interval(y, noise, noise) == [0, 0]
    low, high = evaluate.gain_interval(y, noise, good)
    assert 0.2 < low < high < 0.7


def test_missing_grades_stay_missing():
    grades = public.at_least(pd.Series([3, 1, None]), 3)
    assert grades[:2].tolist() == ["Y", "N"] and pd.isna(grades[2])


def test_pure_noise_scores_near_chance():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 10)), columns=[f"x{i}" for i in range(10)])
    y = pd.Series(rng.integers(0, 2, 200))
    pipeline = models.build_pipeline("logistic", list(X), [])
    risk, _ = evaluate.nested_cv(pipeline, {}, X, y, folds=3, repeats=2, jobs=1)
    assert 0.35 < evaluate.mean_auroc(y.to_numpy(), risk) < 0.65


def test_smote_balances_classes_and_keeps_binary_values(cohort):
    numeric, binary, y = data.load_cohort([cohort], "major_complications")
    pipeline = models.build_pipeline("logistic", list(numeric), list(binary), smote=True)
    prepared = pipeline[0].fit_transform(pd.concat([numeric, binary], axis=1))
    resampled, labels = pipeline[1].fit_resample(prepared, y)
    assert labels.mean() == 0.5
    assert set(np.unique(resampled[:, numeric.shape[1]:])) == {0.0, 1.0}


def test_drivers_recover_a_known_effect():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"harmful": rng.normal(size=300), "protective": rng.integers(0, 2, 300) * 1.0,
                      "noise": rng.normal(size=300)})
    y = pd.Series((X["harmful"] - 2 * X["protective"] + rng.logistic(size=300) > 0).astype(int))
    pipeline = models.build_pipeline("logistic", ["harmful", "noise"], ["protective"])
    table = evaluate.drivers(pipeline, X, y, refits=20, jobs=1)
    assert table.loc["harmful", "low"] > 0
    assert table.loc["protective", "high"] < 0
    assert abs(table.loc["noise", "risk_change"]) < 0.1


def test_contrast_widens_when_quartiles_are_equal():
    assert evaluate.contrast(pd.Series([2, 3, 3, 3, 3, 3, 3, 4])) == (2.7, 3.3)
    assert evaluate.contrast(pd.Series([0.0, 1.0, None])) == (0.0, 1.0)


def test_gpu_runs_one_job_at_a_time(cohort, tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(models, "resolve_device", lambda *_: "cuda:0")
    monkeypatch.setattr(models, "build_classifier",
                        lambda name, device, seed, build=models.build_classifier:
                        build(name, "cpu", seed))
    for name in ("nested_cv", "drivers"):
        original = getattr(evaluate, name)
        monkeypatch.setattr(evaluate, name, lambda *args, original=original, **options:
                            jobs.append(options["jobs"]) or original(*args, **options))
    cli.main(["train", "--data", str(cohort), "--model", "logistic", "--folds", "2",
              "--repeats", "1", "--jobs", "4", "--refits", "2", "--out", str(tmp_path)])
    assert jobs == [1, 1]


def test_device_selection(monkeypatch):
    monkeypatch.setattr(models, "get_gpu_device_count", lambda: 2)
    assert models.resolve_device("auto", "xgboost", 300) == "cpu"
    assert models.resolve_device("auto", "xgboost", 50_000) == "cuda:0"
    assert models.resolve_device("cuda:1", "catboost", 300) == "cuda:1"
    assert models.resolve_device("cuda", "logistic", 300) == "cpu"
    with pytest.raises(ValueError, match="2 CUDA devices"):
        models.resolve_device("cuda:2", "xgboost", 300)


@pytest.mark.parametrize("model", cli.MODELS)
def test_train_and_predict(model, cohort, tmp_path):
    cli.main(["train", "--data", str(cohort), "--model", model, *QUICK, "--refits", "5",
              "--out", str(tmp_path)])
    for name in ("metrics.json", "model.joblib", "curves.png", "shap.png", "drivers.csv",
                 "drivers.png"):
        assert (tmp_path / name).stat().st_size
    result = workflow.predict(tmp_path / "model.joblib", [cohort])
    assert len(result) == 200
    assert result["risk"].between(0, 1).all()


def test_compare(cohort, tmp_path):
    cli.main(["compare", "--data", str(cohort), "--models", "logistic", "xgboost", *QUICK,
              "--out", str(tmp_path)])
    assert set(pd.read_csv(tmp_path / "comparison.csv")["model"]) == {"logistic", "xgboost"}


def test_bad_input_gives_a_readable_error(cohort, tmp_path):
    tiny = tmp_path / "tiny.csv"
    make_cohort(200).assign(**{"Major Complications (Clavien-Dindo >= III) (Y/N)":
                               ["Y"] * 5 + ["N"] * 195}).to_csv(tiny, index=False)
    with pytest.raises(SystemExit, match="not a .xlsx or .csv file"):
        cli.main(["train", "--data", "patients.tsv"])
    with pytest.raises(SystemExit, match="not a model saved by pd-outcomes"):
        cli.main(["predict", "--data", str(cohort), "--model", str(cohort)])
    with pytest.raises(SystemExit, match="Unknown target"):
        cli.main(["train", "--data", str(cohort), "--target", "nope"])
    with pytest.raises(SystemExit, match="too few for 20-fold"):
        cli.main(["train", "--data", str(tiny), "--folds", "20", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Unknown feature groups"):
        cli.main(["train", "--data", str(cohort), "--features", "nope"])


@pytest.mark.skipif(not models.get_gpu_device_count(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("model", sorted(models.GPU_MODELS))
def test_gpu_training(model, cohort, tmp_path):
    cli.main(["train", "--data", str(cohort), "--model", model, "--device", "cuda", *QUICK,
              "--refits", "2", "--out", str(tmp_path)])
    assert workflow.predict(tmp_path / "model.joblib", [cohort])["risk"].between(0, 1).all()
