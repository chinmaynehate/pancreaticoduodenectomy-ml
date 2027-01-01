import json
import threading
from http.client import HTTPConnection
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pytest

from pd_outcomes import calculator, cli, data, models
from pd_outcomes.app import server
from pd_outcomes.synthetic import make_cohort

AGE, BILIRUBIN, BLOOD_LOSS = ("Age (at time of surgery) (years)", "T. Bili",
                              "Estimated Blood Loss (EBL) (mL)")


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "cohort.xlsx"
    make_cohort(200).to_excel(path, index=False)
    return path


@pytest.fixture(scope="module")
def model(cohort, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "calculator.json"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(calculator, "REPEATS", 1)
        patch.setattr(calculator, "REFITS", 10)
        cli.main(["export", "--data", str(cohort), "--out", str(path), "--label", "Test"])
    return path


@pytest.fixture(scope="module")
def address(model):
    running = server.create(model, 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}"
    running.shutdown()
    running.server_close()


def post(address, path, body):
    with urlopen(Request(address + path, data=body, method="POST")) as response:
        return json.load(response)


def predict(address, values):
    return post(address, "/api/predict", json.dumps({"values": values}).encode())


def upload(address, text, name="patients.csv"):
    return post(address, f"/api/file?name={name}", text.encode())["patients"]


def refusal(address, path, body, **headers):
    request = Request(address + path, data=body, headers=headers, method="POST")
    with pytest.raises(HTTPError) as error:
        urlopen(request)
    return error.value.code, json.load(error.value)["error"]


@pytest.fixture(scope="module")
def before(model, cohort):
    numeric, binary, y = data.load_cohort([cohort], "major_complications")
    card = calculator.load(model)["cards"][0]
    return card, pd.concat([numeric, binary], axis=1), y, list(numeric)


def test_estimate_is_the_average_of_the_refitted_models(before):
    card, X, _, numeric = before
    complete = X[X.notna().all(axis=1)]
    binary = [name for name in X if name not in numeric]
    Z = models.build_pipeline("logistic", numeric, binary)[0].fit(X).transform(complete)
    refits = np.array(card["refits"])
    expected = [np.mean([1 / (1 + np.exp(-(refit[0] + row @ refit[1:]))) for refit in refits])
                for row in Z]
    np.testing.assert_allclose(calculator.assess(card, complete)["risk"], expected, atol=1e-3)


def test_range_holds_eight_in_ten_simulated_risks(before):
    card, X, _, _ = before
    partial = X.assign(**{BILIRUBIN: np.nan})
    table = calculator.assess(card, partial)
    inside = [((risks >= low) & (risks <= high)).mean() for risks, low, high
              in zip(calculator.simulate(card, partial), table["low"], table["high"])]
    assert np.mean(inside) == pytest.approx(0.8, abs=0.02)


def test_explanation_matches_the_estimate_with_that_value(before):
    card, X, _, _ = before
    patient = X.iloc[0].where(X.columns.isin([AGE, "Sex (M/F)"]))
    blank = next(value for value in calculator.explain(card, patient)["missing"]
                 if value["name"] == "Diabetes (Y/N)")
    filled = pd.DataFrame([patient, patient]).assign(**{"Diabetes (Y/N)": [0.0, 1.0]})
    expected = sorted(calculator.assess(card, filled)["risk"])
    assert [blank["low"], blank["high"]] == pytest.approx(expected)


@pytest.mark.parametrize("column", [AGE, "Sex (M/F)"])
def test_calculator_works_with_a_single_variable(column, cohort, tmp_path, monkeypatch):
    monkeypatch.setattr(calculator, "REPEATS", 1)
    monkeypatch.setattr(calculator, "REFITS", 5)
    target = "Major Complications (Clavien-Dindo >= III) (Y/N)"
    pd.read_excel(cohort)[[column, target]].to_csv(tmp_path / "small.csv", index=False)
    exported = calculator.export([tmp_path / "small.csv"], tmp_path / "model.json")
    assert [feature["name"] for feature in exported["cards"][0]["features"]] == [column]


def test_model_file_holds_no_patient_records(model):
    text = model.read_text()
    assert "SYN-" not in text
    longest = max(len(values) for card in json.loads(text)["cards"]
                  for feature in card["features"] for values in feature.values()
                  if isinstance(values, list))
    assert longest == len(calculator.QUANTILES)


def test_range_narrows_as_blanks_are_filled(before):
    card, X, _, _ = before
    partial = X.assign(**dict.fromkeys(list(X)[2:], np.nan))
    full, blank = calculator.assess(card, X), calculator.assess(card, partial)
    for table in (full, blank):
        assert (table["low"] <= table["risk"]).all() and (table["risk"] <= table["high"]).all()
    assert (full["high"] - full["low"]).mean() < (blank["high"] - blank["low"]).mean()
    assert (blank["coverage"] < full["coverage"]).all()


def test_partial_patient_gets_an_estimate_and_advice(address):
    result = predict(address, {AGE: 75, BILIRUBIN: 6})
    assert result["stage"] == "before"
    assert result["label"] == "Test" and result["model"]
    assert {factor["name"] for factor in result["factors"]} == {AGE, BILIRUBIN}
    assert [item["title"] for item in result["advice"]] == ["Bilirubin above 3 mg/dL"]


def test_operation_details_switch_to_the_later_model(address):
    result = predict(address, {AGE: 75, BLOOD_LOSS: 600})
    assert result["stage"] == "after"
    assert {factor["name"] for factor in result["factors"]} == {AGE, BLOOD_LOSS}


def test_file_upload_matches_the_form(address, cohort):
    uploaded = post(address, "/api/file?name=cohort.xlsx", cohort.read_bytes())
    assert len(uploaded["patients"]) == 200
    first = uploaded["patients"][0]
    assert first["id"] == "SYN-0000"
    assert predict(address, first["values"])["risk"] == pytest.approx(first["result"]["risk"])


def test_patient_ids_are_kept_as_written(address):
    rows = upload(address, f"Patient ID,{AGE}\n001,60\n1,70\nNA,65\n,66\n")
    assert [row["id"] for row in rows] == ["001", "1", "NA", "Row 5"]


def test_impossible_and_missing_values_never_give_an_estimate(address):
    rows = upload(address, f"Patient ID,{AGE},{BILIRUBIN}\na,-50,2\nb,Unknown,\nc,60,2\n")
    assert rows[0]["ignored"] == [AGE]
    assert rows[1]["result"] is None
    assert rows[2]["ignored"] == [] and rows[2]["result"]
    rows = upload(address, "ASA Classification,Sex (M/F)\n99,M\n3,M\n")
    assert rows[0]["ignored"] == ["ASA Classification"]
    assert rows[1]["ignored"] == []


@pytest.mark.parametrize(("path", "body", "message"), [
    ("/api/predict", b'{"values": {}}', "Enter at least one value"),
    ("/api/predict", b'{"values": {"T. Bili": 500}}', "Check this value: T. Bili"),
    ("/api/predict", b'{"values": {"ASA Classification": 99}}', "Check this value: ASA"),
    ("/api/predict", b'{"values": {"Diabetes (Y/N)": NaN}}', "Enter at least one value"),
    ("/api/predict", b"not json", "Expecting value"),
    ("/api/file?name=a.txt", b"x", "not a .xlsx or .csv file"),
    ("/api/file?name=a.csv", b"colour\nred\n", "None of the column names match"),
    ("/api/file?name=a.csv", b"Patient ID,T. Bili\n7,1\n7,2\n", "more than once: 7"),
])
def test_bad_requests_are_explained(address, path, body, message):
    code, error = refusal(address, path, body)
    assert code == 400
    assert message in error


def test_pages_load_and_other_sites_are_refused(address):
    for path in server.PAGES:
        assert urlopen(address + path).status == 200
    tunnel = Request(address + "/api/form", headers={"Host": "localhost:9999"})
    assert urlopen(tunnel).status == 200
    body = b'{"values": {"T. Bili": 2}}'
    assert refusal(address, "/api/predict", body, Host="example.com:80")[0] == 403
    for origin in ("https://example.com", "http://localhost:1"):
        assert refusal(address, "/api/predict", body, Origin=origin)[0] == 403


def test_invalid_length_is_refused(address):
    host, port = address.removeprefix("http://").split(":")
    connection = HTTPConnection(host, int(port), timeout=5)
    connection.putrequest("POST", "/api/predict")
    connection.putheader("Content-Length", "-1")
    connection.endheaders()
    assert connection.getresponse().status == 400


def test_a_busy_port_is_explained(address, model):
    port = address.rpartition(":")[2]
    with pytest.raises(SystemExit, match=f"Port {port} is already in use"):
        cli.main(["app", "--model", str(model), "--port", port])


def test_every_form_field_is_a_known_column():
    schema = data.load_schema()
    known = {name for group in calculator.STAGES["after"]
             for kind in schema["features"][group].values() for name in kind}
    fields = json.loads((server.ASSETS / "fields.json").read_text())
    guidance = json.loads((server.ASSETS / "guidance.json").read_text())
    assert {field["column"] for section in fields for field in section["fields"]} == known
    assert {item["column"] for item in guidance} <= known
