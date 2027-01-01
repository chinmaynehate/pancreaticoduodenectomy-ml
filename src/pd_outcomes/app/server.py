import errno
import hashlib
import io
import json
import logging
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

from pd_outcomes import calculator, data

ASSETS = files("pd_outcomes") / "app"
PAGES = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
         "/app.js": ("app.js", "text/javascript"), "/font.woff2": ("font.woff2", "font/woff2")}
LOCAL = ("localhost", "127.0.0.1")
MAX_BYTES = 10_000_000
MAX_UNPACKED_BYTES = 100_000_000
MAX_PATIENTS = 2_000
RULES = {"at_most": np.less_equal, "at_least": np.greater_equal, "above": np.greater}


class App:
    def __init__(self, path):
        self.calculator = calculator.load(path)
        self.schema = self.calculator["schema"]
        self.cards = {card["stage"]: card for card in self.calculator["cards"]}
        self.inputs = {stage: [feature["name"] for feature in card["features"]]
                       for stage, card in self.cards.items()}
        self.columns = self.inputs["after"]
        self.groups = calculator.STAGES["after"]
        self.guidance = json.loads((ASSETS / "guidance.json").read_text())
        self.sections = self.build_sections()
        self.fields = {field["column"]: field for section in self.sections
                       for field in section["fields"]}
        source = {"label": self.calculator["label"],
                  "model": hashlib.sha256(path.read_bytes()).hexdigest()[:12]}
        self.source = source

    def build_sections(self):
        sections = json.loads((ASSETS / "fields.json").read_text())
        for section in sections:
            section["fields"] = [field for field in section["fields"]
                                 if field["column"] in self.columns]
        described = {field["column"] for section in sections for field in section["fields"]}
        other = [{"column": feature["name"], "label": feature["name"], **self.wide_limits(feature)}
                 for feature in self.cards["after"]["features"]
                 if feature["name"] not in described]
        if other:
            sections.insert(-1, {"section": "Other", "fields": other})
        return [section for section in sections if section["fields"]]

    @staticmethod
    def wide_limits(feature):
        """Limits for a column the app does not know, from the spread in the training patients."""
        if feature["kind"] == "binary":
            return {}
        low, high = feature["usual"]
        margin = 3 * (high - low)
        return {"min": round(low - margin if low < 0 else 0, 1), "max": round(high + margin, 1)}

    def form(self):
        return {**self.source, "sections": self.sections}

    def drop_impossible(self, patients):
        """Blank out values no patient could have, and name them for each row."""
        ignored = [[] for _ in range(len(patients))]
        for name, field in self.fields.items():
            if "max" in field:
                possible = patients[name].between(field["min"], field["max"])
            else:
                options = field.get("options", [["No", 0], ["Yes", 1]])
                possible = patients[name].isin([value for _, value in options])
            impossible = patients[name].notna() & ~possible
            for row in np.flatnonzero(impossible):
                ignored[row].append(name)
            patients.loc[impossible, name] = np.nan
        return ignored

    def results(self, patients):
        """One result per patient, or None for a patient without any usable value."""
        later = [name for name in self.columns if name not in self.inputs["before"]]
        after = patients[later].notna().any(axis=1).to_numpy()
        usable = patients.notna().any(axis=1).to_numpy()
        results = [None] * len(patients)
        for stage, chosen in (("before", usable & ~after), ("after", usable & after)):
            rows, card = np.flatnonzero(chosen), self.cards[stage]
            if not rows.size:
                continue
            scored = calculator.assess(card, patients.iloc[rows])
            for row, score in zip(rows, scored.to_dict("records")):
                third = int(np.digitize(score["risk"], card["observed"]["cuts"]))
                results[row] = {**score, "stage": stage, "average": card["average"],
                                "accuracy": card["accuracy"], "patients": card["patients"],
                                "third": third, "observed": card["observed"]["rates"][third]}
        return results

    def advice(self, patient):
        matched = []
        for item in self.guidance:
            value = patient.get(item["column"], np.nan)
            limit = next(rule for rule in RULES if rule in item)
            if np.isfinite(value) and RULES[limit](value, item[limit]):
                matched.append({key: item[key] for key in ("title", "text", "evidence")})
        return matched

    def predict(self, request):
        known = {name: value for name, value in request.get("values", {}).items()
                 if name in self.columns and isinstance(value, (int, float))
                 and np.isfinite(value)}
        patients = pd.DataFrame([known], dtype=float).reindex(columns=self.columns)
        ignored = self.drop_impossible(patients)[0]
        if ignored:
            raise ValueError(f"Check this value: {', '.join(ignored)}.")
        result = self.results(patients)[0]
        if result is None:
            raise ValueError("Enter at least one value to get an estimate.")
        patient = patients.iloc[0]
        return {**result, **calculator.explain(self.cards[result["stage"]], patient),
                "advice": self.advice(patient), **self.source}

    def read(self, name, content):
        identifier = self.schema["id"]
        if zipfile.is_zipfile(io.BytesIO(content)):
            unpacked = sum(part.file_size for part in zipfile.ZipFile(io.BytesIO(content)).filelist)
            if unpacked > MAX_UNPACKED_BYTES:
                raise ValueError("The spreadsheet is too large once unpacked.")
        table = data.read_file(name, identifier, content).dropna(how="all")
        if len(table) > MAX_PATIENTS:
            raise ValueError(f"The file has {len(table)} patients. The limit is {MAX_PATIENTS}.")
        found = [column for column in self.columns if column in table]
        if table.empty or not found:
            raise ValueError("None of the column names match. Download the template to see them.")
        table = table.reset_index(drop=True)
        labels = [f"Row {row + 2}" for row in range(len(table))]
        if identifier in table:
            labels = table[identifier].fillna(pd.Series(labels)).tolist()
        blank = [column for column in self.columns if column not in table]
        filled = table.assign(**dict.fromkeys(blank, np.nan))
        patients = pd.concat(data.encode_features(filled, self.schema, self.groups), axis=1)
        patients = patients[self.columns]
        ignored = self.drop_impossible(patients)
        rows = [{"id": label, "result": result, "ignored": skipped,
                 "values": {name: value for name, value in patient.items() if np.isfinite(value)}}
                for label, result, skipped, (_, patient)
                in zip(labels, self.results(patients), ignored, patients.iterrows())]
        return {"patients": rows, "columns_found": len(found), "columns": len(self.columns),
                **self.source}


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        timeout = 30

        def log_message(self, *_):
            pass

        def send(self, body, kind="application/json", status=HTTPStatus.OK):
            content = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(content)

        def fail(self, message, status):
            self.close_connection = True
            self.send({"error": message}, status=status)

        def allowed(self):
            """Refuse requests that another website makes or redirects to this computer."""
            host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
            if host.rpartition(":")[0] in LOCAL and origin in (None, f"http://{host}"):
                return True
            self.fail("Open the app at a localhost address.", HTTPStatus.FORBIDDEN)
            return False

        def do_GET(self):
            if not self.allowed():
                return
            path = urlparse(self.path).path
            if path in PAGES:
                name, kind = PAGES[path]
                self.send((ASSETS / name).read_bytes(), kind)
            elif path == "/api/form":
                self.send(app.form())
            else:
                self.fail("Page not found.", HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if not self.allowed():
                return
            size = self.headers.get("Content-Length", "")
            if not size.isdecimal():
                self.fail("The request has no valid length.", HTTPStatus.BAD_REQUEST)
                return
            if int(size) > MAX_BYTES:
                self.fail("The file is larger than 10 MB.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            address, content = urlparse(self.path), self.rfile.read(int(size))
            try:
                if address.path == "/api/predict":
                    self.send(app.predict(json.loads(content)))
                elif address.path == "/api/file":
                    name = parse_qs(address.query).get("name", [""])[0]
                    self.send(app.read(name, content))
                else:
                    self.fail("Page not found.", HTTPStatus.NOT_FOUND)
            except (ValueError, AttributeError) as error:
                self.fail(str(error), HTTPStatus.BAD_REQUEST)

    return Handler


def create(path, port):
    """A server that only this computer can reach."""
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), make_handler(App(path)))
    except OSError as error:
        if error.errno == errno.EADDRINUSE:
            raise ValueError(f"Port {port} is already in use. Try --port {port + 1}.") from error
        raise


def run(path, port):
    logging.getLogger("pd_outcomes").setLevel(logging.ERROR)
    server = create(path, port)
    print(f"Open http://localhost:{server.server_address[1]} in a browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
