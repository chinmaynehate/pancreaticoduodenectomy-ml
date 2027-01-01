import io
import json
import logging
import zipfile
from importlib.resources import files
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BINARY_CODES = {
    **dict.fromkeys(("Y", "YES", "TRUE", "1", "M", "MALE"), 1.0),
    **dict.fromkeys(("N", "NO", "FALSE", "0", "F", "FEMALE"), 0.0),
}
BINARY_PATTERN = rf"^({'|'.join(BINARY_CODES)})(?:\.0)?(?![\w.])"
MIN_KNOWN = 10
ID_MARK = "id:"


def load_schema(path=None):
    source = Path(path) if path else files("pd_outcomes") / "schema.json"
    try:
        schema = json.loads(source.read_text())
    except ValueError as error:
        raise ValueError(f"{source} is not valid JSON: {error}") from error
    missing = {"id", "targets", "features"} - set(schema)
    if missing:
        raise ValueError(f"{source} has no {' or '.join(sorted(missing))} section")
    return schema


def mark_id(value):
    """Mark an ID as text, so that pandas does not read 001 as 1 or NA as missing."""
    return f"{ID_MARK}{value}"


def read_file(path, identifier=None, content=None):
    """Read a table from a path, or from the content of an uploaded file with that name.

    Patient IDs are kept exactly as written, so that 001, 1 and NA stay three different patients.
    """
    reader = {".csv": pd.read_csv, ".xlsx": pd.read_excel}.get(Path(path).suffix.lower())
    if reader is None:
        raise ValueError(f"{path} is not a .xlsx or .csv file")
    content = Path(path).read_bytes() if content is None else content
    try:
        header = reader(io.BytesIO(content), nrows=0).columns
        as_text = {name: mark_id for name in header if str(name).strip() == identifier}
        table = reader(io.BytesIO(content), converters=as_text)
    except (ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"Could not read {path}: {error}") from error
    table = table.rename(columns=lambda name: str(name).strip())
    if identifier in table:
        ids = table[identifier].str.removeprefix(ID_MARK).str.strip()
        table[identifier] = ids.astype(object).where(ids != "", None)
        repeated = ids[ids.duplicated() & (ids != "")]
        if len(repeated):
            raise ValueError(f"{path} lists some patients more than once: {repeated.iloc[0]}")
    return table


def read_tables(paths, identifier):
    """Read one or more files. Several are merged by patient, with earlier files taking priority."""
    tables = [read_file(path, identifier) for path in paths]
    if len(tables) == 1:
        return tables[0]
    for path, table in zip(paths, tables):
        if identifier not in table or table[identifier].isna().any():
            raise ValueError(f"{path} needs a {identifier!r} for every patient to be merged")
    merged, *others = (table.astype(object).set_index(identifier) for table in tables)
    for other in others:
        merged = merged.combine_first(other)
    return merged.reset_index()


def encode_binary(column):
    """Yes/no or male/female to 1/0. "Y-note" counts as Y, and "Unknown" or "NR" as missing."""
    code = column.astype("string").str.strip().str.upper().str.extract(BINARY_PATTERN)[0]
    return code.map(BINARY_CODES).astype(float)


def encode_numeric(column, labels):
    stripped = column.map(lambda value: value.strip() if isinstance(value, str) else value)
    return pd.to_numeric(stripped.replace(labels), errors="coerce").astype(float)


def encode_features(table, schema, groups):
    """Return the numeric and binary features of the given groups as two float frames."""
    unknown = set(groups) - set(schema["features"])
    if unknown:
        raise ValueError(f"Unknown feature groups {sorted(unknown)}, "
                         f"the schema has {list(schema['features'])}")
    specs = [schema["features"][group] for group in groups]
    names = {kind: [name for spec in specs for name in spec.get(kind, [])]
             for kind in ("numeric", "binary")}
    absent = [name for kind in names.values() for name in kind if name not in table]
    if absent:
        log.warning("Not in the file, left out: %s", ", ".join(absent))

    labels = schema.get("numeric_labels", {})
    numeric = pd.DataFrame({name: encode_numeric(table[name], labels)
                            for name in names["numeric"] if name in table}, index=table.index)
    binary = pd.DataFrame({name: encode_binary(table[name])
                           for name in names["binary"] if name in table}, index=table.index)
    for name, column in {**numeric, **binary}.items():
        filled = int(table[name].notna().sum())
        unreadable = filled - int(column.notna().sum())
        if unreadable and unreadable == filled:
            log.warning("%s: none of the %d values could be read", name, filled)
        elif unreadable:
            log.info("%s: %d values such as 'Unknown' set to missing", name, unreadable)
    return numeric, binary


def encode_target(table, target):
    column = target["column"]
    if column not in table:
        raise ValueError(f"Outcome column {column!r} is not in the file")
    if "at_least" in target:
        values = encode_numeric(table[column], {})
        return (values >= target["at_least"]).astype(float).where(values.notna())
    return encode_binary(table[column])


def load_cohort(paths, target, groups=("preop",), schema=None):
    """Return numeric features, binary features and outcome for patients with a known outcome."""
    schema = schema or load_schema()
    if target not in schema["targets"]:
        raise ValueError(f"Unknown target {target!r}, the schema has {list(schema['targets'])}")
    table = read_tables(paths, schema["id"])
    spec = schema["targets"][target]
    y = encode_target(table, spec)
    known = y.notna()
    y = y[known].astype(int)
    if y.nunique() < 2:
        raise ValueError(f"{target} has only one class in this file")

    numeric, binary = (frame.loc[known].drop(columns=spec["column"], errors="ignore")
                       for frame in encode_features(table, schema, groups))
    sparse = [name for frame in (numeric, binary) for name in frame
              if frame[name].notna().sum() < MIN_KNOWN]
    if sparse:
        log.warning("Fewer than %d known values, left out: %s", MIN_KNOWN, ", ".join(sparse))
        numeric, binary = (frame.drop(columns=sparse, errors="ignore")
                           for frame in (numeric, binary))
    if numeric.shape[1] + binary.shape[1] == 0:
        raise ValueError("None of the schema features are in the file")
    log.info("%d patients, %d with %s, %d numeric and %d binary features",
             len(y), y.sum(), target, numeric.shape[1], binary.shape[1])
    return numeric, binary, y
