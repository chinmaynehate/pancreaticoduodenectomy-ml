import gzip
import io
import json
import logging
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PLOS = "https://journals.plos.org/plosone/article/file?type=supplementary&id=10.1371/journal.{}"
VITALDB = "https://api.vitaldb.net/{}"
FIGSHARE = "https://api.figshare.com/v2/articles/6962948"

AGE, SEX, BMI = "Age (at time of surgery) (years)", "Sex (M/F)", "BMI (kg/m^2)"
ASA, BILIRUBIN, DUCT = "ASA Classification", "T. Bili", "Dilation of Pancreatic Duct (mm)"
DIABETES, HYPERTENSION = "Diabetes (Y/N)", "Hypertension"
STAY, BLOOD_LOSS = "Length of Stay (days)", "Estimated Blood Loss (EBL) (mL)"
COMPLICATION = "Major Complications (Clavien-Dindo >= III) (Y/N)"
NEOADJUVANT, SMOKING = "Neoadjuvant Therapy (Y/N)", "Smoking (Y/N)"
DURATION, NODES = "Operative Duration (minutes)", "Lymph Nodes Harvested - Nodes Taken"

# Raise this when a cohort is read differently, so that older saved copies are not reused.
CACHE_VERSION = 2

UMOL_PER_MG_DL = 17.1
LONG_STAY_DAYS = 7
LONG_STAY_SHARE = 0.31


def download(url):
    with urlopen(Request(url, headers={"User-Agent": "pd-outcomes"}), timeout=60) as response:
        content = response.read()
    return io.BytesIO(gzip.decompress(content) if content.startswith(b"\x1f\x8b") else content)


def yes_no(column):
    return pd.Series(np.where(column.isna(), None, np.where(column > 0, "Y", "N")), column.index)


def at_least(grade, cutoff):
    return yes_no((grade >= cutoff).astype(float).where(grade.notna()))


def relative_stay(days):
    """Rescale stays so that the longest 31% at every hospital count as 7 days or more.

    Discharge habits differ between countries: one Korean cohort has no stay under 9 days. In the
    study cohort 31% stayed 7 days or more.
    """
    return (days * LONG_STAY_DAYS / days.quantile(1 - LONG_STAY_SHARE)).round(3)


def korea_vitaldb():
    cases = pd.read_csv(download(VITALDB.format("cases")), encoding="utf-8-sig")
    cases = cases[cases["opname"].str.contains("pancreaticoduoden", case=False, na=False)]
    labs = pd.read_csv(download(VITALDB.format("labs")), encoding="utf-8-sig")
    labs = labs[(labs["name"] == "tbil") & (labs["dt"] <= 0)].sort_values("dt")
    return pd.DataFrame({
        AGE: cases["age"], SEX: cases["sex"], BMI: cases["bmi"], ASA: cases["asa"],
        BILIRUBIN: cases["caseid"].map(labs.groupby("caseid")["result"].last()),
        DIABETES: yes_no(cases["preop_dm"]), HYPERTENSION: yes_no(cases["preop_htn"]),
        BLOOD_LOSS: cases["intraop_ebl"],
        STAY: relative_stay((cases["dis"] - cases["opend"]) / 86400),
    })


def korea_kidney():
    table = pd.read_csv(download(PLOS.format("pone.0202980.s001")), encoding_errors="replace")
    table = table.rename(columns=str.strip).dropna(subset=["age"])
    return pd.DataFrame({
        AGE: table["age"], SEX: table["sex"], BMI: table["BMI"], BILIRUBIN: table["TB"],
        DIABETES: yes_no(table["DM"]), HYPERTENSION: yes_no(table["HTN"]),
        STAY: relative_stay(table["hospitalStay"]),
    })


def korea_ct():
    table = pd.read_excel(download(PLOS.format("pone.0243515.s001"))).rename(columns=str.strip)
    return pd.DataFrame({
        AGE: table["AGE"], SEX: table["Sex"].map({1: "M", 2: "F"}), BMI: table["BMI"],
        BILIRUBIN: pd.to_numeric(table["Total_bilibubin"], errors="coerce"),
        DUCT: table["PD diameter"], COMPLICATION: at_least(table["POPF"], 2),
    })


def usa_pathway():
    link = json.load(download(FIGSHARE))["files"][0]["download_url"]
    table = pd.read_excel(download(link)).rename(columns=str.strip)
    return pd.DataFrame({
        AGE: table["Age at Surgery"], SEX: table["Gender"].map({1: "M", 2: "F"}),
        BMI: table["BMI"], ASA: table["ASA Class"],
        BILIRUBIN: table["Bilirubin"], HYPERTENSION: yes_no(table["Hypertension"]),
        DIABETES: yes_no(table["Diabetes   Non-Insulin = 1, No =0"]),
        SMOKING: yes_no(table["Smoker"]),
        "Alcoholism (Y/N)": yes_no(table["Ethyl Alcohol"]),
        NEOADJUVANT: yes_no(table["Chemotherapy"]),
        STAY: relative_stay(table["LOS"]), COMPLICATION: yes_no(table["Serious Adverse Event"]),
    })


def australia_fluids():
    table = pd.read_excel(download(PLOS.format("pone.0183313.s001")))
    return pd.DataFrame({
        AGE: table["age"], SEX: table["gender"].map({0: "M", 1: "F"}), BMI: table["bmi"],
        ASA: table["asa_status"].map({0: 2, 1: 3}), DIABETES: yes_no(table["diabetes"]),
        BILIRUBIN: (table["bilirubin"] / UMOL_PER_MG_DL).round(2),
        STAY: relative_stay(table["los"]), COMPLICATION: at_least(table["worst_complication"], 3),
    })


def italy_margin(path):
    table = pd.read_csv(path, sep=None, engine="python", decimal=",", encoding_errors="replace")
    return pd.DataFrame({
        AGE: table["Age"], BMI: table["BMI"], ASA: table["ASAscore"], DUCT: table["WIRSUNGmm"],
        DIABETES: yes_no(table["Diabetes"]), NEOADJUVANT: yes_no(table["Preop_Treatment"]),
        DURATION: table["Durationofsurgery"], BLOOD_LOSS: table["Intraoperativebloodlossml"],
        STAY: relative_stay(table["LOS"]), COMPLICATION: yes_no(table["Clavien_3"]),
    })


def china_fat(path):
    """Age and CA 19-9 are published only as below or above a cut-off, so use typical values."""
    table = pd.read_excel(path)
    return pd.DataFrame({
        AGE: table["AGE"].map({0: 57, 1: 72}), SEX: table["Gender"].map({0: "F", 1: "M"}),
        "CA 19-9 (Initial Diagnosis)": table["CA199"].map({0: 15, 1: 200}),
        DIABETES: yes_no(table["Diebetes"]), HYPERTENSION: yes_no(table["hypertension"]),
        "Jaundice": yes_no(table["Jaundice"]), COMPLICATION: yes_no(table["complication"]),
    })


def greece_prevention(path):
    table = pd.read_excel(path)
    severe = table["Clavien-Dindo IIIa (1=yes)"] + table["Clavien-Dindo >IIIa (1=yes)"]
    return pd.DataFrame({
        AGE: table["Age (years)"], SEX: table["Sex"], BMI: table["BMI (kg/m2)"],
        ASA: table["ASA class"], DIABETES: yes_no(table["Type 2 diabetes (1=yes)"]),
        SMOKING: yes_no(table["Smoking (1=yes)"]),
        NEOADJUVANT: yes_no(table["Neoadjuvant chemotherapy (1=yes)"]),
        DURATION: table["Operative time (min)"], BLOOD_LOSS: table["Estimated blood loss (mL)"],
        NODES: table["Lymph nodes retrieved"],
        STAY: relative_stay(table["Length of stay (days)"]), COMPLICATION: yes_no(severe),
    })


AUTOMATIC = (korea_kidney, korea_vitaldb, korea_ct, usa_pathway, australia_fluids)
MANUAL = {
    italy_margin: ("DB1_Partelli_Surgery2021.csv", "https://doi.org/10.17632/6bm554sc93.1"),
    china_fat: ("LASSO selection.xlsx", "https://peerj.com/articles/18753/"),
    greece_prevention: ("Table2.xlsx", "https://doi.org/10.3389/fsurg.2026.1996974"),
}


def fetch(cohort, folder):
    if cohort in AUTOMATIC:
        return cohort()
    file, page = MANUAL[cohort]
    if (folder / file).exists():
        return cohort(folder / file)
    log.warning("%s left out: save %s from %s in %s", cohort.__name__, file, page, folder)
    return None


def load(folder, columns=(), identifier="Patient ID"):
    """Return the public cohorts by name, downloading them into the folder on first use.

    Three sites only allow downloads from a browser. Those cohorts are used if their file has been
    saved in the folder.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tables = {}
    for cohort in (*AUTOMATIC, *MANUAL):
        name = cohort.__name__
        path = folder / f"{name}.v{CACHE_VERSION}.csv"
        if not path.exists():
            table = fetch(cohort, folder)
            if table is None:
                continue
            table = table.reset_index(drop=True)
            table.insert(0, identifier, [f"{name}-{row}" for row in range(len(table))])
            table.to_csv(path, index=False)
        table = pd.read_csv(path)
        blank = [column for column in columns if column not in table]
        tables[name] = table.assign(**dict.fromkeys(blank, np.nan))
    return tables
