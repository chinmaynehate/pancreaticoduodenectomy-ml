# Public patients from other hospitals

| Cohort | Country | Patients | Outcomes | Source | Download |
| --- | --- | --- | --- | --- | --- |
| `korea_kidney` | South Korea | 809 | Stay | [Park 2018](https://doi.org/10.1371/journal.pone.0202980) | Automatic |
| `italy_margin` | Italy | 388 | Clavien-Dindo grade, stay, blood loss | [Partelli 2021](https://doi.org/10.17632/6bm554sc93.1) | By hand |
| `china_fat` | China | 360 | Clavien-Dindo grade | [Wang 2024](https://doi.org/10.7717/peerj.18753) | By hand |
| `usa_pathway` | United States | 145 | Serious adverse event, stay | [Daniel 2018](https://doi.org/10.1371/journal.pone.0209608) | Automatic |
| `korea_vitaldb` | South Korea | 143 | Stay, blood loss | [VitalDB 2022](https://doi.org/10.1038/s41597-022-01411-5) | Automatic |
| `korea_ct` | South Korea | 107 | Grade B or C pancreatic fistula | [Roh 2020](https://doi.org/10.1371/journal.pone.0243515) | Automatic |
| `greece_prevention` | Greece | 63 | Clavien-Dindo grade, stay, blood loss | [Pantelis 2026](https://doi.org/10.3389/fsurg.2026.1996974) | By hand |
| `australia_fluids` | Australia | 52 | Clavien-Dindo grade, stay | [Weinberg 2017](https://doi.org/10.1371/journal.pone.0183313) | Automatic |

`pd-outcomes download` fetches the automatic ones into `data/public/`. The other three sites only
allow downloads from a browser. The command prints the page and file name for each, and uses the
file once it is saved in `data/public/`. No cohort is redistributed here. Please cite the authors of
any you use.

## How outcomes were matched

- **Major complications** are Clavien-Dindo grade III or higher. Where grades were not published, a
  serious adverse event (`usa_pathway`) or a grade B or C fistula (`korea_ct`) stands in.
- **A long stay** is a stay at or above the 69th percentile at each hospital, because discharge
  habits vary by country. Many patients share the same length of stay, so this marks 31% to 44% of
  them. In the study cohort 31% stayed 7 days or more. At some hospitals the cut-off is 14 to 20
  days, so these results say nothing about a 7-day stay there.
- **Age and CA 19-9** in `china_fat` are published only as below or above a cut-off, so a typical
  value is used for each side.

## Results in each cohort

AUROC of the before-surgery models. "Local training" uses only the 285 study patients. "Worldwide
training" adds every public cohort except the one being tested. Cohorts with fewer than five events
are left out. Some cohorts pool more than one hospital.

### Major complications

| Cohort | Patients | Events | Local training (95% CI) | Worldwide training | Change (95% interval) |
| --- | --- | --- | --- | --- | --- |
| `korea_ct` | 107 | 20 | 0.55 (0.41 to 0.70) | 0.61 | -0.10 to 0.22 |
| `usa_pathway` | 145 | 45 | 0.46 (0.36 to 0.56) | 0.49 | -0.05 to 0.10 |
| `australia_fluids` | 52 | 6 | 0.71 (0.50 to 0.90) | 0.82 | -0.11 to 0.34 |
| `italy_margin` | 388 | 92 | 0.61 (0.54 to 0.67) | 0.64 | -0.02 to 0.08 |
| `china_fat` | 360 | 48 | 0.54 (0.45 to 0.63) | 0.55 | -0.05 to 0.06 |
| Mean |  |  | 0.57 | 0.62 |  |

### Long stay (longest third at each hospital)

| Cohort | Patients | Events | Local training (95% CI) | Worldwide training | Change (95% interval) |
| --- | --- | --- | --- | --- | --- |
| `korea_kidney` | 809 | 266 | 0.67 (0.63 to 0.71) | 0.62 | -0.08 to -0.02 |
| `korea_vitaldb` | 143 | 45 | 0.52 (0.42 to 0.62) | 0.54 | -0.01 to 0.06 |
| `usa_pathway` | 145 | 53 | 0.45 (0.35 to 0.55) | 0.46 | -0.03 to 0.05 |
| `australia_fluids` | 52 | 17 | 0.65 (0.49 to 0.80) | 0.66 | -0.03 to 0.05 |
| `italy_margin` | 388 | 124 | 0.62 (0.57 to 0.68) | 0.62 | -0.03 to 0.02 |
| `greece_prevention` | 63 | 28 | 0.55 (0.41 to 0.69) | 0.53 | -0.09 to 0.06 |
| Mean |  |  | 0.58 | 0.57 |  |

### Blood loss of 300 mL or more

| Cohort | Patients | Events | Local training (95% CI) | Worldwide training | Change (95% interval) |
| --- | --- | --- | --- | --- | --- |
| `korea_vitaldb` | 143 | 91 | 0.66 (0.56 to 0.74) | 0.64 | -0.08 to 0.05 |
| `italy_margin` | 388 | 176 | 0.58 (0.52 to 0.63) | 0.46 | -0.18 to -0.05 |
| Mean |  |  | 0.62 | 0.55 |  |

Worldwide training scored higher for major complications in all five cohorts, but every interval
includes zero. Average predicted risk was also too low in Italy and the United States and too high
in China, so these models should be recalibrated before any use elsewhere.

Reproduce these with `pd-outcomes validate` for a saved local model and `pd-outcomes transfer` for
the comparison.
