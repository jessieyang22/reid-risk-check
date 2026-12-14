# reid-risk-check

How identifiable is a patient in a "de-identified" dataset once you know a few ordinary facts about them?

This repo measures that on two public datasets. The first is 392,318 real Californians from the Census Bureau's 2023 American Community Survey microdata. The second is 86,717 synthetic Medicare beneficiaries with three years of claims from CMS. It also ships a small Python toolkit (`src/reidcheck.py`) that runs the same checks on any table or longitudinal code file.

## Why this exists

[Sutrix](https://www.sutrix.ai/) (YC Fall 2026, San Francisco, founders Ritvik Panuganti and Supratik Panuganti) builds AI agents that clean clinical data for hospital research teams. Per its [YC profile](https://www.ycombinator.com/companies/sutrix), it runs inside a provider's approved environment and turns medical records into de-identified longitudinal datasets that providers can license to pharma companies and AI labs, with the provider controlling what is licensed and to whom.

Longitudinal is the valuable part for buyers, and it is also the part that makes re-identification easier. Every extra visit, code, or year adds detail an outsider might already know. This repo puts numbers on that tradeoff with public data, so the size of the effect is easy to see before any real records are involved. It is independent work and does not use or test Sutrix's product.

## Data

| Dataset | What it is | Rows used | License |
|---|---|---|---|
| [ACS 2023 1-year PUMS, California person file](https://www.census.gov/programs-surveys/acs/microdata/access.html) | Real survey responses from about 1% of Californians, already processed by Census disclosure avoidance | 392,318 people | U.S. government work, public domain |
| [CMS 2008-2010 DE-SynPUF, Sample 1](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf) | Synthetic Medicare beneficiary file plus inpatient and outpatient claims | 86,717 beneficiaries with at least one claim, 2,611,067 diagnosis mentions, 11,897 distinct ICD-9 codes | CMS public use file |

`src/fetch.sh` downloads both (about 110 MB zipped). Raw files are not committed.

## What I built

1. **Equivalence-class check** (`risk_report`). For a set of quasi-identifier columns, it reports the share of rows that are unique, the share in groups under 5 and under 11 (the CMS small-cell rule), and the average re-identification risk (mean of 1/k). The model is the "prosecutor" one, where the attacker knows their target is in the file.
2. **Set-linkage check** (`SetLinker`). For longitudinal data, each person is a demographics key plus a set of codes. The attacker knows the target's demographics and k of their codes, for example a diagnosis from a hospital stay mentioned on social media. It counts how many records match.
3. **Two runs on real and synthetic data** (`src/pums_risk.py`, `src/synpuf_risk.py`), including the effect of common fixes like age bands, coarser codes, and suppressing rare codes.

## Results

### Part A. Real people, Safe Harbor-style fields (ACS PUMS, California)

HIPAA Safe Harbor lets a dataset keep year of birth (with ages 90 and over pooled), sex, race, and a 3-digit ZIP region of more than 20,000 people. Here the region is the PUMA, a Census area of at least 100,000 people (281 in California), which is coarser than many 3-digit ZIPs.

| Fields known | Unique | In a group under 11 | Avg. risk (1/k) |
|---|---|---|---|
| Age, sex | 0.0% | 0.0% | 0.00 |
| + race, Hispanic origin | 0.05% | 1.2% | 0.01 |
| + region (PUMA) | 23.1% | 95.3% | 0.45 |
| + marital status | 38.0% | 98.4% | 0.58 |
| + education (24 levels) | 71.2% | 99.8% | 0.83 |
| + Medicare, Medicaid, 6 disability flags | 79.7% | 99.9% | 0.88 |

Among people 65 and over (81,125 rows, a Medicare-age population), the last row gives 89.8% unique.

**File size matters.** A single health system's research file is much smaller than a state. On random subsamples (average of 3 draws):

| Rows in file | Age, sex, race, region | All 15 fields | All fields, mitigated (below) |
|---|---|---|---|
| 5,000 | 96.4% unique | 99.5% | 30.7% |
| 20,000 | 86.8% | 98.3% | 19.1% |
| 100,000 | 55.7% | 92.6% | 10.4% |
| 392,318 | 23.1% | 79.7% | 5.6% |

**What generalization buys (full file, all 15 fields).**

| Change | Unique | In a group under 11 |
|---|---|---|
| None | 79.7% | 99.9% |
| Age in 5-year bands | 60.6% | 98.1% |
| + education in 4 groups | 42.9% | 89.7% |
| + drop region (state only) | 5.6% | 17.1% |

Dropping the region does most of the work. Age bands and coarser education alone still leave 42.9% unique.

### Part B. Longitudinal claims (CMS DE-SynPUF, synthetic)

The attacker knows birth year, sex, race, and state (Safe Harbor-compatible), plus k of the target's diagnosis codes from 2008 to 2010. Each row samples 4,000 targets who have at least k codes. The median beneficiary has 21 distinct codes.

| Codes known (k) | Full ICD-9 codes | Codes + year | 3-digit category | Rare codes (<11 patients) removed |
|---|---|---|---|---|
| 0 | 3.9% unique | 3.9% | 3.9% | 4.3% |
| 1 | 58.6% | 70.5% | 31.6% | 59.4% |
| 2 | 89.2% | 95.1% | 61.6% | 88.2% |
| 3 | 97.2% | 99.5% | 82.1% | 97.6% |
| 5 | 99.8% | 100.0% | 96.8% | 99.9% |

Four takeaways.

- **Two codes is enough.** Demographics alone single out 3.9% of beneficiaries. Add two known diagnoses and it is 89.2%.
- **Suppressing rare codes barely helps.** 34.3% of distinct codes are held by fewer than 11 patients, but they are only 0.6% of mentions. Removing them leaves uniqueness at 88.2% for k = 2. The risk comes from combinations of common codes, not from rare ones.
- **Coarser codes help more.** Rolling up to 3-digit ICD-9 categories cuts k = 2 uniqueness from 89.2% to 61.6%. That is still well above what most review boards would accept.
- **Demographics are the multiplier.** With no demographics at all, two codes single out only 7.8% and three codes 35.6%. Keeping county instead of state pushes two-code uniqueness to 98.7%.

## How it could plug in

A check like this fits naturally at the end of a dataset build, before release. Run the equivalence-class report on the demographic columns, run the set-linkage check on the code history with a k that matches the licensee's threat model, and apply generalizations until the numbers clear a target. The same numbers can go into an Expert Determination write-up as evidence.

## How to run

```sh
pip install -r requirements.txt
sh src/fetch.sh
python3 src/pums_risk.py      # about 15 seconds
python3 src/synpuf_risk.py    # about 50 seconds
python3 -m pytest -q tests
```

Outputs land in `results/`. Using the toolkit on your own table:

```python
from reidcheck import risk_report, SetLinker
risk_report(df, ["birth_year", "sex", "race", "zip3"])
```

## Limits

- **SynPUF is synthetic.** CMS generated it so it cannot identify anyone, and its variables are perturbed independently. Real comorbidities cluster (diabetes with hypertension, for example), which makes some code combinations more common. Part B shows how the method behaves on claims-shaped data. It is not a real-world re-identification rate.
- **PUMS is already a 1% sample with Census disclosure avoidance applied.** Within-file uniqueness is the right measure when an attacker knows the target is in the file. It overstates the risk for an attacker who does not.
- **Unique is not the same as identified.** An attacker still needs an outside source that links the same fields to a name. Voter files, data broker profiles, and public posts often carry age, sex, race, and region.
- Part B uses inpatient and outpatient claims only (no carrier or drug claims), which understates how many codes a real record holds.
