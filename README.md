# Exercise Deserts
 
Group 8 data science project, CSCI 6344, Fall 2026.
 
An exercise desert is an area where few residents live near a place to be physically active, such as a park, gym or recreation center. We asked whether U.S. counties with less access to exercise opportunities are less healthy, and then looked inside Hidalgo County, Texas, neighborhood by neighborhood.
 
The full proposal is in `docs/proposal.md`.
 
## Research questions
 
**1. County level, across the U.S.** Do counties with less access to exercise opportunities have higher rates of physical inactivity, obesity and diabetes?
 
*Hypothesis:* they do, and the relationship holds, though weaker, after accounting for median income and the uninsured rate.
 
**2. Neighborhood level, inside Hidalgo County.** How much do these three outcomes vary from one census tract to the next, and where are the highest rates concentrated?
 
## Key findings
 
- **Access and health move together.** Counties with more access have less inactivity, obesity and diabetes, with r = −0.40, −0.38 and −0.29, all p < 0.001. The 209 exercise desert counties, where under 25% of people have access, average 29.6% inactivity compared with 26.1% everywhere else.
- **Income and insurance explain most of it.** After controlling for median income and the uninsured rate, the correlations drop to −0.14, −0.16 and −0.02. In the regression, 10 more points of access goes with 0.24 fewer points of inactivity, down from 0.90 without controls.
- **Income matters most.** For inactivity, the standardized coefficient for income is −0.56, about five times the size of access at −0.10. Access has no significant effect on diabetes, p = 0.30.
- **Our hypothesis is partly supported.** The link holds for inactivity and obesity after controls, but it is much weaker than we expected.
- **Hidalgo has average access but extreme outcomes.** Its access, 63.7%, is at the 49th percentile of U.S. counties, while its inactivity, 39.3%, is at the 98th. The regression predicts 34.3%.
- **Inside Hidalgo, outcomes vary a lot.** Tract inactivity ranges from 20.6% to 54.0%, and 191 of 211 tracts are above the U.S. county average. 27 tracts are in the county's worst quarter for all three outcomes.
These are correlations between area averages, not proof of cause and effect.
 
## Datasets
 
| | Dataset | Level | What we keep |
| --- | --- | --- | --- |
| 1 | County Health Rankings 2025 data workbook | One row per U.S. county | 3,159 counties, 9 variables |
| 2 | CDC PLACES census tract data, 2025 release | One row per tract per measure | Hidalgo County, 3 measures, 211 tracts |
 
The cleaned versions of both are already in `data/processed/`, so you can start without downloading anything. Download links, file names and column details are in `data/README.md`.
 
## Methods
 
- **Cleaning:** pandas. The County Health Rankings sheets are joined on county FIPS code, read as text so leading zeros are kept. PLACES is filtered to Hidalgo and pivoted to one row per tract.
- **Correlation:** Pearson r between access and each outcome, with p-values from a t-test on r using SciPy.
- **Partial correlation:** the same correlation after removing what median income and the uninsured rate explain from both variables.
- **Regression:** ordinary least squares with NumPy, outcome = access + income + uninsured, with a t-test p-value for each slope.
- **Normalization:** outcomes are already rates per adult. Variables are z-scored to compare standardized coefficients. Counties are not weighted by population.
## Folders
 
```
exercise-deserts/
├── data/
│   ├── raw/                  original downloads, not committed
│   │   └── sample/           fake data from make_sample_data.py
│   └── processed/            cleaned data, committed and ready to use
├── docs/
│   └── proposal.md           our submitted proposal
├── figures/
│   ├── county/               quick plots from county_analysis.py
│   ├── tracts/               quick plots from tract_analysis.py
│   ├── final/                presentation figures from figures.py
│   └── report/               report figures from report_figures.py
├── notebooks/                exploratory, descriptive and hypothesis testing notebooks
├── scripts/
│   └── make_sample_data.py   fake data for testing
└── src/
    ├── config.py             paths, column names, target county
    ├── load_chr.py           dataset 1 to one row per county
    ├── load_places.py        dataset 2 to one row per tract
    ├── county_analysis.py    correlations and regression for question 1
    ├── tract_analysis.py     tract summaries for question 2
    ├── figures.py            the 9 presentation figures
    └── report_figures.py     the 4 figures in the written report
```
 
How the pieces connect:
 
```
data/raw/ ──load_chr.py────▶ data/processed/chr_counties.csv ─────────┬─ county_analysis.py ─▶ figures/county/
                                                                       ├─ figures.py ─────────▶ figures/final/
data/raw/ ──load_places.py─▶ data/processed/places_tracts_48215.csv ──┼─ tract_analysis.py ──▶ figures/tracts/
                                                                       └─ report_figures.py ──▶ figures/report/
```
 
## Setup
 
```bash
git clone https://github.com/oscrjz/exercise-deserts.git
cd exercise-deserts
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
 
## Running it
 
The cleaned data is already in the repo, so you can go straight to the analysis and figures:
 
```bash
python -m src.county_analysis     # correlations, regression, Hidalgo percentiles
python -m src.tract_analysis      # Hidalgo tract summaries
python -m src.figures             # presentation figures to figures/final/
python -m src.report_figures      # report figures to figures/report/
```
 
To rebuild the cleaned files, put the raw downloads in `data/raw/` using the names in `data/README.md`, then run:
 
```bash
python -m src.load_chr
python -m src.load_places
```
 
The target county is set once in `src/config.py` as `TARGET_COUNTY_FIPS = "48215"`. To try a different county, change that value or pass `--county` with another 5-digit FIPS code.
 
### Quick test with fake data
 
The sample data is randomly generated and only exists to test the code. Its numbers mean nothing.
 
```bash
python scripts/make_sample_data.py
python -m src.load_chr --sample
python -m src.load_places --sample
python -m src.county_analysis --sample
python -m src.tract_analysis --sample
```
 
## Status
 
- [x] Repo structure, loaders and analysis scripts
- [x] Download real data and build the cleaned files
- [x] Correlation, partial correlation and regression analysis
- [x] Hidalgo tract analysis
- [x] Presentation figures and slides
- [x] Written report
Ideas for future work:
 
- Build a tract-level access measure from park and gym locations, such as OpenStreetMap
- Map the 27 hotspot tracts in Hidalgo County
- Add more controls, such as rural share, age and education
- Weight counties by population
## Team
 
- Oscar Juarez
- Luis
- Yusuf Oraby
 