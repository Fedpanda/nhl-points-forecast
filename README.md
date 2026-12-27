# Predicting the rest of an NHL season

This project uses machine learning to forecast how many points an NHL team will earn over the rest of the season. The forecast is made after 10, 20, ... 70 games and then turned into chances for the playoffs. The features describe how a team plays (goals, expected goals, special teams, goalie). The current pace and a regression on the points so far are the benchmarks.

Semester project for Advanced Data Analytics, HEC Lausanne, autumn 2026. Author: Peter Polak. The paper is in `paper.pdf`, the recording is here: https://drive.google.com/file/d/1Cxn756G-GTed0Rkp4OGuB6mjI_AzVHs2/view?usp=sharing

## Install

Python 3.10 or newer:

```
pip install -r requirements.txt
```

## Run

Run the files in `code/` in the order of their numbers. The cleaned data is in the repository, so you can start with 04 without downloading anything.

| file | what it does | time |
|---|---|---|
| `01_get_results.py` | downloads the official NHL results (needs internet) | a few minutes |
| `02_inspect_data.ipynb` | looks for problems in the raw data | 1 minute |
| `03_clean.py` | fixes them and saves the clean tables | 1 minute |
| `04_features.py` | builds the features for every team and date | 1 minute |
| `05_feature_screen.ipynb` | which features help (development seasons) | 1 minute |
| `06_models.ipynb` | which model, and where it goes wrong (development seasons) | 3 minutes |
| `07_playoffs.ipynb` | chances for the playoffs with a simulation (development seasons) | 4 minutes |
| `08_final_test.ipynb` | the final test on 2021-22 to 2025-26 | 2 minutes |
| `09_complex_models.ipynb` | more complex models for the mistakes we saw in 08 | 10 to 20 minutes |
| `10_figures.ipynb` | figures and tables of the paper | seconds |
| `check_leakage.py` | checks that nothing from the future gets into the features and forecasts | 1 minute |

`helpers.py` has the functions that more than one file needs. The scripts run with `python code/04_features.py`, the notebooks in Jupyter or with

```
jupyter nbconvert --to notebook --execute --inplace code/05_feature_screen.ipynb
```

The times are for a normal computer, no GPU is needed. The saved outputs were made with Python 3.11 and the packages in `requirements.txt`. On another computer only the bigger neural network and the LSTM in 09 change a little (up to 0.5 percentage points), with a newer scikit-learn also gradient boosting (up to 0.3).

## What it produces

- `data/processed/`: the clean tables and the features
- `data/results/`: the numbers behind the figures and tables of the paper
- `figures/`: the figures (PDF) and tables (LaTeX) of the paper

## Data

- **MoneyPuck** (https://moneypuck.com/data.htm): stats for every team and goalie in every game since 2008-09. The data is free for non-commercial use if MoneyPuck.com is credited. The raw files are too large for GitHub. To run 02 and 03, download the game-level files from that page and save them in `data/raw/` under these names:
  - all teams, all seasons in one file: `Game-level All Teams.csv`
  - goalies, all previous seasons combined (2008 to 2024): `Goalies_2008-2024.csv`
  - goalies, season 2025-26: `Goalies_2025.csv`
- **NHL** (https://api.nhle.com/stats/rest/en/team/summary): official results of all regular-season games, downloaded by `01_get_results.py`. We found no separate licence for this API, so the terms of service of NHL.com apply (https://www.nhl.com/info/terms-of-service). They only allow personal, non-commercial use, and we only use the data for this course project.

We last downloaded the MoneyPuck data on 22 December 2026, to have the newest version, and we use games up to 20 December 2026. MoneyPuck updates its files, so a new download can differ a little. The tables in `data/processed/` are the version we used.

## Tools

Most of the code was written with the help of Claude (Anthropic), small parts with GitHub Copilot. The appendix of the paper lists all AI tools and what they were used for.
