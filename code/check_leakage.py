# Checks that nothing from the future gets into our features and forecasts.
#
# We pick a day in the middle of a season and mix up all results and stats after it at random. Only the schedule
# stays, because everybody knows it in advance. Then we build all features again and forecast that season.
# If we never look into the future, everything up to that day has to stay exactly the same.
# Everything happens in a temporary folder, the real data isn't touched. Takes less than a minute.

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from helpers import DEV_SEASONS, OUR_FEATURES, PROCESSED, TEST_SEASONS, forward_forecast

CODE = Path(__file__).resolve().parent
DAYS = ["2016-12-15", "2018-12-15", "2022-12-15", "2025-12-15"]
SCHEDULE = ["season", "game_id", "date", "team", "opponent", "home_or_away", "game_number", "team_then"]


def mix_up(table, later, keep, rng):
    """Shuffles the rows of all later games, but not the columns in keep."""
    table = table.copy()
    columns = [c for c in table.columns if c not in keep]
    rows = np.flatnonzero(later)
    table.loc[table.index[rows], columns] = table[columns].to_numpy()[rng.permutation(rows)]
    return table.astype({c: "float64" for c in columns})


def features_without_future(day):
    """Runs 04_features.py on data in which everything after this day is mixed up."""
    rng = np.random.default_rng(0)
    games = pd.read_parquet(PROCESSED / "team_games.parquet")
    goalies = pd.read_parquet(PROCESSED / "goalie_games.parquet")
    later_games = games.loc[games["date"] > day, "game_id"]
    with tempfile.TemporaryDirectory() as folder:
        code, data = Path(folder) / "code", Path(folder) / "data" / "processed"
        code.mkdir()
        data.mkdir(parents=True)
        for name in ["helpers.py", "04_features.py"]:
            shutil.copy(CODE / name, code)
        shutil.copy(PROCESSED / "playoff_teams.parquet", data)
        mix_up(games, games["date"] > day, SCHEDULE, rng).to_parquet(data / "team_games.parquet")
        mix_up(goalies, goalies["game_id"].isin(later_games), ["season", "game_id", "team", "goalie_id", "name"],
               rng).to_parquet(data / "goalie_games.parquet")
        subprocess.run([sys.executable, code / "04_features.py"], check=True, capture_output=True)
        return pd.read_parquet(data / "features.parquet")


real = pd.read_parquet(PROCESSED / "features.parquet")
columns = [c for c in real.columns if c.startswith(("now_", "rating_", "opponents_"))] + ["goalie"]

for day in DAYS:
    mixed = features_without_future(day)
    before = real["date"] <= day
    same_features = np.allclose(real.loc[before, columns], mixed.loc[before, columns], equal_nan=True)
    # the games after that day really are different now
    changed = not np.allclose(real.loc[~before, columns], mixed.loc[~before, columns], equal_nan=True)

    season = real.loc[before, "season"].max()
    forecasts = []
    for table in [real, mixed]:
        table = table[table["season"].isin(DEV_SEASONS + TEST_SEASONS)]
        forecasts.append(forward_forecast(table, OUR_FEATURES, seasons=[season]))
    known = before.loc[forecasts[0].index]
    same_forecasts = np.allclose(forecasts[0][known], forecasts[1][known])

    print(f"{day}: {before.sum()} rows with {len(columns)} features the same: {same_features}, "
          f"{known.sum()} forecasts the same: {same_forecasts}, later rows changed: {changed}")
    assert same_features and same_forecasts and changed
