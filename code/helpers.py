# Things that 04, 05 and later the models all need: season lists, the stats and ratings, and the error measures.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"

CUTOFFS = [10, 20, 30, 40, 50, 60, 70]
# normal 82-game seasons only (2012-13, 2019-20 and 2020-21 were shortened)
DEV_SEASONS = [2008, 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018]   # to choose features and models
FORWARD_SEASONS = [2014, 2015, 2016, 2017, 2018]   # the ones of them we forecast from the seasons before
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]      # only used once, at the very end

TARGET = "target_ppg_rest"
HALF_LIFE = 40       # a game counts half as much as one played 40 games later (chosen in 05)
AVERAGE_GAMES = 20   # every rating starts with 20 average games, so a new team isn't judged on 10 games alone


# ---- stats and ratings ----

def load_games():
    games = pd.read_parquet(PROCESSED / "team_games.parquet")
    games = games.sort_values(["team", "season", "game_number"], ignore_index=True)
    games["games"] = 1
    # xG without the high-danger chances (shots with at least a 20% chance to go in), see 05
    for side in ["For", "Against"]:
        games["ev_normalxGoals" + side] = games["ev_xGoals" + side] - games["ev_highDangerxGoals" + side]
    return games.fillna(0)   # only the 4 games that MoneyPuck doesn't have


def running_totals(games, half_life=None):
    """Adds up all counts game by game: this season only, or all games so far with old ones fading out."""
    counts = [c for c in games.columns if c.startswith(("all_", "ev_", "pp_", "pk_"))]
    counts += ["games", "points", "shootout", "shootout_win"]
    if half_life is None:
        return games.groupby(["season", "team"])[counts].cumsum()
    return games.groupby("team")[counts].ewm(halflife=half_life).sum().droplevel("team")


def stats(total):
    """Turns added-up counts into stats. An average team is at 0 (except for points)."""

    def share(name):   # how much of the total belongs to the team, in percentage points above 50
        return 100 * total[name + "For"] / (total[name + "For"] + total[name + "Against"]) - 50

    shooting = total["ev_goalsFor"] / total["ev_shotsOnGoalFor"]
    saving = 1 - total["ev_goalsAgainst"] / total["ev_shotsOnGoalAgainst"]
    return pd.DataFrame({
        # results
        "points": total["points"] / total["games"],
        "goal_diff": 3600 * (total["all_goalsFor"] - total["all_goalsAgainst"]) / total["all_iceTime"],
        # who controls the game at 5-on-5
        "xg": share("ev_scoreVenueAdjustedxGoals"),
        "xg_raw": share("ev_xGoals"),
        "xg_normal": share("ev_normalxGoals"),
        "xg_high_danger": share("ev_highDangerxGoals"),
        "corsi": share("ev_scoreAdjustedShotsAttempts"),
        "corsi_raw": share("ev_shotAttempts"),
        "fenwick": share("ev_scoreAdjustedUnblockedShotAttempts"),
        "shots": share("ev_shotsOnGoal"),
        # all situations together
        "xg_all": share("all_scoreVenueAdjustedxGoals"),
        # xG for on the power play minus xG against on the penalty kill, both per 60 minutes
        "special_teams": 3600 * (total["pp_xGoalsFor"] / total["pp_iceTime"]
                                 - total["pk_xGoalsAgainst"] / total["pk_iceTime"]),
        # luck: shooting % plus save % at 5-on-5, shootouts won minus lost
        "pdo": 100 * (shooting + saving) - 100,
        "shootouts": (2 * total["shootout_win"] - total["shootout"]) / total["games"],
        # penalties drawn minus taken per 60 minutes, faceoffs won
        "penalties": 3600 * (total["all_penaltiesAgainst"] - total["all_penaltiesFor"]) / total["all_iceTime"],
        "faceoffs": share("all_faceOffsWon"),
    })


def ratings(games, half_life=HALF_LIFE):
    """The same stats over all games so far, with old games fading out and AVERAGE_GAMES average games added."""
    total = running_totals(games, half_life)
    rating = stats(total)
    rating["points"] -= 1.12   # what an average team gets per game, so 0 is average here too
    return rating.mul(total["games"] / (total["games"] + AVERAGE_GAMES), axis=0)


# ---- forecasts and errors ----

def rmse(error):
    return np.sqrt((error ** 2).mean())


def unseen_season_error(data, columns):
    """RMSE when every season is forecast by a linear regression trained on all the other seasons."""
    forecast = cross_val_predict(LinearRegression(), data[columns], data[TARGET],
                                 groups=data["season"], cv=LeaveOneGroupOut())
    return rmse(data[TARGET] - forecast)


def forward_forecast(data, columns, model=None, seasons=FORWARD_SEASONS, by_cutoff=False):
    """Forecasts each of these seasons with a model that only knows the seasons before it.
    One model for all cutoffs together, or a separate one for every cutoff (by_cutoff=True)."""
    model = LinearRegression() if model is None else model
    forecast = pd.Series(np.nan, index=data.index)
    for part in [d for _, d in data.groupby("n")] if by_cutoff else [data]:
        for season in seasons:
            train, test = part[part["season"] < season], part[part["season"] == season]
            # a model that gets tuned (GridSearchCV) has to keep the seasons apart too
            groups = {"groups": train["season"]} if hasattr(model, "param_grid") else {}
            model.fit(train[columns], train[TARGET], **groups)
            forecast[test.index] = model.predict(test[columns])
    return forecast.dropna()   # only the seasons we forecast


def forward_error(data, columns):
    """RMSE when every season is forecast from earlier seasons only."""
    return rmse((data[TARGET] - forward_forecast(data, columns)).dropna())


def error_change(data, forecast, reference, draws=2000):
    """By how many percent does the error change compared to another forecast? With a 95% interval.
    For the interval we draw the teams again and again, some of them twice and others not at all (bootstrap)."""

    def squared_misses(f):   # one row per team and season, one column per cutoff
        return ((data[TARGET] - f) ** 2).groupby([data["season"], data["team"], data["n"]]).first().unstack().to_numpy()

    new, old = squared_misses(forecast), squared_misses(reference)

    def change(rows):   # the error is the average of the RMSE at the seven cutoffs
        return 100 * (np.sqrt(new[rows].mean(axis=0)).mean() / np.sqrt(old[rows].mean(axis=0)).mean() - 1)

    rng = np.random.default_rng(0)
    drawn = [change(rng.integers(len(new), size=len(new))) for _ in range(draws)]
    return change(np.arange(len(new))), *np.quantile(drawn, [0.025, 0.975])
