# Things that more than one step needs: season lists, the stats and ratings, the error measures,
# and playing the rest of a season game by game.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "data" / "results"   # what the figures and tables of the paper need
FIGURES = ROOT / "figures"            # the figures and tables themselves

CUTOFFS = [10, 20, 30, 40, 50, 60, 70]
# normal 82-game seasons only (2012-13, 2019-20 and 2020-21 were shortened)
DEV_SEASONS = [2008, 2009, 2010, 2011, 2013, 2014, 2015, 2016, 2017, 2018]   # to choose features and models
FORWARD_SEASONS = [2014, 2015, 2016, 2017, 2018]   # the ones of them we forecast from the seasons before
TEST_SEASONS = [2021, 2022, 2023, 2024, 2025]      # only used once, at the very end

TARGET = "target_ppg_rest"
HALF_LIFE = 40       # a game counts half as much as one played 40 games later (chosen in 05)
AVERAGE_GAMES = 20   # every rating starts with 20 average games, so a new team isn't judged on 10 games alone
OUR_FEATURES = ["rating_xg_normal", "rating_goal_diff", "rating_special_teams", "goalie"]   # chosen in 05
LUCK = 0.85          # how much a team's points jump around from game to game (variance, measured in 05)


def season_name(year):
    return f"{year}-{(year + 1) % 100:02d}"


def save_result(table, name):
    """Saves a table for the paper, 10 makes the figures and tables out of it."""
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"{name}.csv")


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


def tuned(model, settings):
    """Tries all these settings on five groups of whole seasons (learn from four, check on the fifth) and takes the best.
    In forward_forecast these are only seasons before the one we forecast."""
    return GridSearchCV(model, settings, cv=GroupKFold(5), scoring="neg_root_mean_squared_error", n_jobs=-1)


def forward_forecast(data, columns, model=None, seasons=FORWARD_SEASONS, by_cutoff=False, target=TARGET):
    """Forecasts each of these seasons with a model that only knows the seasons before it.
    One model for all cutoffs together, or a separate one for every cutoff (by_cutoff=True).
    If the target is yes or no, the forecast is the chance for yes."""
    model = LinearRegression() if model is None else model
    forecast = pd.Series(np.nan, index=data.index)
    for part in [d for _, d in data.groupby("n")] if by_cutoff else [data]:
        for season in seasons:
            train, test = part[part["season"] < season], part[part["season"] == season]
            # a model that gets tuned (GridSearchCV) has to keep the seasons apart too
            groups = {"groups": train["season"]} if hasattr(model, "param_grid") else {}
            model.fit(train[columns], train[target], **groups)
            if hasattr(model, "predict_proba"):
                forecast[test.index] = model.predict_proba(test[columns])[:, 1]
            else:
                forecast[test.index] = model.predict(test[columns])
    return forecast.dropna()   # only the seasons we forecast


def forward_error(data, columns):
    """RMSE when every season is forecast from earlier seasons only."""
    return rmse((data[TARGET] - forward_forecast(data, columns)).dropna())


def squared_misses(data, forecast):
    """One row per team and season, one column per cutoff."""
    misses = (data[TARGET] - forecast) ** 2
    return misses.groupby([data["season"], data["team"], data["n"]]).first().unstack().to_numpy()


def error_change(data, forecast, reference, draws=2000):
    """By how many percent does the error change compared to another forecast? With a 95% interval.
    For the interval we draw the teams again and again, some of them twice and others not at all (bootstrap)."""
    new, old = squared_misses(data, forecast), squared_misses(data, reference)

    def change(rows):   # the error is the average of the RMSE at the seven cutoffs
        return 100 * (np.sqrt(new[rows].mean(axis=0)).mean() / np.sqrt(old[rows].mean(axis=0)).mean() - 1)

    rng = np.random.default_rng(0)
    drawn = [change(rng.integers(len(new), size=len(new))) for _ in range(draws)]
    return change(np.arange(len(new))), *np.quantile(drawn, [0.025, 0.975])


# ---- playing the rest of a season game by game (07) ----
# days is features_by_day.parquet: all teams on the same day, seven days per season

def add_strength(days, season, columns=OUR_FEATURES):
    """How good is every team? That's our model from 06: the points per game we expect over the rest of the season.
    It only knows the seasons before this one. They get a forecast too, each of them from the other ones."""
    old, new = days[days["season"] < season], days[days["season"] == season]
    for_old = cross_val_predict(LinearRegression(), old[columns], old[TARGET], groups=old["season"], cv=LeaveOneGroupOut())
    for_new = LinearRegression().fit(old[columns], old[TARGET]).predict(new[columns])
    return pd.concat([old.assign(strength=for_old), new.assign(strength=for_new)])


def games_left(days, games):
    """All games that are still to come after each of the days, with both teams as they were on that day."""
    left = games.loc[games["home_or_away"] == "HOME", ["season", "game_id", "date", "team", "opponent", "win"]]
    left = left.rename(columns={"team": "home", "opponent": "away", "win": "home_win"})
    left["overtime"] = left["game_id"].map(games.groupby("game_id")["ot_loss"].sum())
    left = left.merge(days[["season", "n", "date"]].drop_duplicates().rename(columns={"date": "day"}), on="season")
    left = left[left["date"] > left["day"]]
    for side in ["home", "away"]:
        teams = days[["season", "n", "team", "strength"] + OUR_FEATURES].set_index(["season", "n", "team"])
        left = left.join(teams.add_prefix(side + "_"), on=["season", "n", side])
    left["difference"] = left["home_strength"] - left["away_strength"]
    return left.reset_index(drop=True)


def strength_error(old):
    """How far off our strengths were in earlier seasons, without the part that was only luck."""
    return np.sqrt(((old[TARGET] - old["strength"]) ** 2 - LUCK / old["remaining_games"]).mean())


def play_season(teams, left, win_model, overtime, spread, times=10_000, seed=0):
    """Plays all remaining games again and again. Gives the final points, one column per simulated season."""
    rng = np.random.default_rng(seed)
    # nobody knows exactly how good a team is, so in every simulated season it's a bit better or worse than we think
    strength = teams["strength"].to_numpy()[:, None] + spread * rng.standard_normal((len(teams), times))
    points = np.repeat(teams["banked_points"].to_numpy(float)[:, None], times, axis=1)
    home_ice, slope = win_model.intercept_[0], win_model.coef_[0, 0]
    row = {team: i for i, team in enumerate(teams["team"])}
    for home, away in zip(left["home"].map(row), left["away"].map(row)):
        # the logistic regression, for all simulated seasons at once
        chance = 1 / (1 + np.exp(-home_ice - slope * (strength[home] - strength[away])))
        goes_to_overtime = rng.random(times) < overtime
        # the win model is for games decided in regulation, overtime is a coin flip
        home_wins = rng.random(times) < np.where(goes_to_overtime, 0.5, chance)
        points[home] += np.where(home_wins, 2, goes_to_overtime)   # losing in overtime still gives a point
        points[away] += np.where(home_wins, goes_to_overtime, 2)
    points += 0.01 * rng.random(points.shape)   # another coin flip if two teams end up with the same points
    return pd.DataFrame(points, index=teams.index)


def rest_of_season(days, games, season, columns=OUR_FEATURES, spread=None):
    """Learns from the seasons before this one and then plays it to the end from each of the seven days."""
    days = add_strength(days, season, columns)
    left = games_left(days, games)
    old_games = left[left["season"] < season]
    regulation = old_games[old_games["overtime"] == 0]
    win_model = LogisticRegression().fit(regulation[["difference"]], regulation["home_win"])
    if spread is None:
        spread = strength_error(days[days["season"] < season])
    points = [play_season(today, left[(left["season"] == season) & (left["n"] == n)], win_model,
                          old_games["overtime"].mean(), spread)
              for n, today in days[days["season"] == season].groupby("n")]
    return pd.concat(points).sort_index()   # same order as in days again


def places(points, days):
    """The place of every team in its conference, in each of the simulated seasons."""
    days = days.loc[points.index]
    return points.groupby([days["season"], days["n"], days["conference"]]).rank(ascending=False)


def playoff_chance(points, days):
    """How often a team finished in the best eight. We never say 0 or 100%, there's always a small chance left."""
    return (places(points, days) <= 8).mean(axis=1).clip(0.001, 0.999)


def log_loss(chance, happened):
    """How little we believed in what really happened, for every single case."""
    return -np.log(chance.where(happened == 1, 1 - chance))


# ---- simpler ways to get a chance for the playoffs, and how much worse they are (07 and 08) ----

POINTS_SO_FAR = [f"points_after_{n}" for n in CUTOFFS]   # as features: the points get their own weight on every day


def add_standings(days):
    """Where does every team stand on that day? If two teams are level, the better goal difference counts."""
    conference = [days["season"], days["n"], days["conference"]]
    # the playoff line: halfway between the 8th and the 9th of the conference
    line = days["now_points"].groupby(conference).transform(lambda p: p.nlargest(9).iloc[-2:].mean())
    games_played = days["banked_points"] / days["now_points"]
    standings = days["now_points"] + days["now_goal_diff"] / 1000
    days = days.assign(above_line=(days["now_points"] - line) * games_played,
                       in_spot=standings.groupby(conference).rank(ascending=False) <= 8)
    return days.assign(**{f"points_after_{n}": (days["now_points"] - 1.12) * (days["n"] == n) for n in CUTOFFS})


def standings_chance(days, seasons=FORWARD_SEASONS):
    """How often did teams in (or out of) a playoff spot on that day make it in the seasons before?"""
    chances = []
    for season in seasons:
        share = days[days["season"] < season].groupby(["n", "in_spot"])["playoffs"].mean().rename("share")
        chances.append(days[days["season"] == season].join(share, on=["n", "in_spot"])["share"])
    return pd.concat(chances)


def log_loss_change(losses, days, reference="our simulation", draws=2000):
    """By how many percent is the log loss bigger than the reference? With a 95% interval, see error_change."""
    per_team = losses.groupby([days["season"], days["team"]]).mean()
    rng = np.random.default_rng(0)
    drawn = pd.DataFrame([per_team.iloc[rng.integers(len(per_team), size=len(per_team))].mean() for _ in range(draws)])
    change = 100 * (drawn.div(drawn[reference], axis=0) - 1)
    return pd.DataFrame({"change": 100 * (per_team.mean() / per_team[reference].mean() - 1),
                         "low": change.quantile(0.025), "high": change.quantile(0.975)}).drop(reference)
